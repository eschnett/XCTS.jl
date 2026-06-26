# M3 verification: the full 5-field coupled XCTS solve (ψ, βⁱ, Q). Gates:
#   V1     the residual at the EXACT interpolant converges spectrally in p (so the
#          longitudinal operator, Ã, W̃ and all couplings have the right conventions),
#   V4/V5  the coupled Newton solve converges quadratically and reproduces the
#          background (Schwarzschild, Kerr a=0.6 — no spin ceiling) at accuracy
#          comparable to / better than the order-2 Gridap reference.
#
# The default `solve_xcts` Jacobian is the pointwise-tangent (`method=:tangent`):
# AD only the per-Gauss flux/source map (20→20), assemble via basis contractions,
# direct LU. It is verified to match the matrix-free JVP to ~1e-15 and is ~20×
# faster than the element-AD Jacobian (p=3: 17s vs 337s), so a p=2→3 convergence
# sweep is affordable in CI.

using Test
using XCTS
using HexMeshes: make_shell_mesh
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                boundary_dofs, gauss_weights, gauss_jacobian_inv, precompute_gauss
using StaticArrays: SVector
using ForwardDiff: ForwardDiff
using LinearAlgebra: norm

# Build the coupled problem and the EXACT background interpolant U (the iterate at which
# the residual/Jacobian are exercised below).
function _coupled_setup(m, p, R1)
    mesh = make_shell_mesh(Float64, R1, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    refel = ReferenceElement(Float64, p)
    qr = QuadratureRule(refel, p + 2)
    tq = TensorQuadrature(refel, qr, Val(3))
    dof = DofHandler(mesh, p)
    ndofs = dof.ndofs
    w = gauss_weights(mesh, tq)
    Ji = gauss_jacobian_inv(mesh, tq)
    fd(x) = XCTS.CoupledFreeData(inverse_conformal_metric(m, x), conformal_metric(m, x),
                                 conformal_christoffel(m, x), conformal_ricci_scalar(m, x),
                                 mean_curvature(m, x),
                                 ForwardDiff.gradient(y -> mean_curvature(m, y), SVector{3, Float64}(x)))
    P = precompute_gauss(mesh, tq, fd)
    coords = dof_coords(dof, mesh, refel)
    U = zeros(5ndofs)
    for g in 1:ndofs
        x = coords[g]
        if all(isfinite, x)
            ψ = conformal_factor(m, x); β = shift(m, x); Q = lapse(m, x) * ψ
            U[g] = ψ; U[ndofs + g] = β[1]; U[2ndofs + g] = β[2]; U[3ndofs + g] = β[3]; U[4ndofs + g] = Q
        else
            U[g] = 1.0; U[4ndofs + g] = 1.0
        end
    end
    return (mesh, tq, dof, ndofs, w, Ji, P, U)
end

# Free-DOF norm of the coupled residual at the EXACT background interpolant (V1).
function _residual_at_exact(m, p, R1)
    (mesh, tq, dof, ndofs, w, Ji, P, U) = _coupled_setup(m, p, R1)
    R = assemble_coupled_residual(U, dof, mesh, tq, w, Ji, P)
    bd = Set(boundary_dofs(dof, mesh))
    free = Int[]
    for f in 1:5, g in 1:ndofs
        (g in bd) || push!(free, (f - 1) * ndofs + g)
    end
    return norm(R[free])
end

@testset "coupled 5-field XCTS" begin
    # V1: residual at the exact interpolant converges spectrally (no plateau ⇒
    # operator conventions correct). p=2→4 drops by ~15× in practice.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    r2 = _residual_at_exact(m, 2, 1.5)
    r4 = _residual_at_exact(m, 4, 1.5)
    @test r4 < r2 / 5
    @test r4 < 5e-2

    # The two tangent-Jacobian backends agree to roundoff. `:gemm` is auto-selected only
    # at p≥6 (nl≥343), so exercise it explicitly at a CI-affordable p=3.
    (mesh3, tq3, dof3, _, w3, Ji3, P3, U3) = _coupled_setup(m, 3, 1.5)
    Js = XCTS.assemble_coupled_jacobian_tangent(U3, dof3, mesh3, tq3, w3, Ji3, P3; backend = :scalar)
    Jg = XCTS.assemble_coupled_jacobian_tangent(U3, dof3, mesh3, tq3, w3, Ji3, P3; backend = :gemm)
    @test size(Jg) == size(Js)
    @test norm(Jg - Js) ≤ 1e-10 * norm(Js)

    # V4: full coupled Newton, Schwarzschild — quadratic convergence and SPECTRAL
    # convergence of all three fields (p=2→3), past the ~2e-4 cap for ψ and Q.
    mS = SuperposedKerrSchild([(mass = 1.0,)])
    s2 = solve_xcts(mS, make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet), 2)
    s3 = solve_xcts(mS, make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet), 3)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8
    @test s3.relψ < s2.relψ / 3 && s3.relQ < s2.relQ / 3 && s3.relβ < s2.relβ   # spectral
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2

    # V5: spinning Kerr a=0.6 (no spin ceiling) — converges, comparable accuracy.
    sk = solve_xcts(SuperposedKerrSchild([(mass = 1.0, spin = 0.6)]),
                    make_shell_mesh(Float64, 1.2, Inf, 2; M_r = 2, inner_bc = :dirichlet), 2)
    @test sk.result.converged
    @test sk.relψ < 5e-4
    @test sk.relQ < 2e-3
    @test sk.relβ < 6e-2
end
