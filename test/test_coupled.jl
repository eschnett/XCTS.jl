# M3 verification: the full 5-field coupled XCTS solve (ψ, βⁱ, Q). Gates:
#   V1     the residual at the EXACT interpolant converges spectrally in p (so the
#          longitudinal operator, Ã, W̃ and all couplings have the right conventions),
#   V4/V5  the coupled Newton solve converges quadratically and reproduces the
#          background (Schwarzschild, Kerr a=0.6 — no spin ceiling) at accuracy
#          comparable to / better than the order-2 Gridap reference.
#
# `solve_xcts` uses the pointwise-tangent Jacobian (AD the per-Gauss flux/source map
# 20→20, assemble via basis contractions). These single-BH validation solves use the
# direct LU (`linear = :lu`), which reaches machine precision; the production binary
# path uses ILU-GMRES.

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

    # The pointwise-tangent Jacobian matches a finite-difference directional derivative
    # of the residual (validates the flux/source AD + basis-contraction assembly).
    (mesh3, tq3, dof3, ndofs3, w3, Ji3, P3, U3) = _coupled_setup(m, 3, 1.5)
    J = XCTS.assemble_coupled_jacobian_tangent(U3, dof3, mesh3, tq3, w3, Ji3, P3)
    v = cos.(0.1 .* (1:(5ndofs3))); v ./= norm(v)
    ε = 1e-6
    R0 = assemble_coupled_residual(U3, dof3, mesh3, tq3, w3, Ji3, P3)
    Rε = assemble_coupled_residual(U3 .+ ε .* v, dof3, mesh3, tq3, w3, Ji3, P3)
    @test norm(J * v - (Rε .- R0) ./ ε) ≤ 1e-4 * norm((Rε .- R0) ./ ε)

    # V4: full coupled Newton, Schwarzschild — quadratic convergence and SPECTRAL
    # convergence of all three fields (p=2→3), past the ~2e-4 cap for ψ and Q.
    mS = SuperposedKerrSchild([(mass = 1.0,)])
    s2 = solve_xcts(mS, make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet), 2; linear = :lu)
    s3 = solve_xcts(mS, make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet), 3; linear = :lu)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8
    @test s3.relψ < s2.relψ / 3 && s3.relQ < s2.relQ / 3 && s3.relβ < s2.relβ   # spectral
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2

    # V5: spinning Kerr a=0.6 (no spin ceiling) — converges, comparable accuracy.
    sk = solve_xcts(SuperposedKerrSchild([(mass = 1.0, spin = 0.6)]),
                    make_shell_mesh(Float64, 1.2, Inf, 2; M_r = 2, inner_bc = :dirichlet), 2; linear = :lu)
    @test sk.result.converged
    @test sk.relψ < 5e-4
    @test sk.relQ < 2e-3
    @test sk.relβ < 6e-2

    # Fixed lapse (standard XCTS). Guards a wrong nodal row or Jacobian row: one exact hole
    # solves both systems, so the fixed-lapse solve must reproduce the background as the
    # extended one does, quadratically (a wrong Jacobian row costs iterations), with
    # Q = α̃ψ⁷ at every free node, on the assembled and the matrix-free path alike.
    mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    dof3 = DofHandler(mesh, 3)
    X3 = dof_coords(dof3, mesh, ReferenceElement(Float64, 3))
    bd3 = Set(boundary_dofs(dof3, mesh))
    for lin in (:lu, :matrix_free)
        sf = solve_xcts(mS, mesh, 3; linear = lin, lapse = :fixed)
        # The matrix-free path stops on its ~1e-8 residual floor (in either mode), so ask
        # for the quadratic descent rather than `converged`.
        h = sf.result.history
        @test length(h) ≥ 7 && h[7] < 1e-7
        @test sf.relψ < 2 * s3.relψ && sf.relQ < 2 * s3.relQ && sf.relβ < 2 * s3.relβ
        nd = sf.dof.ndofs
        nodal = maximum(abs(sf.U[4nd + g] - XCTS._densitized_lapse(mS, X3[g]) * sf.U[g]^7)
                        for g in 1:nd if all(isfinite, X3[g]) && !(g in bd3))
        @test nodal ≤ sf.result.rnorm   # each nodal row is one component of the residual
    end
    @test_throws ArgumentError solve_xcts(mS, mesh, 2; lapse = :frozen)
end
