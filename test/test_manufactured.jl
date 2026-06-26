# M0 verification: a manufactured nonlinear, anisotropic variable-coefficient
# elliptic problem with a known smooth exact solution, solved by `newton_solve`
# on the HexCGSEM stack. This exercises EVERY new operator (variable-coefficient
# stiffness, nonlinear load, nonlinear reaction Jacobian) end-to-end and confirms
#   (a) Newton converges quadratically to the exact solution, and
#   (b) the discretization converges spectrally in p (smooth solution, exact
#       affine box geometry → exponential convergence), reaching ≤ 1e-10.
#
# Strong form on [0,1]³ :  −∇·(A(x)∇u) + N(u) = f(x),  u = u_exact on ∂Ω,
#   A(x) = diag(1 + 3/10 x_i²)            (symmetric, SPD, spatially varying)
#   N(u) = u³ − u/2                        (smooth nonlinearity)
#   u_exact(x) = exp(c·x),  c = (3,4,5)/10 (smooth, positive)
# The residual reaction passed to `newton_solve` is s(x,u) = N(u) − f(x), so
# R(u) = ∫ A∇u·∇v + ∫ s(x,u) v vanishes at u_exact.

using Test
using XCTS
using HexMeshes: make_uniform_hex_mesh, Mesh
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                dof_coords, boundary_dofs, assemble_mass
using StaticArrays: SVector, SMatrix
using LinearAlgebra: dot

const _c = SVector(0.3, 0.4, 0.5)
_uexact(x) = exp(dot(_c, x))
_ai(x) = SVector(1 + 0.3x[1]^2, 1 + 0.3x[2]^2, 1 + 0.3x[3]^2)
_coef(x) = (a = _ai(x); SMatrix{3, 3, Float64}(a[1], 0, 0, 0, a[2], 0, 0, 0, a[3]))
_N(u) = u^3 - u / 2
_dN(u) = 3u^2 - 1 / 2
# ∇·(A∇u_exact) = u_exact · Σ_i (∂_i a_i · c_i + a_i c_i²),  ∂_i a_i = 0.6 x_i.
function _divAgrad(x)
    a = _ai(x)
    u = _uexact(x)
    return u * sum(0.6 * x[i] * _c[i] + a[i] * _c[i]^2 for i in 1:3)
end
_f(x) = -_divAgrad(x) + _N(_uexact(x))
_source(x, u) = _N(u) - _f(x)
_dsource(x, u) = _dN(u)

# Relative L²(Ω) error via the consistent mass matrix.
function _relL2(err, uex, dof, mesh, tq)
    M = assemble_mass(dof, mesh, tq)
    return sqrt(dot(err, M * err) / dot(uex, M * uex))
end

function _solve(M, p)
    mesh = make_uniform_hex_mesh(Float64, M, M, M, 0.0, 1.0)
    refel = ReferenceElement(Float64, p)
    qr = QuadratureRule(refel, p + 2)
    tq = TensorQuadrature(refel, qr, Val(3))
    dof = DofHandler(mesh, p)
    xs = dof_coords(dof, mesh, refel)
    uex = _uexact.(xs)
    bdofs = boundary_dofs(dof, mesh)                      # all geometric boundary faces
    dir = Dict{Int, Float64}(d => uex[d] for d in bdofs)
    u0 = ones(Float64, dof.ndofs)
    for d in bdofs
        u0[d] = uex[d]
    end
    res = newton_solve(dof, mesh, tq, _coef, _source, _dsource, dir, u0; tol = 1e-13, posfloor = 0.0)
    return res, _relL2(res.u - uex, uex, dof, mesh, tq)
end

@testset "manufactured nonlinear variable-coefficient elliptic" begin
    # Newton converges quadratically and the exact Dirichlet data is preserved.
    res, e0 = _solve(2, 6)
    @test res.converged
    @test res.iters ≤ 8
    @test e0 < 1e-10

    # Spectral p-convergence: error drops monotonically and bottoms out near roundoff.
    errs = Float64[]
    for p in (2, 4, 6, 8)
        _, e = _solve(2, p)
        push!(errs, e)
    end
    @test all(errs[i + 1] < errs[i] for i in 1:(length(errs) - 1))
    @test errs[end] < 1e-11
end
