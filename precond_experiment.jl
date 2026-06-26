# Preconditioner experiment: can a low-order / incomplete preconditioner make GMRES on
# the coupled XCTS Jacobian converge in O(1) iterations (resolution-independent), so we
# can drop the O(N^2) direct LU? Compares, per polynomial degree p, the GMRES iteration
# count + wall time of ILU and AMG and diagonal-Jacobi preconditioners against the direct
# LU baseline, on the single-BH coupled system (conforming compactified shell — clean,
# fast, same operator conditioning as the binary).

using XCTS
using HexMeshes: make_shell_mesh
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                gauss_weights, gauss_jacobian_inv, precompute_gauss, boundary_dofs
using SparseArrays: sparse, nnz, SparseMatrixCSC
using LinearAlgebra: LinearAlgebra, mul!, ldiv!, lu, norm, Diagonal
using ForwardDiff: ForwardDiff
using StaticArrays: SVector
using Printf
using IncompleteLU: ilu
using AlgebraicMultigrid: ruge_stuben, aspreconditioner
using Krylov: gmres

const NF = 5

# Krylov preconditioner operator: mul!(y, P, x) must compute y = P⁻¹ x ≈ A⁻¹ x.
struct PrecOp{F}
    f::F
    n::Int
end
Base.size(P::PrecOp) = (P.n, P.n)
Base.size(P::PrecOp, d::Integer) = P.n
Base.eltype(::PrecOp) = Float64
LinearAlgebra.mul!(y::AbstractVector, P::PrecOp, x::AbstractVector) = (P.f(y, x); y)

m = XCTS.SuperposedKerrSchild([(mass = 1.0, spin = 0.0)])

function setup(p)
    mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 4, inner_bc = :dirichlet)
    refel = ReferenceElement(Float64, p); dof = DofHandler(mesh, p); nd = dof.ndofs
    tq = TensorQuadrature(refel, QuadratureRule(refel, p + 2), Val(3))
    w = gauss_weights(mesh, tq); Ji = gauss_jacobian_inv(mesh, tq)
    freedata(x) = XCTS.CoupledFreeData(XCTS.inverse_conformal_metric(m, x), XCTS.conformal_metric(m, x),
        XCTS.conformal_christoffel(m, x), XCTS.conformal_ricci_scalar(m, x), XCTS.mean_curvature(m, x),
        ForwardDiff.gradient(y -> XCTS.mean_curvature(m, y), SVector{3, Float64}(x)))
    P = precompute_gauss(mesh, tq, freedata)
    coords = dof_coords(dof, mesh, refel); finite = [all(isfinite, x) for x in coords]
    U = zeros(NF * nd)
    for g in 1:nd
        if finite[g]
            fv = XCTS._exact_fields(m, coords[g]); for f in 1:NF; U[(f - 1) * nd + g] = fv[f]; end
        else
            U[g] = 1.0; U[4nd + g] = 1.0
        end
    end
    dir = Dict{Int, Float64}()
    for g in boundary_dofs(dof, mesh; tags = (Int8(2),))
        fv = XCTS._exact_fields(m, coords[g]); for f in 1:NF; dir[(f - 1) * nd + g] = fv[f]; end
    end
    for g in boundary_dofs(dof, mesh; tags = (Int8(1),))
        fv = (1.0, 0.0, 0.0, 0.0, 1.0); for f in 1:NF; dir[(f - 1) * nd + g] = fv[f]; end
    end
    isd = falses(NF * nd); for d in keys(dir); isd[d] = true; end
    free = findall(!, isd)
    J = XCTS.assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P)
    R = XCTS.assemble_coupled_residual(U, dof, mesh, tq, w, Ji, P)
    return J[free, free], (-R)[free]
end

println("=== preconditioner sweep: single-BH coupled Jacobian (shell mesh) ===")
@printf("%-3s %-9s %-7s | %-22s | %-26s | %-26s | %-22s\n",
        "p", "freeDOF", "nnz", "LU (s)", "GMRES+ILU (it / s / relerr)", "GMRES+AMG (it / s / relerr)", "GMRES+Jac (it / s)")
for p in (2, 3, 4)
    Jf, bf = setup(p)
    n = length(bf)
    # baseline direct LU
    tlu = @elapsed (xlu = lu(Jf) \ bf)
    relto(x) = norm(x .- xlu) / norm(xlu)
    # ILU(τ)
    local itI, tI, eI = -1, 0.0, NaN
    try
        F = ilu(Jf; τ = 0.01)
        Pi = PrecOp((y, x) -> ldiv!(y, F, x), n)
        tI = @elapsed ((xi, sti) = gmres(Jf, bf; N = Pi, ldiv = false, rtol = 1.0e-8, itmax = 1000, memory = 100))
        itI = sti.niter; eI = relto(xi)
    catch e; @printf("   ILU failed: %s\n", e); end
    # AMG (Ruge-Stuben V-cycle)
    local itA, tA, eA = -1, 0.0, NaN
    try
        ml = ruge_stuben(Jf)
        pa = aspreconditioner(ml)
        Pa = PrecOp((y, x) -> ldiv!(y, pa, x), n)
        tA = @elapsed ((xa, sta) = gmres(Jf, bf; N = Pa, ldiv = false, rtol = 1.0e-8, itmax = 1000, memory = 100))
        itA = sta.niter; eA = relto(xa)
    catch e; @printf("   AMG failed: %s\n", e); end
    # diagonal Jacobi floor
    local itJ, tJ = -1, 0.0
    try
        dj = Diagonal(1.0 ./ [Jf[i, i] for i in 1:n])
        Pj = PrecOp((y, x) -> mul!(y, dj, x), n)
        tJ = @elapsed ((xj, stj) = gmres(Jf, bf; N = Pj, ldiv = false, rtol = 1.0e-8, itmax = 2000, memory = 100))
        itJ = stj.niter
    catch e; @printf("   Jac failed: %s\n", e); end
    @printf("%-3d %-9d %-7d | LU=%6.2fs            | ILU %4d / %6.2fs / %.1e | AMG %4d / %6.2fs / %.1e | Jac %4d / %6.2fs\n",
            p, n, nnz(Jf), tlu, itI, tI, eI, itA, tA, eA, itJ, tJ)
    flush(stdout)
end
println("PRECOND EXPERIMENT DONE")
