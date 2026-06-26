# Per-Newton-step cost breakdown for the coupled mortar XCTS solve, to locate the
# bottleneck (Jacobian assembly vs the mortar reduction Cᵀ J C vs the direct LU) and
# how it scales with p and with near-field resolution M.

using XCTS
using HexMeshes
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                gauss_weights, gauss_jacobian_inv, precompute_gauss, solve_dirichlet_lu,
                build_constraints, boundary_dofs
using SparseArrays: sparse, blockdiag, nnz, SparseMatrixCSC
using LinearAlgebra: transpose
using ForwardDiff: ForwardDiff
using StaticArrays: SVector
using Printf

const NF = 5

function bench(Mn::Int, p::Int; Mf::Int = 2)
    mesh = make_two_hole_ball_mortar_mesh(Float64, 0.5, Inf, 1.5, Mn;
              M_f = Mf, M_h = 1, M_i = 1, M_s = 2, inner_bc = :dirichlet, outer_bc = :dirichlet)
    m = XCTS.SuperposedKerrSchild([(mass = 0.275, position = ( 0.75, 0.0, 0.0), width = Inf),
                                   (mass = 0.275, position = (-0.75, 0.0, 0.0), width = Inf)])
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p); nd = dof.ndofs
    tq = TensorQuadrature(refel, QuadratureRule(refel, p + 2), Val(3))
    tC = @elapsed ((C, indep) = build_constraints(dof, mesh, refel))
    nind = length(indep); ncpl = NF * nind
    w = gauss_weights(mesh, tq); Ji = gauss_jacobian_inv(mesh, tq)
    freedata(x) = XCTS.CoupledFreeData(XCTS.inverse_conformal_metric(m, x), XCTS.conformal_metric(m, x),
        XCTS.conformal_christoffel(m, x), XCTS.conformal_ricci_scalar(m, x), XCTS.mean_curvature(m, x),
        ForwardDiff.gradient(y -> XCTS.mean_curvature(m, y), SVector{3, Float64}(x)))
    tP = @elapsed (P = precompute_gauss(mesh, tq, freedata))

    coords = dof_coords(dof, mesh, refel); finite = [all(isfinite, x) for x in coords]
    U = zeros(NF * nd)
    for g in 1:nd
        if finite[g]
            fv = XCTS._exact_fields(m, coords[g]); for f in 1:NF; U[(f - 1) * nd + g] = fv[f]; end
        else
            U[g] = 1.0; U[4nd + g] = 1.0
        end
    end
    # reduced Dirichlet (inner tag 2 → exact, outer tag 1 → i⁰), on independent columns
    colof = Dict(g => k for (k, g) in enumerate(indep))
    dir_w = Dict{Int, Float64}()
    for g in boundary_dofs(dof, mesh; tags = (Int8(2),))
        fv = XCTS._exact_fields(m, coords[g]); for f in 1:NF; dir_w[(f - 1) * nind + colof[g]] = fv[f]; end
    end
    for g in boundary_dofs(dof, mesh; tags = (Int8(1),))
        fv = (1.0, 0.0, 0.0, 0.0, 1.0); for f in 1:NF; dir_w[(f - 1) * nind + colof[g]] = fv[f]; end
    end
    zerodir_w = Dict{Int, Float64}(d => 0.0 for d in keys(dir_w))

    Ccpl = blockdiag(C, C, C, C, C)
    local tJ, tT, tLU, nnzJ, nnzJr = 0.0, 0.0, 0.0, 0, 0
    for rep in 1:2   # rep 1 = compile, rep 2 = timed
        GC.gc()
        tJ = @elapsed (J = XCTS.assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P))
        tT = @elapsed (Jr = sparse(transpose(Ccpl) * J * Ccpl))
        b = rand(ncpl)
        tLU = @elapsed solve_dirichlet_lu(Jr, b, zerodir_w, ncpl)
        nnzJ = nnz(J); nnzJr = nnz(Jr)
    end
    @printf("M=%d p=%d | Ne=%-5d nd/f=%-7d indep/f=%-7d reduced=%-7d | nnz(Jr)=%-9d | build_C=%4.1fs precomp=%4.1fs | ASSEMBLE=%6.2fs  CᵀJC=%6.2fs  LU=%7.2fs  | iter≈%6.1fs\n",
            Mn, p, mesh.Ne, nd, nind, ncpl, nnzJr, tC, tP, tJ, tT, tLU, tJ + tT + tLU)
    flush(stdout)
end

println("=== coupled mortar Newton-step cost breakdown (binary M=0.275, d=1.5, R1=0.5) ===")
for (Mn, p) in [(2, 2), (2, 3), (4, 2), (4, 3)]
    bench(Mn, p)
end
println("BENCH DONE")
