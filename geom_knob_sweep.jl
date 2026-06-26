# Step 2 + 3a: do the EXPOSED make_two_ball_mesh geometry knobs (L, A, R_mid; cell
# counts) reduce the frustum shear and speed up convergence — without touching
# HexMeshes? For each config report (a) mesh_quality scaled-J (min + worst patches)
# and (b) the linear 1/r-monopole Laplace error at p=2,4 (the convergence metric).
#
# Geometric lead: hole centre x=±d/2; its half of the big cube is x∈[0,A], centred
# at A/2. A≈d centres the hole (A/2≈d/2) ⇒ less frustum shear; larger L thins the
# frustum. Both are kwargs of make_two_ball_mesh. R_mid defaults to 1.5√3·A.
#
# SAFE: p≤4 only (the 60 GB blow-up was p=8/Mc=4 direct LU). p=6 confirmation of the
# winner is done separately on the cluster.
#
# Run: julia -t 1 --project=. geom_knob_sweep.jl

using HexMeshes
using HexMeshes: make_two_ball_mesh, mesh_quality
using HexCGSEM
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                assemble_stiffness, dof_coords, boundary_dofs, solve_dirichlet
using Printf

const d = 8.0
const R1 = 1.0

function lin_linf(mesh, p)
    a = d / 2
    uex(x) = 1 / hypot(x[1] - a, x[2], x[3]) + 1 / hypot(x[1] + a, x[2], x[3])
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    qr = QuadratureRule(refel, 2p)
    tq = TensorQuadrature(refel, qr, Val(3))
    K = assemble_stiffness(dof, mesh, tq)
    Xg = dof_coords(dof, mesh, refel)
    b = zeros(dof.ndofs)
    dvals = Dict(g => (isfinite(Xg[g][1]) ? uex(Xg[g]) : 0.0) for g in boundary_dofs(dof, mesh))
    u = solve_dirichlet(K, b, dvals, dof.ndofs)
    return maximum(abs(u[g] - uex(Xg[g])) for g in eachindex(u) if isfinite(Xg[g][1]))
end

# Refinement around the winner (A≈d=8 centres the holes, small L). R1<L required.
configs = [("baseline L1.5 A=11 M2", (Mc = 2,)),
           ("A=7.5 L1.2 M2", (Mc = 2, L = 1.2, A = 7.5)),
           ("A=7.5 L1.5 M2", (Mc = 2, L = 1.5, A = 7.5)),
           ("A=8 L1.2 M2", (Mc = 2, L = 1.2, A = 8.0)),
           ("A=8 L1.5 M2", (Mc = 2, L = 1.5, A = 8.0)),
           ("A=8.5 L1.2 M2", (Mc = 2, L = 1.2, A = 8.5)),
           ("A=8.5 L1.5 M2", (Mc = 2, L = 1.5, A = 8.5)),
           ("A=8 L1.2 M3", (Mc = 3, L = 1.2, A = 8.0))]

function mk(c)
    Mc = get(c, :Mc, 2)
    kw = Base.structdiff(c, NamedTuple{(:Mc,)})    # all knobs except Mc → kwargs
    return make_two_ball_mesh(Float64, R1, Inf, d, Mc; mode = :separated, inner_bc = :dirichlet, kw...)
end

@printf("GEOMETRY-KNOB sweep (separated d=%.1f, R1=%.1f, i⁰); scaled-J ↑ and Linf ↓ are better\n\n", d, R1)
flush(stdout)
# warm-up compile
lin_linf(mk((Mc = 1,)), 2)
@printf("%-30s  Ne   minSJ    fr-patch-SJ   Linf(p2)   Linf(p4)\n", "config")
@printf("%s\n", "-"^92)
flush(stdout)
for (lbl, c) in configs
    local mesh
    try
        mesh = mk(c)
    catch e
        @printf("%-30s  CONSTRUCT ERROR: %s\n", lbl, sprint(showerror, e))
        flush(stdout)
        continue
    end
    q = mesh_quality(mesh; nodes = range(0.0, 1.0; length = 5))
    # frustum patches are ~13-24; report the min scaled-J among them
    pp = q.per_patch
    frust = 13:min(24, length(pp))
    frsj = minimum(pp[i].min_scaled_jacobian for i in frust)
    e2 = lin_linf(mesh, 2)
    e4 = lin_linf(mesh, 4)
    @printf("%-30s %4d  %.3e  %.3e    %.3e  %.3e\n", lbl, mesh.Ne, q.min_scaled_jacobian, frsj, e2, e4)
    flush(stdout)
end
@printf("\n=== GEOM KNOB SWEEP DONE ===\n")
flush(stdout)
