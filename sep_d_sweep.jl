# Step 3a continued: sweep the EXCISED-SPHERE SEPARATION d (their locations ±d/2),
# with the best knobs from the L/A sweep (A≈d centres each hole in its big-cube half,
# small L). Does moving the holes closer/farther reduce the frustum shear? The shear
# is driven by the hole-cube-face (~2L) vs big-cube-face (~d) size mismatch, so d/L
# matters. Measures mesh_quality scaled-J + linear 1/r Laplace Linf at p=2,4.
# SAFE: p≤4 only, local.
#
# Run: julia -t 1 --project=. sep_d_sweep.jl

using HexMeshes
using HexMeshes: make_two_ball_mesh, mesh_quality
using HexCGSEM
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                assemble_stiffness, dof_coords, boundary_dofs, solve_dirichlet
using Printf

const R1 = 1.0

function lin_linf(mesh, p, d)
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

# centred (A=d), small L; sweep d from 2× closer to 2× farther than the d=8 baseline.
configs = [(d, L) for d in (4.0, 6.0, 8.0, 12.0, 16.0) for L in (1.2, 1.5)]

mk(d, L) = make_two_ball_mesh(Float64, R1, Inf, d, 2; mode = :separated, inner_bc = :dirichlet, L = L, A = d)

@printf("SEPARATION sweep (R1=%.1f, A=d centred, Mc=2, i⁰); scaled-J ↑, Linf ↓ better\n\n", R1)
flush(stdout)
lin_linf(make_two_ball_mesh(Float64, R1, Inf, 8.0, 1; mode = :separated, inner_bc = :dirichlet, L = 1.5, A = 8.0), 2, 8.0)  # warm-up
@printf("%-18s  Ne   minSJ      frSJ       Linf(p2)   Linf(p4)\n", "d  L  (A=d)")
@printf("%s\n", "-"^78)
flush(stdout)
for (d, L) in configs
    local mesh
    try
        mesh = mk(d, L)
    catch e
        @printf("d=%.0f L=%.1f  CONSTRUCT ERROR: %s\n", d, L, sprint(showerror, e))
        flush(stdout)
        continue
    end
    q = mesh_quality(mesh; nodes = range(0.0, 1.0; length = 5))
    pp = q.per_patch
    frust = 13:min(24, length(pp))
    frsj = minimum(pp[i].min_scaled_jacobian for i in frust)
    e2 = lin_linf(mesh, 2, d)
    e4 = lin_linf(mesh, 4, d)
    @printf("d=%-4.0f L=%.1f       %4d  %.3e  %.3e  %.3e  %.3e\n", d, L, mesh.Ne, q.min_scaled_jacobian, frsj, e2, e4)
    flush(stdout)
end
@printf("\n=== SEP D SWEEP DONE ===\n")
flush(stdout)
