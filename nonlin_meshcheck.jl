# Way-3 reality check: does the ~3× better-quality (centered, A=d) mesh lower the
# NONLINEAR binary's Newton stall floor? Same physics (d=8, full-strength width=Inf),
# same resolution (Mc=1), only the mesh A/L differ — so the relative residual
# reduction h[end]/h[1] (mesh-independent) isolates the mesh-quality effect.
# Baseline (default A) stalled: p2 rel≈0.034, p4 rel≈0.006 (≈2 orders, far from 1e-10).
#
# Run inside a compute allocation: julia -t 8 --project=. nonlin_meshcheck.jl

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

d = 8.0
M = 1.0
m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])

meshes = [("default A=11(def) L1.5", () -> make_two_ball_mesh(Float64, 1.0, Inf, d, 1; mode = :separated, inner_bc = :dirichlet)),
          ("improved A=8 L1.2", () -> make_two_ball_mesh(Float64, 1.0, Inf, d, 1; mode = :separated, inner_bc = :dirichlet, A = 8.0, L = 1.2))]

@printf("WAY-3 nonlinear mesh-quality reality check: d=%.1f full-strength, Mc=1, :tangent, init=:seed\n", d)
@printf("  threads=%d BLAS=%d  (relreduction h_end/h_1 ≪1e-10 = converged; ~1e-2 = stalled)\n\n",
        Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)
let mh = meshes[1][2]()
    solve_xcts(m, mh, 2; init = :seed, method = :tangent, maxit = 2)   # warm-up compile
end
@printf("warm-up compiled.\n\n")
flush(stdout)

for (lbl, mkmesh) in meshes
    mesh = mkmesh()
    for p in (2, 4)
        dof = DofHandler(mesh, p)
        local t, s
        try
            t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :tangent, maxit = 50)
        catch e
            @printf("%-24s p=%d  ERROR: %s\n", lbl, p, sprint(showerror, e))
            flush(stdout)
            continue
        end
        h = s.result.history
        @printf("%-24s p=%d Ne=%d DOFs=%d: converged=%s iters=%d  resid %.3e→%.3e  rel=%.2e  devβ=%.2e  (%.0fs)\n",
                lbl, p, mesh.Ne, 5 * dof.ndofs, s.result.converged, length(h) - 1, h[1], h[end], h[end] / h[1], s.relβ, t)
        @printf("    history: %s\n", join((@sprintf("%.2e", r) for r in h), " "))
        flush(stdout)
    end
end
@printf("\n=== MESHCHECK DONE ===\n")
flush(stdout)
