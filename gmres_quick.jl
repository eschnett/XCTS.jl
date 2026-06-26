# Bounded matrix-free GMRES probe that is guaranteed to COMPLETE: small p, low
# GMRES iteration cap and few Newton steps, so we actually measure how many GMRES
# iterations the (unpreconditioned) coupled Jacobian solve needs per Newton step —
# the key signal for whether a preconditioner is mandatory. verbose=true logs
# `gmres niter=… solved=…` for every Newton step (read from the log after it ends).
#
# Run: julia -t N --project=. gmres_quick.jl [p]

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

d = 8.0
p = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
M = 1.0
m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])
mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 1; mode = :separated, inner_bc = :dirichlet)
dof = DofHandler(mesh, p)
@printf("matrix-free gmres probe: d=%.1f p=%d Ne=%d DOFs=%d threads=%d\n",
        d, p, mesh.Ne, 5 * dof.ndofs, Threads.nthreads())
flush(stdout)
let
    solve_xcts(m, mesh, 2; init = :seed, method = :gmres, maxit = 2, gmres_itmax = 5)
end
@printf("compiled.\n")
flush(stdout)
t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :gmres, verbose = true,
                            maxit = 12, gmres_itmax = 300, gmres_rtol = 1.0e-6)
h = s.result.history
@printf("\nRESULT gmres p=%d: converged=%s iters=%d resid %.3e → %.3e (%.0fs)\n",
        p, s.result.converged, length(h) - 1, h[1], h[end], t)
@printf("history: %s\n", join((@sprintf("%.2e", r) for r in h), " "))
@printf("=== GMRES QUICK DONE ===\n")
flush(stdout)
