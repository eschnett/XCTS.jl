# M8 redo: trust-region Powell dogleg vs the backtracking line search on the
# stalling full-strength separated binary (default d=8 mesh — the clean line-search
# baseline: p2 stalls rel≈0.034, p4 rel≈0.006). DISCRIMINATOR: if the dogleg drives
# the residual much lower (→1e-10), the stall was globalization; if it ALSO floors at
# the same rel, it's a true ‖R‖ local-min ⇒ resolution/mesh-bound.
#
# Run: julia -t N --project=. dogleg_test.jl [p]   (p=2 small/safe; p=4 ok locally)

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

d = 8.0
M = 1.0
p = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])
mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 1; mode = :separated, inner_bc = :dirichlet)
@printf("DOGLEG test: d=%.1f full-strength, default mesh Ne=%d, p=%d, threads=%d BLAS=%d\n",
        d, mesh.Ne, p, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)
let
    solve_xcts(m, mesh, 2; init = :seed, method = :tangent, globalization = :linesearch, maxit = 2)
    solve_xcts(m, mesh, 2; init = :seed, method = :tangent, globalization = :dogleg, maxit = 2)
end
@printf("compiled.\n\n")
flush(stdout)
for glob in (:linesearch, :dogleg)
    local t, s
    t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :tangent, globalization = glob,
                                verbose = true, maxit = 80)
    h = s.result.history
    @printf("\n%-11s p=%d: converged=%s iters=%d  resid %.3e→%.3e  rel=%.2e  devβ=%.2e  (%.0fs)\n",
            glob, p, s.result.converged, length(h) - 1, h[1], h[end], h[end] / h[1], s.relβ, t)
    @printf("  history: %s\n", join((@sprintf("%.2e", r) for r in h), " "))
    flush(stdout)
end
@printf("\n=== DOGLEG TEST DONE ===\n")
flush(stdout)
