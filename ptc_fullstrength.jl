# M8 — Pseudo-transient continuation (Ψtc) on the COLD full-strength close binary.
#
# M6/M7 showed the full-strength (width=Inf) close binary stalls under both a cold
# Newton start and a fixed-mesh width continuation, because the backtracking line
# search collapses just outside the quadratic basin. Ψtc regularizes the assembled
# Jacobian with the block mass matrix and adapts a pseudo-time Δτ (SER), rotating the
# step toward a robust descent direction. This script tries the cold, full-strength
# solve with globalization=:ptc — no continuation, no attenuation.
#
# Run: JULIA_EXCLUSIVE=1 julia -t N --project=. ptc_fullstrength.jl [p] [dt0]

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

p = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
dt0 = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 1.0
d = 3.0
M = 1.0

m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])
mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                          inner_bc = :dirichlet, mode = :touching)
dof = DofHandler(mesh, p)
@printf("M8 Ψtc cold full-strength binary: p=%d Ne=%d total DOFs=%d threads=%d BLAS=%d dt0=%.3g\n",
        p, mesh.Ne, 5 * dof.ndofs, Threads.nthreads(), BLAS.get_num_threads(), dt0)
flush(stdout)

# warm-up: compile the :ptc path (maxit=2).
let mw = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                            inner_bc = :dirichlet, mode = :touching)
    solve_xcts(m, mw, 2; init = :seed, method = :tangent, globalization = :ptc, maxit = 2, ptc_dt0 = dt0)
end
@printf("warm-up compiled.\n\n")
flush(stdout)

t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :tangent, globalization = :ptc,
                            verbose = true, maxit = 200, ptc_dt0 = dt0)
h = s.result.history
@printf("\nRESULT: converged=%s  iters=%d  resid %.3e → %.3e   (%.0fs)\n",
        s.result.converged, length(h) - 1, h[1], h[end], t)
@printf("  residual history: %s\n", join((@sprintf("%.3e", r) for r in h), "  "))
@printf("  deviation from seed: ψ=%.3e  β=%.3e  Q=%.3e\n", s.relψ, s.relβ, s.relQ)
@printf("=== M8 DONE ===\n")
flush(stdout)
