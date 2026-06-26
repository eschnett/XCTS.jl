# M6 — Resolution check: does the FULL-STRENGTH close binary converge at higher p?
#
# Every binary solve so far was p=2 (under-resolved). The full-strength (width=Inf)
# close binary (d=3, M=1 each) has a COMMON apparent horizon on the seed but the
# coupled Newton solve stalled at p=2 (residual ~1.5, line search collapsed). The
# p=2 stall may simply be under-resolution. This script re-runs that exact config
# at each requested degree p with the tangent Jacobian and init=:seed, reporting
# convergence, Newton iterations, the full residual history, and wall time.
#
# Run: JULIA_EXCLUSIVE=1 julia -t N --project=. binary_pconv.jl [p1 p2 ...]
#      (default p = 4 6; high p is slow on a laptop, intended for Symmetry)

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

ps = isempty(ARGS) ? [4, 6] : parse.(Int, ARGS)
d = 3.0
M = 1.0

# Full-strength superposition: width = Inf disables Gaussian attenuation.
m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])

@printf("M6 FULL-STRENGTH binary: M=%.1f each at (±%.2f, 0, 0), width=Inf (no attenuation)\n", M, d / 2)
@printf("       touching two-ball mesh, compactified to i⁰, init=:seed, method=:tangent\n")
@printf("       julia threads=%d, BLAS threads=%d\n", Threads.nthreads(), BLAS.get_num_threads())
@printf("       degrees to test: %s\n\n", join(ps, ", "))
flush(stdout)

# Warm-up: compile the full solve path at a tiny degree (maxit=2 — convergence is
# irrelevant here, only that every method gets specialized so the timed runs below
# measure solve time, not compilation).
let mw = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                            inner_bc = :dirichlet, mode = :touching)
    solve_xcts(m, mw, 2; init = :seed, method = :tangent, maxit = 2)
end
@printf("warm-up compiled.\n\n")
flush(stdout)

for p in ps
    mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                              inner_bc = :dirichlet, mode = :touching)
    dof = DofHandler(mesh, p)
    @printf("=== p=%d  Ne=%d  ndofs/field=%d  total DOFs=%d ===\n", p, mesh.Ne, dof.ndofs, 5 * dof.ndofs)
    flush(stdout)
    local s, t
    try
        t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :tangent, verbose = true, maxit = 60)
    catch err
        @printf("p=%d: ERRORED: %s\n\n", p, sprint(showerror, err))
        flush(stdout)
        continue
    end
    h = s.result.history
    @printf("p=%d RESULT: converged=%s  iters=%d  resid %.3e → %.3e   (%.1fs)\n",
            p, s.result.converged, s.result.iters, h[1], h[end], t)
    @printf("  residual history: %s\n", join((@sprintf("%.3e", r) for r in h), "  "))
    @printf("  deviation from seed: ψ=%.3e  β=%.3e  Q=%.3e\n\n", s.relψ, s.relβ, s.relQ)
    flush(stdout)
end

@printf("=== M6 DONE ===\n")
flush(stdout)
