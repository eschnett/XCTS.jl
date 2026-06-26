# M7 — Fixed-mesh continuation to a CONVERGED full-strength binary.
#
# M6 showed the full-strength (width=Inf) close binary stalls under a cold Newton
# start at every degree tried (p=2 plateau 1.19, p=4 plateau 0.72 — line search
# collapses). The remedy is continuation: start from the known-convergent attenuated
# binary (width=1.5) and walk the attenuation toward full strength on a FIXED mesh,
# feeding each converged solution forward as the next Newton initial guess.
#
# Continuation parameter s = 1/width²:  s = 1/1.5² ≈ 0.444 is the convergent anchor,
# s = 0 is EXACTLY width=Inf (full strength) — reachable with finite steps, no proxy.
# Adaptive: grow the step after a converged solve, halve it after a failure; give up
# only when the step floor is hit (a genuine obstruction → escalate to M8).
#
# The mesh (and hence the DOF layout) is independent of the attenuation, so each
# solution vector is a valid initial guess for the next width — that is what makes
# this a fixed-mesh continuation.
#
# Run: JULIA_EXCLUSIVE=1 julia -t N --project=. continuation_width.jl [p]

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

p = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
glob = length(ARGS) ≥ 2 ? Symbol(ARGS[2]) : :linesearch   # :linesearch | :ptc
d = 3.0
M = 1.0

mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                          inner_bc = :dirichlet, mode = :touching)
dof = DofHandler(mesh, p)
@printf("M7 width-continuation: d=%.1f, M=%.1f each, FIXED touching two-ball mesh\n", d, M)
@printf("       Ne=%d, p=%d, ndofs/field=%d, total DOFs=%d, threads=%d, BLAS=%d, globalization=%s\n\n",
        mesh.Ne, p, dof.ndofs, 5 * dof.ndofs, Threads.nthreads(), BLAS.get_num_threads(), glob)
flush(stdout)

width_of(s) = s ≤ 0 ? Inf : 1 / sqrt(s)
mk(s) = (w = width_of(s);
         SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = w),
                               (mass = M, position = (-d / 2, 0.0, 0.0), width = w)]))

function trysolve(s, U0)
    m = mk(s)
    return U0 === nothing ? solve_xcts(m, mesh, p; init = :seed, method = :tangent, globalization = glob, maxit = 120) :
           solve_xcts(m, mesh, p; u0 = U0, method = :tangent, globalization = glob, maxit = 120)
end

# Anchor solve at width=1.5 (s≈0.444), cold seed.
s = 1 / 1.5^2
@printf("anchor: s=%.4f (width=%.3f), cold :seed ...\n", s, width_of(s))
flush(stdout)
t = @elapsed sol = trysolve(s, nothing)
h = sol.result.history
@printf("  converged=%s iters=%d resid %.2e→%.2e (%.0fs)\n\n",
        sol.result.converged, sol.result.iters, h[1], h[end], t)
flush(stdout)
if !sol.result.converged
    @printf("FAILED at the anchor width — continuation cannot begin.\n=== M7 DONE ===\n")
    flush(stdout)
    exit(0)
end
U = sol.U

target = 0.0                          # s = 0  ⇔  width = Inf  (full strength)
step = 0.05                           # initial decrement in s
stepfloor = 1.0e-3
n = 1
while s > target
    global s, U, step, n, sol, t, h
    n += 1
    snext = max(s - step, target)
    @printf("step %d: s %.4f → %.4f  (width %.3f → %.3f), warm-started ...\n",
            n, s, snext, width_of(s), width_of(snext))
    flush(stdout)
    t = @elapsed sol = trysolve(snext, U)
    h = sol.result.history
    @printf("  converged=%s iters=%d resid %.2e→%.2e (%.0fs)\n",
            sol.result.converged, sol.result.iters, h[1], h[end], t)
    flush(stdout)
    if sol.result.converged
        s = snext
        U = sol.U
        step = min(step * 1.5, 0.1)
    else
        step /= 2
        if step < stepfloor
            @printf("\nSTALLED: cannot advance past s=%.4f (width=%.3f) even with Δs=%.4g.\n",
                    s, width_of(s), step)
            @printf("   → genuine obstruction; escalate to M8 (pseudo-transient continuation).\n")
            break
        end
    end
end

if s ≤ target
    @printf("\n=== M7 SUCCESS: reached s=0 (width=Inf, FULL STRENGTH) with a CONVERGED solve ===\n")
    @printf("   final deviation from seed: ψ=%.3e β=%.3e Q=%.3e\n", sol.relψ, sol.relβ, sol.relQ)
end
@printf("=== M7 DONE ===\n")
flush(stdout)
