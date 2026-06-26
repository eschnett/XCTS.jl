# "Where are we now" probe for SEPARATED (non-touching) binary black holes.
#
# The close (touching, d=3) full-strength binary won't converge (M6–M8). This probe
# switches to WELL-SEPARATED holes on the default :separated two-ball mesh, where the
# superposition is nearly two isolated single-BH solves (which already reach machine
# precision). It reports, for the full-strength (width=Inf) binary:
#   • convergence (Newton residual history, iterations, wall time),
#   • deviation from the superposed seed (shrinks with separation),
# for either the direct tangent-LU solver or the matrix-free (unpreconditioned) GMRES.
#
# Run: julia -t N --project=. separated_probe.jl [d] [p] [method]
#   d       centre separation (centres at ±d/2; default 8.0; need d>3 for :separated)
#   p       polynomial degree (default 3)
#   method  :tangent (direct LU) | :gmres (matrix-free, no preconditioner) | :lu

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

d = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 8.0
p = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 3
method = length(ARGS) ≥ 3 ? Symbol(ARGS[3]) : :tangent
Mc = length(ARGS) ≥ 4 ? parse(Int, ARGS[4]) : 1       # cells per cube-face edge (mesh density)
Mh = length(ARGS) ≥ 5 ? parse(Int, ARGS[5]) : 0       # radial cells from hole sphere to cube (0 ⇒ auto)
M = 1.0

mkmesh() = Mh > 0 ?
           make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; mode = :separated, inner_bc = :dirichlet, M_h = Mh) :
           make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; mode = :separated, inner_bc = :dirichlet)

m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])
mesh = mkmesh()
dof = DofHandler(mesh, p)
@printf("SEPARATED binary: M=%.1f each at (±%.2f, 0, 0), d=%.1f, width=Inf, mode=:separated, i⁰\n", M, d / 2, d)
@printf("  Ne=%d  p=%d  Mc=%d  Mh=%s  ndofs/field=%d  total DOFs=%d  method=%s  threads=%d  BLAS=%d\n",
        mesh.Ne, p, Mc, Mh > 0 ? string(Mh) : "auto", dof.ndofs, 5 * dof.ndofs, method,
        Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)

# warm-up compile (p=2, same method, maxit=2).
let mw = mkmesh()
    solve_xcts(m, mw, 2; init = :seed, method = method, maxit = 2)
end
@printf("warm-up compiled.\n\n")
flush(stdout)

t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = method, verbose = true, maxit = 60)
h = s.result.history
@printf("\nRESULT d=%.1f p=%d method=%s: converged=%s  iters=%d  resid %.3e → %.3e   (%.0fs)\n",
        d, p, method, s.result.converged, length(h) - 1, h[1], h[end], t)
@printf("  residual history: %s\n", join((@sprintf("%.3e", r) for r in h), "  "))
@printf("  deviation from superposed seed: ψ=%.3e  β=%.3e  Q=%.3e\n", s.relψ, s.relβ, s.relQ)
@printf("=== PROBE DONE ===\n")
flush(stdout)
