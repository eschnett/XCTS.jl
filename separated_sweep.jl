# "Where are we now" resolution sweep for the SEPARATED binary (d fixed). Compiles
# once, then runs several (p, mesh-density, solver) configs, reporting Newton
# convergence + wall time + deviation-from-seed. Answers: does the well-separated
# binary converge cleanly once the near-hole region is resolved (raise p and/or the
# radial cell count M_h), and does the matrix-free (unpreconditioned) GMRES work?
#
# Run: julia -t N --project=. separated_sweep.jl [d]

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf
using LinearAlgebra: BLAS

d = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 8.0
M = 1.0
m = SuperposedKerrSchild([(mass = M, position = (d / 2, 0.0, 0.0), width = Inf),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = Inf)])

mkmesh(Mc, Mh) = Mh > 0 ?
                 make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; mode = :separated, inner_bc = :dirichlet, M_h = Mh) :
                 make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; mode = :separated, inner_bc = :dirichlet)

# (p, Mc, Mh, method) — :tangent (direct) configs FIRST so the key convergence data
# prints before the expensive matrix-free :gmres path compiles.
configs = [(2, 1, 0, :tangent),     # baseline (expect stall — under-resolved)
           (4, 1, 0, :tangent),     # raise p on the coarse mesh
           (4, 1, 3, :tangent),     # + resolve the near-hole radial direction
           (6, 1, 0, :tangent),
           (6, 1, 3, :tangent),
           (4, 1, 0, :gmres)]       # matrix-free, unpreconditioned (GMRES iters logged)

@printf("SEPARATED sweep: d=%.1f, M=%.1f each, width=Inf, mode=:separated, i⁰, threads=%d BLAS=%d\n\n",
        d, M, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)
# Warm up only :tangent (cheap). The matrix-free :gmres path is expensive to compile
# (ForwardDiff over the whole coupled residual) and is compiled lazily when the first
# :gmres config runs — so it never blocks the direct-solver results below.
let
    solve_xcts(m, mkmesh(1, 0), 2; init = :seed, method = :tangent, maxit = 2)
end
@printf("warm-up compiled (:tangent).\n\n")
flush(stdout)

for (p, Mc, Mh, meth) in configs
    mesh = mkmesh(Mc, Mh)
    dof = DofHandler(mesh, p)
    @printf("### p=%d Mc=%d Mh=%s method=%s | Ne=%d total DOFs=%d\n",
            p, Mc, Mh > 0 ? string(Mh) : "auto", meth, mesh.Ne, 5 * dof.ndofs)
    flush(stdout)
    local t, s
    try
        # verbose for :gmres so the GMRES iteration count per Newton step is logged
        # (the key matrix-free metric — tells us how badly a preconditioner is needed).
        t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = meth, maxit = 60,
                                    verbose = (meth === :gmres), gmres_itmax = 800)
    catch e
        @printf("  ERROR: %s\n\n", sprint(showerror, e))
        flush(stdout)
        continue
    end
    h = s.result.history
    @printf("  converged=%s  iters=%d  resid %.3e → %.3e  (%.0fs) | dev ψ=%.2e β=%.2e Q=%.2e\n",
            s.result.converged, length(h) - 1, h[1], h[end], t, s.relψ, s.relβ, s.relQ)
    @printf("  history: %s\n\n", join((@sprintf("%.2e", r) for r in h), " "))
    flush(stdout)
end
@printf("=== SWEEP DONE ===\n")
flush(stdout)
