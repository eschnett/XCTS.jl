# Matrix-free (unpreconditioned GMRES) sweep for the SEPARATED binary, d fixed.
# The direct-LU :tangent solver is too slow at p≥4 and infeasible at p≥6 (fill-in),
# yet the resolution trend (floor ↓ ~15×/Δp=2) says we NEED higher p to converge.
# Matrix-free GMRES has no LU fill-in, so it is the only way to probe high p here.
# This run answers: does unpreconditioned GMRES converge the Newton step, and HOW
# MANY GMRES iterations per step (the signal for how badly a preconditioner is
# needed)? verbose=true logs `gmres niter=… solved=…` for every Newton step.
#
# Run: julia -t N --project=. gmres_sweep.jl [d]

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

configs = [(4, 1, 0), (6, 1, 0), (4, 1, 3)]      # all :gmres; p=4 first

@printf("MATRIX-FREE (gmres, NO preconditioner) sweep: d=%.1f, M=%.1f, width=Inf, i⁰, threads=%d BLAS=%d\n\n",
        d, M, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)
let
    solve_xcts(m, mkmesh(1, 0), 2; init = :seed, method = :gmres, maxit = 2, gmres_itmax = 5)
end
@printf("warm-up compiled (:gmres).\n\n")
flush(stdout)

for (p, Mc, Mh) in configs
    mesh = mkmesh(Mc, Mh)
    dof = DofHandler(mesh, p)
    @printf("### p=%d Mc=%d Mh=%s :gmres | Ne=%d total DOFs=%d\n",
            p, Mc, Mh > 0 ? string(Mh) : "auto", mesh.Ne, 5 * dof.ndofs)
    flush(stdout)
    local t, s
    try
        t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :gmres, maxit = 40,
                                    verbose = true, gmres_itmax = 600, gmres_rtol = 1.0e-6)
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
@printf("=== GMRES SWEEP DONE ===\n")
flush(stdout)
