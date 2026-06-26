# Does the SEPARATED binary CONVERGE once the near-hole region is properly resolved?
# The coarse auto-mesh (M=1, M_h=1) gives each hole far less resolution than the
# single-BH shell mesh that reached machine precision. This sweep refines the mesh
# (cells-per-cube-edge Mc, near-hole radial cells M_h) and degree p, cheapest first,
# watching whether the residual floor falls to ~1e-10 (true convergence) rather than
# stalling. Direct tangent-LU (fast and predictable at p≤4 / M≤2).
#
# Run: julia -t N --project=. refine_sweep.jl [d]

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
mkmesh(Mc, Mh) = make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; mode = :separated,
                                    inner_bc = :dirichlet, M_h = Mh)

# (p, Mc, Mh) — cheapest first; refine near-hole resolution and p.
configs = [(2, 1, 3), (2, 2, 3), (3, 2, 3), (2, 2, 4), (4, 2, 3)]

@printf("REFINE sweep (does the separated binary converge when resolved?): d=%.1f, threads=%d BLAS=%d\n\n",
        d, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)
let
    solve_xcts(m, mkmesh(1, 3), 2; init = :seed, method = :tangent, maxit = 2)
end
@printf("warm-up compiled.\n\n")
flush(stdout)

for (p, Mc, Mh) in configs
    mesh = mkmesh(Mc, Mh)
    dof = DofHandler(mesh, p)
    @printf("### p=%d Mc=%d Mh=%d :tangent | Ne=%d total DOFs=%d\n", p, Mc, Mh, mesh.Ne, 5 * dof.ndofs)
    flush(stdout)
    local t, s
    try
        t = @elapsed s = solve_xcts(m, mesh, p; init = :seed, method = :tangent, maxit = 50)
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
@printf("=== REFINE SWEEP DONE ===\n")
flush(stdout)
