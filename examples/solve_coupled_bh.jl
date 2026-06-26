# M3 demonstration: the full 5-field coupled XCTS solve (ψ, βⁱ, Q=αψ) for a single
# black hole on a compactified shell, showing spectral convergence of all three
# fields to the analytic background.
#
# Run (threaded recommended): JULIA_NUM_THREADS=8 julia --project=. examples/solve_coupled_bh.jl
# Optional CLI args: spin (Kerr a, default 0.0)   R1 (excision radius, default 1.5)
#
# Uses the default pointwise-tangent Jacobian (method=:tangent): AD only the small
# per-Gauss flux/source map, assemble via basis contractions, direct LU. ~20×
# faster than the element-AD Jacobian (pass method=:lu or :gmres to compare).

using XCTS
using HexMeshes: make_compactified_shell_mesh
using Printf

spin = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 0.0
R1 = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 1.5
m = SuperposedKerrSchild([(mass = 1.0, spin = spin)])

@printf("Coupled 5-field XCTS (mass=1, spin=%.3f), excision R1=%.2f, compactified to i⁰\n", spin, R1)
@printf("%3s | %8s | %5s | %-21s | %10s %10s %10s | %s\n",
        "p", "dof/fld", "iters", "residual first→last", "relψ", "relβ", "relQ", "time")
for p in (2, 3, 4, 5)
    mesh = make_compactified_shell_mesh(Float64, R1, 2; M_r = 2)
    t = @elapsed s = solve_xcts(m, mesh, p)
    h = s.result.history
    @printf("%3d | %8d | %5d | %.2e → %.2e | %.3e %.3e %.3e | %.0fs\n",
            p, s.dof.ndofs, s.result.iters, h[1], h[end], s.relψ, s.relβ, s.relQ, t)
    flush(stdout)
end
