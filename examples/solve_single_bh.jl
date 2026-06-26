# M1 demonstration: solve the XCTS Hamiltonian constraint for a single black hole
# on a compactified spherical-shell mesh, and show spectral convergence of the
# conformal factor ψ to the analytic Kerr-Schild value — past the ~2e-4 cap of the
# old unstructured-curved-tet (Gridap) discretization, down to machine precision.
#
# Run (threaded recommended — the free-data precompute parallelizes):
#     JULIA_NUM_THREADS=8 julia --project=. examples/solve_single_bh.jl
#
# Optional CLI args:  spin (Kerr a, default 0.0)   R1 (excision radius, default 1.5)

using XCTS
using HexMeshes: make_compactified_shell_mesh
using Printf

spin = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 0.0
R1 = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 1.5

m = SuperposedKerrSchild([(mass = 1.0, spin = spin)])   # width = Inf ⇒ bare Kerr-Schild
@printf("Single-BH XCTS Hamiltonian (mass=1, spin=%.3f), excision R1=%.2f, compactified to i⁰\n", spin, R1)
@printf("M_ang=2, M_rad=4  —  p-refinement (spectral)\n")
@printf("%3s | %5s | %-21s | %12s | %7s | %s\n", "p", "iters", "residual first→last", "rel L²", "rate", "time")

prev = NaN
for p in (2, 4, 6, 8)
    mesh = make_compactified_shell_mesh(Float64, R1, 2; M_r = 4)
    t = @elapsed sol = solve_hamiltonian(m, mesh, p)
    h = sol.result.history
    rate = isnan(prev) ? "" : @sprintf("×%.0f", prev / sol.relL2)
    @printf("%3d | %5d | %.2e → %.2e | %.4e | %7s | %.1fs\n",
            p, sol.result.iters, h[1], h[end], sol.relL2, rate, t)
    flush(stdout)
    global prev = sol.relL2
end
