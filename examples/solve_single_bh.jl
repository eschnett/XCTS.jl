# M1 demonstration: solve the XCTS Hamiltonian constraint for a single black hole
# on a compactified spherical-shell mesh (`make_shell_mesh` with R2 = Inf), and show
# spectral convergence of the conformal factor ψ to the analytic Kerr-Schild value —
# past the ~2e-4 cap of the old unstructured-curved-tet (Gridap) discretization,
# down to machine precision.
#
# Two excision boundary conditions are compared:
#   * Dirichlet-to-background  (ψ = ψ_exact on the excision sphere; the default), and
#   * the Cook-Pfeiffer θ = 0 apparent-horizon Robin condition (`horizon_bc = true`),
#     which forces the excision sphere to be a marginally trapped surface. For a
#     horizon-fitted sphere (R1 = r₊) it recovers the same background ψ — but is now
#     self-consistent rather than tied to the analytic data.
#
# Run (threaded recommended — the free-data precompute parallelizes):
#     JULIA_NUM_THREADS=8 julia --project=. examples/solve_single_bh.jl
#
# Optional CLI args:  spin (Kerr a, default 0.0)   R1 (excision radius, default 1.5)

using XCTS
using HexMeshes: make_shell_mesh
using Printf

spin = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 0.0
R1 = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 1.5
M = 1.0

m = SuperposedKerrSchild([(mass = M, spin = spin)])   # width = Inf ⇒ bare Kerr-Schild
makemesh(r1) = make_shell_mesh(Float64, r1, Inf, 2; M_r = 4, inner_bc = :dirichlet)

@printf("Single-BH XCTS Hamiltonian (mass=%.1f, spin=%.3f), compactified to i⁰\n", M, spin)
@printf("M_ang=2, M_rad=4  —  p-refinement (spectral)\n\n")

@printf("[1] Dirichlet-to-background excision at R1=%.2f\n", R1)
@printf("%3s | %5s | %12s | %s\n", "p", "iters", "rel L²", "rate")
prev = NaN
for p in (2, 4, 6, 8)
    sol = solve_hamiltonian(m, makemesh(R1), p)
    rate = isnan(prev) ? "" : @sprintf("×%.0f", prev / sol.relL2)
    @printf("%3d | %5d | %.4e | %7s\n", p, sol.result.iters, sol.relL2, rate)
    flush(stdout)
    global prev = sol.relL2
end

# Apparent-horizon Robin BC. The excision sphere must be horizon-fitted for the
# background to be the solution; the spherical level-set BC is exact for spin = 0
# (Schwarzschild horizon r₊ = 2M). For spin ≠ 0 the horizon is oblate, so the
# spherical excision recovers a perturbed (still self-consistent) data set.
rplus = M + sqrt(max(M^2 - (spin * M)^2, 0.0))            # Kerr-Schild horizon radius
@printf("\n[2] Cook-Pfeiffer θ=0 apparent-horizon Robin BC, horizon-fitted R1=r₊=%.3f\n", rplus)
@printf("%3s | %5s | %12s | %s\n", "p", "iters", "rel L²", "rate")
prev = NaN
for p in (2, 4, 6, 8)
    sol = solve_hamiltonian(m, makemesh(rplus), p; horizon_bc = true)
    rate = isnan(prev) ? "" : @sprintf("×%.0f", prev / sol.relL2)
    @printf("%3d | %5d | %.4e | %7s\n", p, sol.result.iters, sol.relL2, rate)
    flush(stdout)
    global prev = sol.relL2
end
