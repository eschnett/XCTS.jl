# Single black hole (for testing): the full 5-field coupled XCTS solve on a one-hole
# MORTAR mesh, compactified to i⁰, with the SpEC isolated-horizon excision BCs
# (Cook–Pfeiffer θ=0 Robin on ψ + no-shear shift). The excision is horizon-fitted
# (R1 = r₊ = 2M), so the non-rotating solve recovers the analytic Kerr-Schild
# background — spectral p-convergence of (ψ, βⁱ, Q) toward machine precision, far past
# the ~2e-4 cap of the old unstructured-curved-tet discretization. Uses the direct LU
# (`linear = :lu`) for this machine-precision validation; the binary uses matrix-free Newton–Krylov.
#
# (The free data supports arbitrary mass and spin; a spinning hole additionally needs
# its horizon angular velocity in the no-shear shift, `horizon_omega = [kerr_horizon_omega(M, a)]`,
# and then comes close to its background, not onto it: its Kerr-Schild horizon is not a round
# sphere. This demo uses the non-spinning Schwarzschild case for the clean check.)
#
# Run (threaded recommended): JULIA_NUM_THREADS=8 julia --project=. examples/solve_single_bh.jl

using XCTS
using HexMeshes: make_one_hole_ball_mortar_mesh
using Printf

M = 1.0                                              # single hole: bare mass = 1
rplus = 2M                                           # Schwarzschild horizon radius r₊ = 2M
m = SuperposedKerrSchild([(mass = M,)])              # width = Inf ⇒ bare Kerr-Schild
makemesh() = make_one_hole_ball_mortar_mesh(Float64, rplus, Inf, 2; M_f = 2, M_h = 1, M_i = 1,
                                            M_s = 1, inner_bc = :dirichlet)

@printf("Single-BH coupled XCTS (mass=%.1f), one-hole mortar mesh, compactified to i⁰\n", M)
@printf("isolated-horizon excision BCs (θ=0 Robin on ψ + no-shear shift), horizon-fitted R1=r₊=%.2f\n\n", rplus)
@printf("%3s | %5s | %12s %12s %12s | %s\n", "p", "iters", "relψ", "relβ", "relQ", "time")
for p in (2, 4)
    t = @elapsed s = solve_xcts(m, makemesh(), p; mortar = true, horizon_bc = true, shift_bc = true,
                                init = :seed, linear = :lu)
    @printf("%3d | %5d | %.4e %.4e %.4e | %.0fs\n", p, s.result.iters, s.relψ, s.relβ, s.relQ, t)
    flush(stdout)
end
@printf("\n(spectral: relψ already ~2e-8 at p=4, past the ~2e-4 unstructured-tet cap; higher p\n")
@printf(" and a finer near-hole M reach ~1e-10 — heavier with the direct LU.)\n")
