# Binary black holes: the supported SpEC superposed-Kerr-Schild construction on a
# two-hole MORTAR mesh, compactified to i⁰, with the isolated-horizon excision BCs
# (Cook–Pfeiffer θ=0 Robin on ψ + no-shear shift incl. orbital corotation), solved by
# matrix-free Newton–Krylov (GMRES with the low-order ILU preconditioner). Reports the independent ADM constraint
# violation, the ADM mass & spin at i⁰, and each hole's apparent-horizon mass & spin.
#
# Mass convention: bare masses sum to 1 (M₁ = M₂ = ½). The excision radius R1 is each
# hole's horizon (r₊ = 2M); the common horizon is approached by decreasing d (see
# `examples/continuation_separation.jl`). Realistic resolutions belong on Symmetry (see `run.sh`);
# this script runs a modest case to demonstrate the pipeline end-to-end. The close
# at-rest binary need not converge (the documented compactness ceiling).
#
# Run (threaded): JULIA_NUM_THREADS=8 julia --project=. examples/solve_binary_bh.jl
# Optional CLI args: d (separation, default 3.0)   p (degree, default 2)   Ω₀ (orbital, default 0.0)

using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement
using StaticArrays: SVector
using Printf

d  = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 3.0
p  = length(ARGS) ≥ 2 ? parse(Int, ARGS[2]) : 2
Ω₀ = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 0.0
M  = 0.5                                              # M₁ = M₂ = ½  (bare masses sum to 1)
R1 = 2M                                               # excision = horizon r₊ = 2M

m = SuperposedKerrSchildSpEC([(mass = M, position = ( d / 2, 0.0, 0.0), width = d),
                              (mass = M, position = (-d / 2, 0.0, 0.0), width = d)])
mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                      inner_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
@printf("Binary SKS (SpEC, M=%.2f each) at (±%.2f, 0, 0), two-hole mortar, i⁰; width=%.1f, Ω₀=%.3f\n",
        M, d / 2, d, Ω₀)
@printf("isolated-horizon excision BCs (θ=0 Robin ψ + no-shear shift); matrix-free N–K; Ne=%d, p=%d\n", mesh.Ne, p)

t = @elapsed s = solve_xcts(m, mesh, p; mortar = true, horizon_bc = true, shift_bc = true,
                            orbital_omega = Ω₀, linear = :matrix_free, globalization = :dogleg, init = :seed)
h = s.result.history
@printf("coupled solve: converged=%s in %d Newton steps, ‖R‖ %.2e → %.2e   (%.0fs)\n",
        s.result.converged, s.result.iters, h[1], h[end], t)

# Independent ADM constraint violation (a code path separate from the XCTS operator).
c = constraint_norms(m, mesh, refel; source = :solved, U = s.U, dof = s.dof)
@printf("  independent ADM constraints: L²(H)=%.2e  L²(M)=%.2e  (i⁰ layer excluded)\n", c.L2_H, c.L2_M)

# ADM mass & spin by Richardson extrapolation to the i⁰ limit (auto-scaled large radius),
# and each hole's apparent-horizon mass/spin.
adm = adm_quantities(m, s.U, s.dof, mesh, refel)
@printf("  M_ADM=%.4f  J_ADM=(%.3f, %.3f, %.3f)\n", adm.M_ADM, adm.J_ADM[1], adm.J_ADM[2], adm.J_ADM[3])
for (lbl, x0) in (("hole +", SVector(d / 2, 0.0, 0.0)), ("hole −", SVector(-d / 2, 0.0, 0.0)))
    q = horizon_quantities(m, s.U, s.dof, mesh, refel; origin = x0, lmax = 10, r_guess = 1.2R1, maxiters = 400)
    q.success && @printf("  %s apparent horizon: M_irr=%.4f  spin J=%.3e\n", lbl, q.irreducible_mass, q.spin)
end
@printf("Note: M_ADM < M_AH1 + M_AH2 is physical (negative binding energy). Close common-horizon\n")
@printf("      binaries require the separation continuation (examples/continuation_separation.jl) on Symmetry.\n")
