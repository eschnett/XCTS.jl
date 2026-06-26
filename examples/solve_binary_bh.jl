# M4 demonstration: binary superposed-Kerr-Schild initial data on the TOUCHING
# two-ball mesh (compactified to i⁰), holes close together at (±d/2, 0, 0).
#
# Run: JULIA_NUM_THREADS=8 julia --project=. examples/solve_binary_bh.jl
# Optional CLI args: d (separation, default 3.0)   width (attenuation, default 1.5)
#
# Free data uses the 3+1 superposition (α-1, βⁱ, γ_ij-δ_ij) — superposing the
# 4-metric breaks the lapse signature for close holes. With moderate attenuation
# the close binary converges; at full strength the configuration has a COMMON
# apparent horizon but the coupled solve does not converge in that strong regime.

using XCTS
using HexMeshes: make_two_ball_mesh
using StaticArrays: SVector
using Printf

d = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 3.0
width = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 1.5
M = 1.0

m = SuperposedKerrSchild([(mass = M, position = ( d / 2, 0.0, 0.0), width = width),
                          (mass = M, position = (-d / 2, 0.0, 0.0), width = width)])
mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1,
                          inner_bc = :dirichlet, mode = :touching)
@printf("Binary SKS (M=%.1f each) at (±%.2f, 0, 0), touching two-ball, i⁰; attenuation width=%.1f\n",
        M, d / 2, width)
@printf("mesh: Ne=%d elements\n", mesh.Ne)

t = @elapsed s = solve_xcts(m, mesh, 2; init = :seed)
h = s.result.history
@printf("coupled solve: converged=%s in %d Newton steps, residual %.2e → %.2e   (%.0fs)\n",
        s.result.converged, s.result.iters, h[1], h[end], t)
@printf("  deviation from superposed seed:  ψ=%.2e  β=%.2e  Q=%.2e\n", s.relψ, s.relβ, s.relQ)

# Individual apparent horizons (background geometry; the solved ψ moves only ~1e-3).
for (lbl, x0) in (("hole +", SVector(d / 2, 0.0, 0.0)), ("hole −", SVector(-d / 2, 0.0, 0.0)))
    a = apparent_horizon(m; origin = x0, lmax = 12, r_guess = 1.3, maxiters = 600)
    a.success && @printf("  %s apparent horizon: area=%.3f  M_irr=%.3f\n", lbl, a.area, sqrt(a.area / 16π))
end

# Whether a COMMON horizon exists depends on attenuation: full strength (width=Inf)
# has one (areal radius ≈ 5.3), but that regime does not converge.
ch = apparent_horizon(m; origin = SVector(0.0, 0.0, 0.0), lmax = 16, r_guess = 2.5, maxiters = 800)
if ch.success && sqrt(ch.area / (4π)) > 1.8
    @printf("  COMMON apparent horizon: areal radius=%.3f  M_irr=%.3f\n", sqrt(ch.area / 4π), sqrt(ch.area / 16π))
else
    @printf("  no common horizon at width=%.1f (full-strength width=Inf has one, but does not converge)\n", width)
end
