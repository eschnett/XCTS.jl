# Physical diagnostics for the constructed initial data: apparent-horizon location,
# horizon area, irreducible / Christodoulou mass, and the quasi-local (Korzyński)
# spin — computed through the `ApparentHorizonFinder` and `KorzynskiSpin` adapters
# off the same 3+1 fields (`adm_fields`, `spatial_metric`, `extrinsic_curvature`)
# the solver uses.
#
# These operate on a `SpacetimeMetrics.AbstractMetric` (the analytic background /
# free data). For a single VACUUM hole the solved conformal factor reproduces
# ψ_exact (validated to ~1e-11 in the M1 Hamiltonian solve), so the physical
# solution's horizon mass and spin equal these analytic values to that accuracy.
# (The total ADM mass at i⁰ — the interesting binding-energy observable — is a
# binary-system quantity and is added with the two-hole milestone.)

using SpacetimeMetrics
using ApparentHorizonFinder: ADMVars, find_horizon
using KorzynskiSpin: horizon_spin
using StaticArrays: SVector

"""
    apparent_horizon(m; origin = SVector(0.05, 0.0, 0.0), lmax = 16, r_guess = 2.0,
                     maxiters = 300, verbosity = 0) → horizon

Locate the apparent horizon of the metric `m` with Gundlach's fast-flow finder
(through the `adm_fields` adapter), starting from a sphere of radius `r_guess`
about `origin` with angular resolution `lmax`. Returns the `find_horizon` result
`(; success, iters, origin, hlm, area, H_norm, grid)`.
"""
function apparent_horizon(m::SpacetimeMetrics.AbstractMetric; origin = SVector(0.05, 0.0, 0.0),
                          lmax::Integer = 16, r_guess::Real = 2.0, maxiters::Integer = 300,
                          verbosity::Integer = 0)
    admvars(x) = (f = adm_fields(m, x); ADMVars(f.γ, f.∂γ, f.K))
    return find_horizon(admvars, SVector{3, Float64}(origin), lmax, Float64(r_guess), 0.0, maxiters; verbosity)
end

"""
    horizon_quantities(m; kwargs...) → NamedTuple
    horizon_quantities(m, hor) → NamedTuple

Find the apparent horizon of `m` (or use a precomputed `hor`) and report its
physical quantities: convergence `success`, proper `area`, `irreducible_mass =
√(area/16π)`, quasi-local `spin` `J` (Korzyński), `christodoulou_mass =
√(M_irr² + J²/4M_irr²)`, and the `spin_axis`. For a single Kerr hole of mass `M`
and spin parameter `a`: `area = 8π M r₊` (`r₊ = M + √(M²−a²)`),
`christodoulou_mass = M`, `spin = M a`, `spin_axis = ẑ`.
"""
horizon_quantities(m::SpacetimeMetrics.AbstractMetric; kwargs...) = horizon_quantities(m, apparent_horizon(m; kwargs...))

function horizon_quantities(m::SpacetimeMetrics.AbstractMetric, hor)
    res = horizon_spin(hor, x -> spatial_metric(m, x), x -> extrinsic_curvature(m, x))
    Mirr = sqrt(res.area / (16π))
    J = res.J
    Mch = sqrt(Mirr^2 + J^2 / (4 * Mirr^2))
    return (; success = hor.success, area = res.area, irreducible_mass = Mirr, spin = J,
            christodoulou_mass = Mch, spin_axis = res.axis_embedding)
end
