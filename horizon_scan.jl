# Characterize the apparent-horizon structure of the superposed-KS SEED (analytic
# background) for the mass-continuation binary: at each per-hole mass M (fixed d), find
# (a) the INDIVIDUAL horizon about a hole centre and (b) any COMMON horizon about the
# origin, and report area / areal radius √(area/4π) / irreducible mass √(area/16π).
#
# Discriminator: a COMMON horizon encloses both centres, so its areal radius is several
# × the individual r₊=2M and its M_irr ≈ the total (≳ 2M). Robust to r_guess by sweeping.
#
# Run: julia -t 4 --project=. horizon_scan.jl [d]

using XCTS
using StaticArrays: SVector
using Printf

d = length(ARGS) ≥ 1 ? parse(Float64, ARGS[1]) : 1.5
mk(M) = SuperposedKerrSchild([(mass = M, position = ( d/2, 0.0, 0.0), width = Inf),
                              (mass = M, position = (-d/2, 0.0, 0.0), width = Inf)])

@printf("Seed apparent-horizon scan: superposed KS, a=0, width=Inf, d=%.3f (centres ±%.3f)\n", d, d/2)
@printf("%-6s | %-34s | %-40s\n", "M", "individual (origin=hole centre)", "common (origin=0)")
@printf("%-6s | %-34s | %-40s\n", "", "areal_r  M_irr  (r_guess)", "areal_r  M_irr  enclose?  (r_guess)")
println("-"^90)

function best_horizon(m, origin, guesses)
    best = nothing
    for rg in guesses
        h = apparent_horizon(m; origin = SVector(origin...), lmax = 16, r_guess = rg, maxiters = 800)
        if h.success
            ar = sqrt(h.area / (4π))
            if best === nothing || ar > best.ar       # keep the largest converged surface
                best = (; ar, mirr = sqrt(h.area / (16π)), rg, area = h.area)
            end
        end
    end
    return best
end

for M in 0.10:0.05:0.50
    M = round(M; digits = 3)
    m = mk(M)
    r₊ = 2M
    # Individual: seed near a hole centre at its coordinate horizon scale.
    ind = best_horizon(m, (d/2, 0.0, 0.0), (0.7r₊, r₊, 1.3r₊))
    # Common: seed about the origin over a range that can enclose both centres (≳ d/2).
    com = best_horizon(m, (0.0, 0.0, 0.0), (0.6d, 0.9d, 1.3d, 1.8d, 2.6d))
    indstr = ind === nothing ? "—" : @sprintf("%.3f   %.3f   (%.2f)", ind.ar, ind.mirr, ind.rg)
    if com === nothing
        comstr = "none found"
    else
        enclose = com.ar > 0.5d ? "yes" : "no?"   # areal r past the hole half-separation
        comstr = @sprintf("%.3f   %.3f   %-4s   (%.2f)", com.ar, com.mirr, enclose, com.rg)
    end
    @printf("%-6.3f | %-34s | %-40s\n", M, indstr, comstr)
    flush(stdout)
end
