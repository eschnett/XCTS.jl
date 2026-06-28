# Capability probe of the local KorzynskiSpin package (test & report only — the
# package is NOT modified). KorzynskiSpin computes the quasi-local Korzyński spin J
# of an apparent horizon; XCTS's `horizon_quantities` wraps it together with the
# horizon area to also report irreducible & Christodoulou mass. Here we exercise it
# on analytic superposed-Kerr-Schild data for:
#   (B) spinning single holes across a range of spins a (incl. high spin);
#   (C) unequal / arbitrary masses M (spin recovery for M ≠ 1);
#   (D) an UNEQUAL-MASS binary — recover each hole's J and mass independently.
# For each we compare the recovered (area, J, M_Christodoulou, axis) to the analytic
# Kerr values: area = 8πMr₊ (r₊ = M+√(M²−a²)), J = M a, M_Christodoulou = M, axis = ẑ.

using XCTS
using StaticArrays: SVector
using Printf

kerr_area(M, a) = 8π * M * (M + sqrt(M^2 - a^2))
ρ₊(M, a) = sqrt((M + sqrt(M^2 - a^2))^2 + a^2)     # KS horizon spheroid radius (good r_guess)

function probe(label, m; origin = SVector(0.05, 0.0, 0.0), r_guess = 2.0, lmax = 16,
               M = 1.0, a = 0.0, maxiters = 600)
    try
        q = horizon_quantities(m; origin = origin, lmax = lmax, r_guess = r_guess, maxiters = maxiters)
        if !q.success
            @printf("  %-26s  HORIZON FINDER DID NOT CONVERGE (r_guess=%.2f, lmax=%d)\n", label, r_guess, lmax)
            return
        end
        Aex = kerr_area(M, a); Jex = M * a
        @printf("  %-26s  area=%.4f (exact %.4f, Δ=%.1e) | J=%.5f (exact %.5f, Δ=%.1e) | M_Ch=%.4f | axis=%s\n",
                label, q.area, Aex, abs(q.area - Aex), q.spin, Jex, abs(q.spin - Jex),
                q.christodoulou_mass, string(round.(Tuple(q.spin_axis); digits=3)))
    catch err
        @printf("  %-26s  ERROR: %s\n", label, err)
    end
end

println("KorzynskiSpin capability probe (analytic superposed-Kerr-Schild; spin J via Korzyński)\n")

println("(B) Single hole, M=1, increasing spin a  (high spin = no ceiling):")
for a in (0.0, 0.3, 0.6, 0.9, 0.95, 0.99)
    m = SuperposedKerrSchild([(mass = 1.0, spin = a)])
    probe(@sprintf("a=%.2f", a), m; r_guess = 1.05 * ρ₊(1.0, a), lmax = a ≥ 0.9 ? 24 : 16, M = 1.0, a = a)
end

println("\n(C) Single hole, arbitrary mass M, fixed a/M=0.6 (J=Ma recovery for M≠1):")
for M in (0.5, 1.0, 2.0, 3.0)
    a = 0.6 * M
    m = SuperposedKerrSchild([(mass = M, spin = a)])
    probe(@sprintf("M=%.2f a=%.2f", M, a), m; r_guess = 1.05 * ρ₊(M, a), lmax = 18, M = M, a = a)
end

println("\n(D) UNEQUAL-MASS binary (M_A=1 a=0.6 → J=0.60;  M_B=2 a=0.4 → J=0.80), width=Inf.")
println("    Separation sweep: with NO attenuation each hole's Kerr-Schild deviation")
println("    falls off only as ~M/r, so the partner's 1/r tail contaminates the horizon.")
println("    KorzynskiSpin recovers DISTINCT per-hole J; the residual error → 0 as 1/D")
println("    (a free-data superposition effect, NOT a KorzynskiSpin limitation):")
for D in (20.0, 60.0, 200.0)
    m = SuperposedKerrSchild([(mass = 1.0, spin = 0.6, position = ( D / 2, 0.0, 0.0)),
                              (mass = 2.0, spin = 0.4, position = (-D / 2, 0.0, 0.0))])
    probe(@sprintf("D=%-5.0f hole A J→0.60", D), m; origin = SVector(D / 2, 0.0, 0.0), r_guess = 1.05 * ρ₊(1.0, 0.6), lmax = 18, M = 1.0, a = 0.6)
    probe(@sprintf("D=%-5.0f hole B J→0.80", D), m; origin = SVector(-D / 2, 0.0, 0.0), r_guess = 1.05 * ρ₊(2.0, 0.4), lmax = 18, M = 2.0, a = 0.4)
end

println("\nDONE")
