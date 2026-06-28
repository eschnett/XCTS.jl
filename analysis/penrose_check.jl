# Physical-validity check on a saved checkpoint: the ADM mass at i⁰ (validated clean
# surface integral) vs the apparent horizons. For VALID vacuum initial data the Penrose
# inequality requires M_ADM ≥ √(A_outermost/16π). A clear violation means the converged
# XCTS data is not physically valid (the residual converged to bad data).
#
# Usage:  julia --project=. analysis/penrose_check.jl <checkpoint.jls> [adm_R]
using XCTS, Serialization, StaticArrays, Printf
using HexMeshes: make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement, DofHandler

f = ARGS[1]
admR = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 20.0
ck = deserialize(f); c = ck.config; U = ck.U
w = get(c, :width, Inf); sp = get(c, :spec, false); aspin = get(c, :aspin, 0.0)
mesh = make_two_hole_ball_mortar_mesh(Float64, c.R1, Inf, c.d, c.Mnear; A = c.A, M_f = c.Mfar,
                                      M_h = c.Mh, M_i = c.Mi, M_s = c.Ms, inner_bc = :dirichlet, outer_bc = :dirichlet)
dof = DofHandler(mesh, c.p); refel = ReferenceElement(Float64, c.p)
holes = [(mass = c.M, spin = aspin, position = ( c.d/2, 0.0, 0.0), width = w),
         (mass = c.M, spin = aspin, position = (-c.d/2, 0.0, 0.0), width = w)]
m = sp ? SuperposedKerrSchildSpEC(holes) : SuperposedKerrSchild(holes)
adm = adm_quantities(m, U, dof, mesh, refel; R = admR)
@printf("%s\n  M=%.4f width=%s free-data=%s p=%d  ‖R‖=%.1e  M_ADM=%.4f  J_ADM=%s\n",
        basename(f), c.M, string(w), sp ? "SpEC" : "3+1", c.p, get(c, :rnorm, NaN),
        adm.M_ADM, string(round.(Tuple(adm.J_ADM); digits = 4)))

ah(o, rg) = try
    XCTS.apparent_horizon(m, U, dof, mesh, refel; origin = o, lmax = 12, r_guess = rg, maxiters = 800)
catch
    nothing
end
Asum = 0.0
for (lbl, o) in (("hole+", SVector(c.d/2, 0.0, 0.0)), ("hole-", SVector(-c.d/2, 0.0, 0.0)))
    h = ah(o, max(2c.M, 0.6))
    if h !== nothing && h.success
        @printf("  %-6s area=%.4f  M_irr=%.4f\n", lbl, h.area, sqrt(h.area/16π)); global Asum += h.area
    else
        @printf("  %-6s (no individual horizon found)\n", lbl)
    end
end
hc = ah(SVector(0.0, 0.0, 0.0), max(5.3c.M, 1.0))
A_outer = Asum
if hc !== nothing && hc.success && sqrt(hc.area/(4π)) > 1.2 * c.d/2     # genuine common (encloses both)
    @printf("  common area=%.4f  M_irr=%.4f  (areal r=%.3f > d/2=%.3f)\n", hc.area, sqrt(hc.area/16π), sqrt(hc.area/(4π)), c.d/2)
    A_outer = hc.area
end
bound = sqrt(A_outer / 16π)
@printf("  PENROSE: M_ADM=%.4f  vs  √(A_outer/16π)=%.4f   ⇒  %s\n",
        adm.M_ADM, bound, adm.M_ADM ≥ bound ? "OK (valid)" : "VIOLATED (data not physical)")
