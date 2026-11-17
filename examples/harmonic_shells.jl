# The independent ADM constraints of a saved harmonic-holes solution (harmonic_holes.jl
# `save=`) in shells about each hole, solved against the free data on the same mesh: where
# in the region that holds the holes the remaining violation sits — the core inside r_0,
# which TreeGeneralizedHarmonic's evolution never reads, the layer, or outside it. Three
# columns: the solved data, the free data differentiated on the same mesh (its violation
# plus the mesh's error), and the free data's exact violation (`constraint_norms_exact`,
# no differentiation on the mesh) — what the solve has to beat.
#
#     julia -t 32 --project=. examples/harmonic_shells.jl /path/sol.jls
#
# Shell edges in units of the hole's mass M_A: R1 (the sphere), r_0 = 2/5, r_1 = 3/4, the
# horizon 1, then 2, 4, and 7 (short of the other hole at d = 8 with M_A = 1/2).

using XCTS
using HexCGSEM: ReferenceElement
using StaticArrays: SVector
using Printf, Serialization

sol = deserialize(ARGS[1])
refel = ReferenceElement(Float64, sol.p)
MA = sol.Mass
edges = [sol.R1; MA .* [2 // 5, 3 // 4, 1, 2, 4, 7]]
names = ["core", "layer", "inside horizon", "horizon–2M", "2M–4M", "4M–7M"]
@printf("%s: p=%d d=%g R1=%g M_A=%g lapse=%s\n", ARGS[1], sol.p, sol.d, sol.R1, MA,
        get(sol, :lapse, get(sol.opts, "lapse", "solved")))
for (k, c) in enumerate(sol.centers)
    @printf("hole %d at x=%+.2f\n", k, c[1])
    for i in 1:(length(edges) - 1)
        lo, hi = edges[i], edges[i + 1]
        t = @elapsed begin
            s = constraint_norms(sol.m, sol.mesh, refel; source = :solved, U = sol.U, dof = sol.dof,
                                 rmin = lo, rmax = hi, center = c)
            a = constraint_norms(sol.m, sol.mesh, refel; source = :analytic, dof = sol.dof,
                                 rmin = lo, rmax = hi, center = c)
            x = constraint_norms_exact(sol.m, sol.mesh, refel; rmin = lo, rmax = hi, center = c)
        end
        @printf("  %-15s [%6.4f, %6.4f)  H %.3e  M %.3e | free H %.3e  M %.3e | free exact H %.3e  M %.3e  %.0fs\n",
                names[i], lo, hi, s.L2_H, s.L2_M, a.L2_H, a.L2_M, x.L2_H, x.L2_M, t)
        flush(stdout)
    end
end
