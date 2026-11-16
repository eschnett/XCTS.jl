# Solved data for one harmonic Kerr hole or a head-on pair (step S1 of
# TreeGeneralizedHarmonic): superposed `SpacetimeMetrics.Harmonic(mass, 0)` free data,
# attenuated with width `ℓ` (default `d`), and Dirichlet to the free data on a sphere of
# radius `R1` inside each hole's core (`horizon_bc = false`), i⁰ outside. Prints the
# Newton history, the independent constraints (the solved data and the free data on the
# same mesh), the ADM mass and each hole's horizon, and with `save=<file>` writes the
# solution (`m`, `mesh`, `p`, `U`, `dof`, the options) by `Serialization` for the host
# tool that puts it onto a TreeAMR forest.
#
#     julia -t 32 --project=. examples/harmonic_holes.jl d=8 p=8 M_h=32 save=out.jls
#
# Keys (defaults): d=8 (0: one hole at the origin, on harmonic_single.jl's mesh) mass=0.5
#   R1=0.125 ell=d p=6 M=2 M_h=16 M_f=4 M_i=2 M_s=4 (pair) / L=0.25 A=0.5 (one hole)
#   tol=1e-10 gmres_rtol=1e-12 maxit=30 horizon=1 save= sizeonly=0 verbose=0
#   lapse=solved (extended XCTS, ∂_t K = 0) | fixed (standard XCTS: the densitized lapse
#   αψ⁻⁶ of the free data, only the Hamiltonian and momentum constraints solved)

using XCTS, SpacetimeMetrics
using HexMeshes: make_one_hole_ball_mortar_mesh, make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement
using StaticArrays: SVector
using Printf, Serialization

const OPT = Dict(split(a, "="; limit = 2) |> (kv -> kv[1] => kv[2]) for a in ARGS)
opt(k, d) = get(OPT, k, d)
d    = parse(Float64, opt("d", "8"));     Mass = parse(Float64, opt("mass", "0.5"))
R1   = parse(Float64, opt("R1", "0.125")); ell = parse(Float64, opt("ell", string(d == 0 ? Inf : d)))
p    = parse(Int, opt("p", "6"));         Mt  = parse(Int, opt("M", "2"))
M_h  = parse(Int, opt("M_h", d == 0 ? "2" : "16")); M_f = parse(Int, opt("M_f", d == 0 ? "2" : "4"))
M_i  = parse(Int, opt("M_i", "2"));       M_s = parse(Int, opt("M_s", "4"))
L    = parse(Float64, opt("L", "0.25"));  A = parse(Float64, opt("A", "0.5"))
tol  = parse(Float64, opt("tol", "1e-10")); grtol = parse(Float64, opt("gmres_rtol", "1e-12"))
maxit = parse(Int, opt("maxit", "30"));  dohor = opt("horizon", "1") == "1"
save = opt("save", "");                  sizeonly = opt("sizeonly", "0") == "1"
verbose = opt("verbose", "0") == "1"
lapsemode = Symbol(opt("lapse", "solved"))

centers = d == 0 ? [SVector(0.0, 0, 0)] : [SVector(d / 2, 0, 0), SVector(-d / 2, 0, 0)]
# The low-level constructor takes each component already in place: `centers` are the
# attenuations' centres only.
place(c) = iszero(c) ? Harmonic(Mass, 0.0) : translate(Harmonic(Mass, 0.0), SVector(0.0, c[1], c[2], c[3]))
m = SuperposedKerrSchildSpEC(SuperposedKerrSchild([place(c) for c in centers],
                                                  centers, [ell for _ in centers]))
mesh = d == 0 ?
    make_one_hole_ball_mortar_mesh(Float64, R1, Inf, Mt; L, A, M_f, M_h, M_i, M_s,
                                   inner_bc = :dirichlet, outer_bc = :dirichlet) :
    make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mt; M_f, M_h, M_i, M_s,
                                   inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
@printf("harmonic holes: %d at d=%g, mass %.3f each, ℓ=%g, R1=%.4f, lapse %s | p=%d M=%d M_h=%d M_f=%d M_i=%d M_s=%d | Ne=%d (≈%d DOFs/field) threads=%d\n",
        length(centers), d, Mass, ell, R1, lapsemode, p, Mt, M_h, M_f, M_i, M_s, mesh.Ne, mesh.Ne * p^3,
        Threads.nthreads())
flush(stdout)
sizeonly && exit(0)

t = @elapsed s = solve_xcts(m, mesh, p; mortar = true, horizon_bc = false, shift_bc = false,
                            init = :seed, linear = :matrix_free, globalization = :dogleg,
                            tol, maxit, gmres_rtol = grtol, verbose, lapse = lapsemode)
h = s.result.history
@printf("solve: converged=%s iters=%d ‖R‖ %.2e → %.2e (%s) ndofs/field=%d %.0fs maxrss=%.1fGB\n",
        s.result.converged, s.result.iters, h[1], h[end], join((@sprintf("%.1e", x) for x in h), " "),
        s.dof.ndofs, t, Sys.maxrss() / 2^30)
@printf("  rel L² change from the free data: ψ %.3e  β %.3e  Q %.3e\n", s.relψ, s.relβ, s.relQ)
flush(stdout)

if !isempty(save)
    t = @elapsed serialize(save, (; m, mesh, p, U = s.U, dof = s.dof, opts = copy(OPT),
                                  centers, Mass, R1, ell, d))
    @printf("  saved %s (%.1f GB, %.0fs)\n", save, filesize(save) / 2^30, t)
    flush(stdout)
end

# The constraints about the origin; for a pair the shells hold both holes' far fields.
println("  constraints (L²; solved | free data on the same mesh):")
for (lo, hi) in (d == 0 ? ((R1, 0.5), (0.5, 2.0), (2.0, Inf)) : ((0.0, d / 2 - 1), (d / 2 - 1, d / 2 + 1), (d / 2 + 1, 2d), (2d, Inf)))
    cs = constraint_norms(m, mesh, refel; source = :solved, U = s.U, dof = s.dof, rmin = lo, rmax = hi)
    ca = constraint_norms(m, mesh, refel; source = :analytic, rmin = lo, rmax = hi)
    @printf("    r ∈ [%5.2f, %5.1f)  H %.3e  M %.3e | H %.3e  M %.3e\n", lo, hi, cs.L2_H, cs.L2_M, ca.L2_H, ca.L2_M)
end
flush(stdout)
t = @elapsed adm = adm_quantities(m, s.U, s.dof, mesh, refel)
@printf("  M_ADM = %.12f  (bare masses: %.3f; %.0fs)\n", adm.M_ADM, length(centers) * Mass, t)
if dohor
    for (k, c) in enumerate(centers)
        t = @elapsed q = horizon_quantities(m, s.U, s.dof, mesh, refel; origin = c, lmax = 12,
                                            r_guess = 1.1Mass, maxiters = 400)
        @printf("  hole %d at x=%+.2f: success=%s  M_irr = %.12f  (bare %.3f; %.0fs)\n",
                k, c[1], q.success, q.irreducible_mass, Mass, t)
    end
end
@printf("done: maxrss=%.1fGB\n", Sys.maxrss() / 2^30)
