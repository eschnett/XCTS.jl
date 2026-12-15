# Solved data for one harmonic Kerr hole or a head-on pair (step S1 of
# TreeGeneralizedHarmonic): superposed `SpacetimeMetrics.Harmonic(mass, 0)` free data,
# attenuated with width `ℓ` (default `d`), and Dirichlet to the free data on a sphere of
# radius `R1` inside each hole's core (`horizon_bc = false`), i⁰ outside. Prints the
# Newton history, the independent constraints (the solved data and the free data on the
# same mesh), the ADM mass and each hole's horizon, and with `save=<file>` writes the
# solution for the host tool that puts it onto a TreeAMR forest: as HDF5 when the name
# ends in `.h5` (`save_solution`; the mesh, the numbering and the fields as arrays, read
# by `load_solution` on any later Julia and XCTS: `CODE.md`, "Solution files"), otherwise
# by `Serialization` (`m`, `mesh`, `p`, `U`, `dof`, the options), which only the same
# Julia and the same XCTS read back.
#
#     julia -t 32 --project=. examples/harmonic_holes.jl d=8 p=8 M_h=32 save=out.h5
#
# Keys (defaults): d=8 (0: one hole at the origin, on harmonic_single.jl's mesh) mass=0.5
#   R1=0.125 ell=d p=6 M=2 M_h=16 M_f=4 M_i=2 M_s=4 (pair) / L=0.25 A=0.5 (one hole)
#   tol=1e-10 gmres_rtol=1e-12 maxit=30 horizon=1 save= sizeonly=0 verbose=0
#   lapse=solved (extended XCTS, ∂_t K = 0) | fixed (standard XCTS: the densitized lapse
#   αψ⁻⁶ of the free data, only the Hamiltonian and momentum constraints solved)
#   ilu_scale=1 ilu_tau=0.01 precond_every=1 (the matrix-free preconditioner: scaled to unit
#   diagonal before the ILU; rebuilt every that many Newton solves, or when GMRES fails)
#   lor_full=0 (1: the preconditioner keeps the reaction terms and the field couplings)
#   gmres_eta=0 (>0: inexact Newton, GMRES to the relative tolerance min(gmres_eta, ‖r‖))
#   precond=ilu | amg (algebraic multigrid on the same LOR operator, memory of order the
#   operator's rather than the ILU's fill; ilu_tau and ilu_scale then do not apply)
#   amg_theta=0 (its strength threshold) amg_cycles=3 (V-cycles per application)
#   pseq= (e.g. 2,4,6: solve at each degree in turn, each from the last one's solution;
#   the last is the run's p)  u0file= (start the sequence from a saved solution; the
#   degrees of pseq up to the saved one's are skipped, see "Resuming" below)
#   stall=4 (stop Newton once that many steps in a row each reduced ‖R‖ by less than 10 %:
#   the residual floor, about 1.5e-8 for the fixed-lapse pair, which tol=1e-10 cannot reach;
#   0: run to tol or maxit)
#   v=0 (each hole's physical speed along the orbit: the hole at +x moves along +y, the one
#   at −x along −y, so P_ADM ≈ 0 and J_ADM is along +z; one hole at the origin moves along
#   +y) vr=0 (the pair only: each hole's speed toward the other, along ∓x)
#
# Momenta: each hole is boosted before it is placed (`boost(Harmonic(mass, 0), −velocity)`,
# the same as `SuperposedKerrSchild`'s `velocity`), so the free data carry P_A ≈ γ·mass·v_A.
# The frame is inertial (β → 0 at i⁰): an orbit is carried by these velocities, and which
# speed is quasi-circular (Newtonian: v = ½√(2·mass/d)) is the caller's choice.
#
# Resuming: with `save=<file>`, each degree of `pseq` but the last is saved as it finishes,
# to `<file>.p<p>`, or `<stem>.p<p>.h5` for `save=<stem>.h5` (the same contents as
# `<file>`, written through a `.tmp` file, so a job killed while writing leaves the
# previous file whole); the last degree is `<file>`. A run killed inside a degree resumes
# from the last finished one, with the same arguments and `u0file=` that file (either
# format): the degrees up to `p` are skipped and the sequence goes on from the next. With
# nothing left after the saved degree, the last one is solved again from it.
#
#     … pseq=2,4,6,8,10 save=out.h5                       # killed inside p = 10
#     … pseq=2,4,6,8,10 save=out.h5 u0file=out.p8.h5      # solves p = 10 only

using XCTS, SpacetimeMetrics
using HexMeshes: make_one_hole_ball_mortar_mesh, make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement, DofHandler
using StaticArrays: SVector
using LinearAlgebra: cross
using Printf, Serialization

const OPT = Dict(split(a, "="; limit = 2) |> (kv -> kv[1] => kv[2]) for a in ARGS)
opt(k, d) = get(OPT, k, d)
d    = parse(Float64, opt("d", "8"));     Mass = parse(Float64, opt("mass", "0.5"))
R1   = parse(Float64, opt("R1", "0.125")); ell = parse(Float64, opt("ell", string(d == 0 ? Inf : d)))
p    = parse(Int, opt("p", "6"));         Mt  = parse(Int, opt("M", "2"))
pseq = parse.(Int, split(opt("pseq", string(p)), ","));  p = last(pseq)
M_h  = parse(Int, opt("M_h", d == 0 ? "2" : "16")); M_f = parse(Int, opt("M_f", d == 0 ? "2" : "4"))
M_i  = parse(Int, opt("M_i", "2"));       M_s = parse(Int, opt("M_s", "4"))
L    = parse(Float64, opt("L", "0.25"));  A = parse(Float64, opt("A", "0.5"))
tol  = parse(Float64, opt("tol", "1e-10")); grtol = parse(Float64, opt("gmres_rtol", "1e-12"))
maxit = parse(Int, opt("maxit", "30"));  dohor = opt("horizon", "1") == "1"
vt   = parse(Float64, opt("v", "0"));      vr  = parse(Float64, opt("vr", "0"))
save = opt("save", "");                  sizeonly = opt("sizeonly", "0") == "1"
verbose = opt("verbose", "0") == "1"
lapsemode = Symbol(opt("lapse", "solved"))
ilu_scale = opt("ilu_scale", "1") == "1"; precond_every = parse(Int, opt("precond_every", "1"))
ilu_tau = parse(Float64, opt("ilu_tau", "0.01")); lor_full = opt("lor_full", "0") == "1"
gmres_eta = parse(Float64, opt("gmres_eta", "0"))
precond = Symbol(opt("precond", "ilu")); amg_theta = parse(Float64, opt("amg_theta", "0"))
amg_cycles = parse(Int, opt("amg_cycles", "3"))
stall = parse(Int, opt("stall", "4"))

centers = d == 0 ? [SVector(0.0, 0, 0)] : [SVector(d / 2, 0, 0), SVector(-d / 2, 0, 0)]
d == 0 && vr != 0 && error("vr: a radial velocity needs a pair (d > 0)")
velocities = d == 0 ? [SVector(0.0, vt, 0)] : [SVector(-vr, vt, 0), SVector(vr, -vt, 0)]
# The low-level constructor takes each component already in place, and moving: `centers` are
# the attenuations' centres, and `velocities` only tell the excision BCs how the holes move. `boost` boosts the frame, so a hole moving at `vel` is
# boosted by `−vel`.
# `harmonic_holes_free_data` is the recipe a solution file's reader rebuilds them by.
nh = length(centers)
m = harmonic_holes_free_data(fill(Mass, nh), zeros(nh), centers, velocities, fill(ell, nh))
mesh = d == 0 ?
    make_one_hole_ball_mortar_mesh(Float64, R1, Inf, Mt; L, A, M_f, M_h, M_i, M_s,
                                   inner_bc = :dirichlet, outer_bc = :dirichlet) :
    make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mt; M_f, M_h, M_i, M_s,
                                   inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
@printf("harmonic holes: %d at d=%g, mass %.3f each, v=%g vr=%g, ℓ=%g, R1=%.4f, lapse %s, precond %s | p=%d M=%d M_h=%d M_f=%d M_i=%d M_s=%d | Ne=%d (≈%d DOFs/field) threads=%d\n",
        length(centers), d, Mass, vt, vr, ell, R1, lapsemode, precond, p, Mt, M_h, M_f, M_i, M_s, mesh.Ne, mesh.Ne * p^3,
        Threads.nthreads())
flush(stdout)
sizeonly && exit(0)

# A continuation in the degree (`pseq=2,4,6`): each stage starts from the last stage's
# solution, interpolated onto the new degree (`transfer_solution`), so the expensive degrees
# start near the root, where Newton is quadratic, instead of crawling from the free data.
prev = nothing
# `u0file=<file>`: the continuation starts from a saved solution (`save=`) on the same
# mesh, at its own degree, instead of from the free data — `pseq=10` after a `p = 8` run.
if haskey(OPT, "u0file")
    sv = endswith(OPT["u0file"], ".h5") ? load_solution(OPT["u0file"]) : deserialize(OPT["u0file"])
    sv.mesh.Ne == mesh.Ne && sv.R1 == R1 && sv.d == d ||
        error("u0file: the saved solution is on another mesh (Ne $(sv.mesh.Ne), R1 $(sv.R1), d $(sv.d)) " *
              "than this run's (Ne $(mesh.Ne), R1 $R1, d $d)")
    prev = (; U = sv.U, dof = sv.dof, p = sv.p)
    # Resuming: the degrees up to the saved one's are done. With none after it, the last
    # degree is solved again from the saved solution (`pseq=6` from a `p = 6` file).
    todo = filter(>(sv.p), pseq)
    if isempty(todo)
        last(pseq) == sv.p ||
            error("u0file: the saved solution is at p = $(sv.p), past this run's last degree $(last(pseq))")
        todo = [sv.p]
    end
    @printf("starting from %s (p = %d); solving p = %s\n", OPT["u0file"], sv.p, join(todo, ", "))
    hasproperty(sv, :velocities) && sv.velocities != velocities &&
        @printf("  (its velocities %s differ from this run's %s: a warm start)\n", sv.velocities, velocities)
    flush(stdout)
    global pseq = todo
end
# The solution of one degree, as `save=` writes it, through a temporary file.
const SAVE_H5 = endswith(save, ".h5")
degreefile(pk) = SAVE_H5 ? "$(chop(save; tail = 3)).p$pk.h5" : "$save.p$pk"
function savesol(path, pk, s)
    t = @elapsed if SAVE_H5
        save_solution(path; mesh, p = pk, U = s.U, dof = s.dof, masses = fill(Mass, nh),
                      spins = zeros(nh), centers, velocities, widths = fill(ell, nh), R1, d,
                      options = OPT)
    else
        tmp = path * ".tmp"
        serialize(tmp, (; m, mesh, p = pk, U = s.U, dof = s.dof, opts = copy(OPT),
                        centers, velocities, Mass, R1, ell, d))
        mv(tmp, path; force = true)
    end
    @printf("  saved %s (%.1f GB, %.0fs)\n", path, filesize(path) / 2^30, t)
    flush(stdout)
    return nothing
end
for pk in pseq
    u0 = prev === nothing ? nothing :
        transfer_solution(prev.U, prev.dof, mesh, DofHandler(mesh, pk), mesh, ReferenceElement(Float64, pk), m;
                          refel_old = ReferenceElement(Float64, prev.p))
    global t = @elapsed global s = solve_xcts(m, mesh, pk; mortar = true, horizon_bc = false, shift_bc = false,
                                init = :seed, u0, linear = :matrix_free, globalization = :dogleg,
                                tol, maxit, gmres_rtol = grtol, verbose, lapse = lapsemode,
                                ilu_scale, precond_every, ilu_tau, lor_full, gmres_eta,
                                precond, amg_theta, amg_cycles, stall_steps = stall)
    h = s.result.history
    @printf("solve: p=%d converged=%s iters=%d ‖R‖ %.2e → %.2e (%s) ndofs/field=%d %.0fs maxrss=%.1fGB\n",
            pk, s.result.converged, s.result.iters, h[1], h[end], join((@sprintf("%.1e", x) for x in h), " "),
            s.dof.ndofs, t, Sys.maxrss() / 2^30)
    flush(stdout)
    global prev = (; U = s.U, dof = s.dof, p = pk)
    (!isempty(save) && pk != last(pseq)) && savesol(degreefile(pk), pk, s)
end
@printf("  rel L² change from the free data: ψ %.3e  β %.3e  Q %.3e\n", s.relψ, s.relβ, s.relQ)
flush(stdout)

isempty(save) || savesol(save, p, s)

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
# The free data's momenta, for comparison: P_A = γ_A·mass·v_A, J = Σ_A c_A × P_A.
Pfree = [Mass * v / sqrt(1 - sum(abs2, v)) for v in velocities]
Jfree = sum(cross(c, P) for (c, P) in zip(centers, Pfree))
@printf("  P_ADM = (%+.6e, %+.6e, %+.6e)  (free data Σ P_A: %+.3e, %+.3e, %+.3e)\n",
        adm.P_ADM..., sum(Pfree)...)
@printf("  J_ADM = (%+.6e, %+.6e, %+.6e)  (free data Σ c_A × P_A: %+.3e, %+.3e, %+.3e)\n",
        adm.J_ADM..., Jfree...)
if dohor
    for (k, c) in enumerate(centers)
        t = @elapsed q = horizon_quantities(m, s.U, s.dof, mesh, refel; origin = c, lmax = 12,
                                            r_guess = 1.1Mass, maxiters = 400)
        @printf("  hole %d at x=%+.2f: success=%s  M_irr = %.12f  (bare %.3f)  J = %.3e  (%.0fs)\n",
                k, c[1], q.success, q.irreducible_mass, Mass, q.spin, t)
    end
end
@printf("done: maxrss=%.1fGB\n", Sys.maxrss() / 2^30)
