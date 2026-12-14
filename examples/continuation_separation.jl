# Separation continuation to a close binary black hole — the supported close-binary workflow,
# generalised to ARBITRARY per-hole configurations.
#
# Two SpEC superposed-Kerr-Schild holes (`SuperposedKerrSchildSpEC`: direct mean curvature
# K = Σₐ wₐ Kₐ, Gaussian attenuation width ≈ separation d) on an ASYMMETRIC two-hole MORTAR
# mesh compactified to i⁰, with the SpEC isolated-horizon excision BCs (Cook–Pfeiffer θ = 0
# Robin on ψ + no-shear shift), solved by matrix-free Newton–Krylov (GMRES with the
# low-order ILU preconditioner).
#
# Each hole carries its own mass, spin (a 3-vector — arbitrary magnitude AND direction), and
# physical velocity (a 3-vector — head-on / tangential / generic; P_ADM ≈ +γ·mass·velocity).
# With the apparent-horizon BC the per-hole mass is fixed by the excision radius
# R_h = r₊ = mass + √(mass² − |spin|²), so the common horizon is approached by bringing the
# excisions together — decreasing the separation d — not by raising the mass. We walk d from
# well-separated (≈ two isolated single-BH solves, easy) DOWN toward close, warm-starting each
# step.
#
# Holes are placed so the naive centre of mass is at the origin: M₁d₁ + M₂d₂ = 0 with
# d₂ − d₁ = d, i.e. d₁ = −d·M₂/Mtot, d₂ = +d·M₁/Mtot (heavier hole nearer the origin). The frame
# is asymptotically INERTIAL (β→0 at i⁰); orbital motion is supplied by per-hole velocities (the
# holes carry momentum), not a global corotation — the compactified i⁰ cannot represent β→Ω₀×r.
#
# KEY (warm start): with the cube half-side pinned to L = d/2 (touching regime) and the inner
# box to A_in = 2d the mesh TOPOLOGY is d-independent (identical element count and DofHandler
# numbering — only node coordinates move, the near-hole nodes co-moving with their hole), so
# the warm start is the previous solution verbatim, `u0 = U_prev`. If a step ever changes the
# topology (ndofs differs), the previous solution is transferred onto the new mesh by
# `transfer_solution` (a structural patch-fraction coordinate map that follows the holes — no
# cold start, which would not converge for a close binary).
#
# Mass convention: the bare masses sum to 1 by default (M₁ = M₂ = ½). The close binary sits
# near a compactness ceiling set by the superposed-seed quality, so the walk may stall before
# the holes merge into a common horizon.
#
# INTENDED FOR A SYMMETRY COMPUTE NODE — run it directly, multi-threaded (no SLURM here; wrap
# with the launcher for a batch job):
#     JULIA_NUM_THREADS=64 julia --project=. examples/continuation_separation.jl [p] [d0] [dtarget]
# Optional CLI args: p (degree, default 2), d0 (start separation), dtarget (final separation).

using XCTS
using HexMeshes: make_asymmetric_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: DofHandler, ReferenceElement
using StaticArrays: SVector
using LinearAlgebra: norm
using Printf

# ---- parameters (edit for your run) -------------------------------------------------------
p          = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2        # polynomial degree (p=4 for production)
d0         = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 8.0  # starting (well-separated) separation
dtarget    = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 2.2  # final (close) separation

# Per-hole configuration. `spin` and `velocity` are 3-vectors (arbitrary direction); `mass`
# is the bare mass. Defaults: equal-mass (sum to 1), non-spinning, at rest — the original run.
bh1        = (mass = 0.5, spin = (0.0, 0.0, 0.0), velocity = (0.0, 0.0, 0.0))   # at d₁ (−x side)
bh2        = (mass = 0.5, spin = (0.0, 0.0, 0.0), velocity = (0.0, 0.0, 0.0))   # at d₂ (+x side)

wfac       = 1.0           # attenuation width = wfac·d  (SpEC practice: M ≲ w ≲ d)
Mnear      = 4             # fine near-hole cells per hole-cube edge
Mfar       = 2             # coarse far-field cells (even; must divide Mnear)
Mh, Mi, Ms = 1, 1, 1       # radial cells: hole inflation / outer inflation / compactified shell
tol        = 1.0e-10       # Newton residual tolerance
accept     = 1.0e-4        # advance the continuation once ‖R‖ ≤ this
maxit      = 25            # max Newton iterations per separation
step0      = 1.0           # initial Δd (descending)
stepfloor  = 0.05          # give up once Δd has shrunk below this
verbose    = true          # per-Newton-iteration progress (useful for long compute-node runs)

# Derived per-hole quantities: excision = Kerr horizon radius r₊, and COM-centred positions.
Mtot       = bh1.mass + bh2.mass
rplus(h)   = float(h.mass) + sqrt(max(0.0, float(h.mass)^2 - sum(abs2, SVector{3,Float64}(h.spin))))
R1, R2     = rplus(bh1), rplus(bh2)                            # excision radius of the hole at d₁ / d₂
pos1(d)    = SVector(-d * bh2.mass / Mtot, 0.0, 0.0)           # M₁d₁ + M₂d₂ = 0, d₂ − d₁ = d
pos2(d)    = SVector( d * bh1.mass / Mtot, 0.0, 0.0)

@assert dtarget > 2 * max(R1, R2) "need d > 2·max(R1,R2) (each excision must fit its half-cube L=d/2): dtarget=$dtarget, 2max(R1,R2)=$(2*max(R1,R2))"
@assert d0 ≥ dtarget

refel = ReferenceElement(Float64, p)
# Asymmetric mortar mesh: per-hole radii (R1,R2) at exact positions (d₁,d₂), outer at i⁰.
# L=d/2 (touching) and A_in=2d ∝ d with fixed cell counts ⇒ topology is d-independent.
makemesh(d) = make_asymmetric_two_hole_ball_mortar_mesh(Float64, R1, R2, Inf,
                                             pos1(d)[1], pos2(d)[1], Mnear;
                                             L = d / 2, A_in = 2d, M_f = Mfar,
                                             M_h = Mh, M_i = Mi, M_s = Ms,
                                             inner_bc = :dirichlet, outer_bc = :dirichlet)
freedata(d) = SuperposedKerrSchildSpEC([(; bh1..., position = pos1(d), width = wfac * d),
                                        (; bh2..., position = pos2(d), width = wfac * d)])

let mesh0 = makemesh(d0), dof0 = DofHandler(mesh0, p)
    @printf("Separation continuation (SpEC, isolated-horizon BCs, matrix-free N–K), compactified to i⁰\n")
    @printf("   M=(%.3f, %.3f)/hole (R₊=(%.3f, %.3f))   d: %.3f → %.3f   width=%.2g·d\n",
            bh1.mass, bh2.mass, R1, R2, d0, dtarget, wfac)
    @printf("   spin₁=%s  spin₂=%s   v₁=%s  v₂=%s\n", bh1.spin, bh2.spin, bh1.velocity, bh2.velocity)
    @printf("   mesh L=d/2,A_in=2d (topology d-independent): Ne=%d  ndofs/field=%d  conforming=%s\n",
            mesh0.Ne, dof0.ndofs, is_conforming(mesh0))
    @printf("   p=%d  accept=%.1e  maxit=%d  threads=%d\n", p, accept, maxit, Threads.nthreads())
    flush(stdout)
end

# One solve at separation d on a prebuilt mesh, warm-started from `u0` (or `nothing` for the
# cold anchor). Isolated-horizon excision BCs: apparent-horizon (solved-K Cook–Pfeiffer θ=0)
# Robin on ψ, no-shear shift, and the default Neumann lapse (∂_s(αψ)=0). The frame is
# asymptotically inertial (β→0 at i⁰); orbital motion, if wanted, goes into per-hole velocities.
solve_at(d, mesh, u0) = solve_xcts(freedata(d), mesh, p; mortar = true, horizon_bc = true,
                             shift_bc = true, u0 = u0, init = :seed, linear = :matrix_free,
                             globalization = :dogleg, tol = tol, maxit = maxit, verbose = verbose)

# Run the apparent-horizon finder from (origin, r_guess) on the SOLVED data. If it converges to
# a surface (finder `success`), return that surface's properties — expansion norm |Θ| (= the
# finder residual `H_norm`; ≈0 ⟺ a genuine marginally-outer-trapped surface), areal radius
# √(A/4π), irreducible mass √(A/16π), Korzyński spin J (+ embedding axis), and Christodoulou
# mass. NOTE we deliberately do NOT gate on |Θ| being small: the caller is asking for the
# properties of these surfaces, and |Θ| is reported AS ONE of those properties so a non-trapped
# excision sphere is shown (flagged) rather than hidden. Returns `(; ok=false, H_norm)` only if
# the finder errors or fails to converge at all.
function find_ah(m, U, dof, mesh, refel, origin, r_guess)
    hor = try
        apparent_horizon(m, U, dof, mesh, refel; origin = origin, lmax = 10, r_guess = r_guess, maxiters = 400)
    catch
        return (; ok = false, H_norm = Inf)
    end
    hor.success || return (; ok = false, H_norm = hor.H_norm)
    q = horizon_quantities(m, U, dof, mesh, refel; origin = origin, lmax = 10, r_guess = r_guess, maxiters = 400)
    q.success || return (; ok = false, H_norm = hor.H_norm)
    return (; ok = true, H_norm = hor.H_norm, R_areal = sqrt(hor.area / (4π)),
            M_irr = q.irreducible_mass, M_Christ = q.christodoulou_mass, J = q.spin, axis = q.spin_axis)
end
fmt_ah(label, h) = h.ok ?
    @sprintf("   %-7s: |Θ|=%.1e %-11s R_areal=%.4f  M_irr=%.4f  M_Christ=%.4f  J=%.3e  axis=(%.2f, %.2f, %.2f)",
             label, h.H_norm, h.H_norm < 1.0e-4 ? "(MOTS)" : "(NOT trapped)",
             h.R_areal, h.M_irr, h.M_Christ, h.J, h.axis[1], h.axis[2], h.axis[3]) :
    @sprintf("   %-7s: finder did not converge (|Θ|=%.1e)", label, h.H_norm)

# Physical diagnostics of the SOLVED data at separation d — printed for EVERY converged step
# (the anchor and each accepted continuation step):
#   • ADM mass / linear momentum / angular momentum (Richardson to the i⁰ limit);
#   • each INDIVIDUAL horizon (the per-hole excision spheres), found from its excision centre:
#     expansion norm |Θ| (+ whether it is actually trapped), areal radius, irreducible &
#     Christodoulou mass, Korzyński spin + axis;
#   • the COMMON apparent horizon, searched from the COM — reported as a genuine common horizon
#     only if it is trapped (|Θ| < 1e-4) AND its areal radius encloses both holes (R_areal > d/2);
#     otherwise a note that none was found.
function report_validity(d, U)
    try
        m = freedata(d); mesh = makemesh(d); dof = DofHandler(mesh, p)
        adm = adm_quantities(m, U, dof, mesh, refel)            # i⁰ limit (auto-scaled R, Richardson)
        @printf("   M_ADM=%.4f  P_ADM=(%.2e, %.2e, %.2e)  J_ADM=(%.2e, %.2e, %.2e)\n",
                adm.M_ADM, adm.P_ADM[1], adm.P_ADM[2], adm.P_ADM[3],
                adm.J_ADM[1], adm.J_ADM[2], adm.J_ADM[3])
        # individual horizons (per-hole excision spheres), searched from each hole centre
        println(fmt_ah("hole 1", find_ah(m, U, dof, mesh, refel, pos1(d), 1.1 * R1)))
        println(fmt_ah("hole 2", find_ah(m, U, dof, mesh, refel, pos2(d), 1.1 * R2)))
        # common apparent horizon about the COM (origin) — genuine only if trapped AND enclosing both
        c = find_ah(m, U, dof, mesh, refel, SVector(0.0, 0.0, 0.0), max(0.7d, 1.2))
        if c.ok && c.H_norm < 1.0e-4 && c.R_areal > 1.1 * (d / 2)
            println(fmt_ah("common", c))
            @printf("   ⇒ COMMON horizon (trapped, encloses both holes); Penrose: M_ADM=%.4f %s M_irr=%.4f\n",
                    adm.M_ADM, adm.M_ADM ≥ c.M_irr ? "≥" : "<", c.M_irr)
        elseif c.ok && c.R_areal > 1.1 * (d / 2)
            @printf("   ⇒ a common-scale surface was found (R_areal=%.4f) but |Θ|=%.1e ≫ 0 — NOT a trapped common horizon\n",
                    c.R_areal, c.H_norm)
        else
            @printf("   ⇒ no common apparent horizon found; the per-hole excisions are the BHs\n")
        end
    catch e
        @printf("   (validity diagnostics unavailable @ d=%.3f: %s)\n", d, sprint(showerror, e))
    end
    flush(stdout)
end

report(sol, d, t) = (h = sol.result.history;
    @printf(" d=%.3f: converged=%s  iters=%d  ‖R‖ %.2e → %.2e   (%.0fs)\n",
            d, sol.result.converged, sol.result.iters, h[1], h[end], t); flush(stdout))
accepted(sol) = sol.result.history[end] ≤ accept

# Warm-start seed for the next mesh: verbatim if the topology is unchanged, else a structural
# patch-fraction transfer of the previous solution. Never cold (a close binary will not converge
# from a flat/seed start).
#
# WARNING: `dof_next.ndofs == dof_prev.ndofs` is only a CHEAP PROXY for "the two meshes have
# identical DofHandler numbering" — which is what reusing `u0 = U_prev` VERBATIM actually
# requires (global DOF index g must denote the same node in both meshes). It compares ONLY the
# per-field coefficient count, NOT the element connectivity or the DOF ordering. It is safe HERE
# only because the topology is pinned by construction: L=d/2, A_in=2d and fixed cell counts make
# `makemesh` emit the identical mesh (same patches, connectivity, ordering) at every d, with only
# the node coordinates moving — so equal ndofs ⟺ identical numbering. If you change masses/spins
# (R1,R2 snap to different cell counts) or leave the touching regime, two DIFFERENT meshes could
# coincidentally share a coefficient count and this branch would SILENTLY mis-map U_prev. The
# robust alternative is to always call `transfer_solution` (it reproduces U_prev to machine
# precision when the topology does match); the verbatim path is purely an optimization that skips
# the per-DOF point location.
function warmstart(U_prev, mesh_prev, dof_prev, d_next, mesh_next, dof_next)
    dof_next.ndofs == dof_prev.ndofs && return U_prev
    @printf("   (topology changed: %d → %d dofs/field — transferring solution)\n",
            dof_prev.ndofs, dof_next.ndofs)
    return transfer_solution(U_prev, dof_prev, mesh_prev, dof_next, mesh_next, refel, freedata(d_next))
end

# ---- anchor at the well-separated d0 (cold) -----------------------------------------------
@printf("\nanchor: d=%.3f  (cold init=:seed) ...\n", d0); flush(stdout)
mesh = makemesh(d0); dof = DofHandler(mesh, p)
t = @elapsed sol = solve_at(d0, mesh, nothing)
report(sol, d0, t)
if !accepted(sol)
    @printf("FAILED at the anchor d=%.3f (‖R‖=%.2e > %.1e) — raise d0.\n=== done ===\n",
            d0, sol.result.history[end], accept)
    exit(0)
end
d = d0; U = sol.U; bestd = d0
report_validity(d, U)

# ---- descend in d, warm-started (u0 = U_prev or transferred), adaptive step ---------------
step = step0
while d > dtarget
    global d, U, mesh, dof, step, bestd, sol, t
    dnext = max(d - step, dtarget)
    @printf("\nstep: d %.3f → %.3f  (Δd=%.3g, warm-started) ...\n", d, dnext, step); flush(stdout)
    mesh_next = makemesh(dnext); dof_next = DofHandler(mesh_next, p)
    u0 = warmstart(U, mesh, dof, dnext, mesh_next, dof_next)
    t = @elapsed sol = solve_at(dnext, mesh_next, u0)
    report(sol, dnext, t)
    if accepted(sol)
        d = dnext; U = sol.U; mesh = mesh_next; dof = dof_next; bestd = d
        step = min(1.5step, 2step0)
        report_validity(d, U)
    else
        step /= 2
        if step < stepfloor
            @printf("\nstall: cannot advance past d=%.3f to ‖R‖≤%.1e even with Δd<%.3g — the close binary\n",
                    d, accept, stepfloor)
            @printf("   is at the compactness ceiling; try higher p, a smaller attenuation width, or tangential per-hole boosts.\n")
            break
        end
    end
end

@printf("\n=== done: closest converged separation d=%.3f ===\n", bestd)
flush(stdout)
