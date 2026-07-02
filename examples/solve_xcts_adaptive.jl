# Automated mesh adaptation for an XCTS solve — a worked example of `solve_xcts_adaptive`.
#
# Instead of hand-picking mesh parameters (near-hole M, far-field M_f, radial layers M_h/M_i/M_s,
# degree p) and checking by hand that the mesh is "good enough", this starts from a deliberately
# COARSE seed and lets the driver refine it: a spectral-decay indicator (+ the independent
# constraint residual) says where and how the current solution is under-resolved, and the driver
# either raises the global degree p (where the field is smooth) or bumps the worst region's
# resolution knob (where it is rough), re-solving warm-started each level until the truncation
# proxy / ADM-mass QoI stops changing. The printed per-level table (proxy, node-weighted residual,
# M_ADM vs DOF count) is the automated version of a manual convergence study.
#
#     julia --project=. examples/solve_xcts_adaptive.jl            # single black hole (default)
#     julia --project=. examples/solve_xcts_adaptive.jl binary     # close equal-mass binary
#
# NB the global constraint norm is NODE-weighted (`weighting=:node`), NOT a physical-volume
# integral, so the compactified far field near i⁰ does not dominate the error measure.

using XCTS
using HexMeshes: make_one_hole_ball_mortar_mesh, make_asymmetric_two_hole_ball_mortar_mesh
using StaticArrays: SVector
using Printf

mode = length(ARGS) ≥ 1 ? Symbol(ARGS[1]) : :single

if mode === :single
    # ---- single black hole: exact Kerr–Schild free data (width=Inf); M_ADM must converge to 1.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    R1 = 1.5                                     # excision radius (r₊ = 2M would be 2; 1.5 excises inside)
    build_mesh(k) = make_one_hole_ball_mortar_mesh(Float64, R1, Inf, k.M;
                        M_f = k.M_f, M_h = k.M_h, M_i = k.M_i, M_s = k.M_s,
                        inner_bc = :dirichlet, outer_bc = :dirichlet)
    knobs0 = (; M = 2, M_f = 2, M_h = 1, M_i = 1, M_s = 1)
    # matrix-free Newton–Krylov (LOR-preconditioned) — never assembles the (p+1)⁶ Jacobian, so high
    # p fits in laptop RAM; dogleg is efficient at the inexact-GMRES residual floor.
    solve_opts = (; horizon_bc = false, shift_bc = false, tol = 1e-10, maxit = 40,
                  globalization = :dogleg, linear = :matrix_free, verbose = false)
    # excision surface(s) to report a horizon at: the single hole at the origin (KS r₊ = 2M = 2).
    horizons = [("hole", SVector(0.0, 0.0, 0.0), 2.0)]

else  # :binary — close equal-mass at-rest binary (SpEC direct-K, width≈d), isolated-horizon BCs
    d = 6.0
    bh = (mass = 0.5, spin = (0.0, 0.0, 0.0), velocity = (0.0, 0.0, 0.0))
    R1 = 2 * bh.mass                                       # Schwarzschild horizon radius r₊ = 2M
    pos1 = SVector(-d / 2, 0.0, 0.0); pos2 = SVector(d / 2, 0.0, 0.0)
    m = SuperposedKerrSchildSpEC([(; bh..., position = Tuple(pos1), width = d),
                                  (; bh..., position = Tuple(pos2), width = d)])
    build_mesh(k) = make_asymmetric_two_hole_ball_mortar_mesh(Float64, R1, R1, Inf,
                        pos1[1], pos2[1], k.M; L = d / 2, A_in = 2d,
                        M_f = k.M_f, M_h = k.M_h, M_i = k.M_i, M_s = k.M_s,
                        inner_bc = :dirichlet, outer_bc = :dirichlet)
    knobs0 = (; M = 2, M_f = 2, M_h = 1, M_i = 1, M_s = 1)
    solve_opts = (; horizon_bc = true, shift_bc = true,
                  horizon_centers = [Tuple(pos1), Tuple(pos2)],
                  tol = 1e-10, maxit = 30, globalization = :dogleg,
                  linear = :matrix_free, verbose = false)
    # excision surfaces to report a horizon at: the two per-hole excision spheres (r₊ = 2M = R1).
    horizons = [("hole1", pos1, 1.1 * R1), ("hole2", pos2, 1.1 * R1)]
end

# ---- per-iteration analytics: ADM quantities + apparent-horizon quantities at each excision ----
# Ported from examples/continuation_separation.jl (find_ah / fmt_ah). Robust: a finder failure is
# reported, never thrown, so the driver's QoI self-test always gets M_ADM back. Wired in as the
# `qoi` hook, which the driver calls once per adaptive level on the SOLVED data.
function find_ah(m, U, dof, mesh, refel, origin, r_guess)
    hor = try
        apparent_horizon(m, U, dof, mesh, refel; origin = origin, lmax = 10, r_guess = r_guess, maxiters = 400)
    catch
        return (; ok = false, H_norm = Inf)
    end
    hor.success || return (; ok = false, H_norm = hor.H_norm)
    q = try
        horizon_quantities(m, hor, U, dof, mesh, refel)   # reuse the located horizon; no second find
    catch
        return (; ok = false, H_norm = hor.H_norm)
    end
    q.success || return (; ok = false, H_norm = hor.H_norm)
    return (; ok = true, H_norm = hor.H_norm, R_areal = sqrt(hor.area / (4π)),
            M_irr = q.irreducible_mass, M_Christ = q.christodoulou_mass, J = q.spin, axis = q.spin_axis)
end

fmt_ah(label, h) = h.ok ?
    @sprintf("     %-6s |Θ|=%.1e %-13s R_areal=%.4f  M_irr=%.4f  M_Christ=%.4f  J=%.3e  axis=(%.2f,%.2f,%.2f)",
             label, h.H_norm, h.H_norm < 1e-4 ? "(MOTS)" : "(NOT trapped)",
             h.R_areal, h.M_irr, h.M_Christ, h.J, h.axis[1], h.axis[2], h.axis[3]) :
    @sprintf("     %-6s finder did not converge (|Θ|=%.1e)", label, h.H_norm)

const _alevel = Ref(0)
# One call per adaptive level: print ADM mass / linear & angular momentum (Richardson to i⁰) and
# the apparent-horizon quantities at each excision surface; return M_ADM for the self-test.
function report_analytics(U, mesh, dof, refel)
    lvl = _alevel[]; _alevel[] += 1
    M_ADM = NaN
    try
        adm = adm_quantities(m, U, dof, mesh, refel)
        M_ADM = adm.M_ADM
        @printf("   ── analytics L%d ──  M_ADM=%.6f  P_ADM=(%.2e, %.2e, %.2e)  J_ADM=(%.2e, %.2e, %.2e)\n",
                lvl, adm.M_ADM, adm.P_ADM[1], adm.P_ADM[2], adm.P_ADM[3],
                adm.J_ADM[1], adm.J_ADM[2], adm.J_ADM[3])
    catch e
        @printf("   ── analytics L%d ──  (ADM unavailable: %s)\n", lvl, sprint(showerror, e))
    end
    for (label, c, rg) in horizons
        println(fmt_ah(label, find_ah(m, U, dof, mesh, refel, c, rg)))
    end
    flush(stdout)
    return M_ADM
end
qoi = report_analytics

@printf("=== adaptive XCTS (%s), threads=%d ===\n", mode, Threads.nthreads()); flush(stdout)

# Resolution caps bound memory: the assembled coupled Jacobian (and its ILU factor) at high p or
# on a heavily h-refined mesh is many GB. Defaults are LAPTOP-safe; raise via env for a compute
# node (run.sh's `adaptive` task sets XCTS_MAXP=6 / XCTS_MAXNDOFS large on Symmetry).
max_p     = parse(Int, get(ENV, "XCTS_MAXP", "4"))
max_ndofs = parse(Int, get(ENV, "XCTS_MAXNDOFS", "120000"))
max_lvls  = parse(Int, get(ENV, "XCTS_MAXLEVELS", "6"))
# Stopping tolerances. Default 1e-4 = the genuine convergence knee (the single-BH QoI settles at
# M_ADM≈1.0004 by p=3 and stops there). A target ≲1e-8 is NOT reachable in this configuration and
# only makes the loop grind to the budget cap: `max_proxy` is the MAX over the worst-resolved
# (compactified far-field / strong-field near-hole) elements, so it plateaus above 1e-10 within the
# DOF budget; and the QoI cannot be reproducible below the `gmres_rtol=1e-8` solver residual floor.
# To genuinely chase 1e-10 you must ALSO raise the resolution caps and lower `gmres_rtol`. Override
# any of these via env for a deeper convergence study.
proxy_tol = parse(Float64, get(ENV, "XCTS_PROXY_TOL", "1e-4"))
qoi_tol   = parse(Float64, get(ENV, "XCTS_QOI_TOL", "1e-4"))
res = solve_xcts_adaptive(m, build_mesh, knobs0, 2;
        solve_opts = solve_opts,
        proxy_tol = proxy_tol, sigma_p_threshold = 1.0,
        max_levels = max_lvls, max_p = max_p, max_ndofs = max_ndofs,
        weighting = :node, qoi = qoi, qoi_tol = qoi_tol, verbose = true)

println("\n=== convergence self-test (M_ADM vs resolution) ===")
@printf("%-4s %-4s %-9s %-11s %-11s %-11s  %s\n", "L", "p", "ndofs", "max_proxy", "L2_H[node]", "M_ADM", "action")
for h in res.history
    @printf("%-4d %-4d %-9d %-11.3e %-11.3e %-11s  %s\n",
            h.level, h.p, h.ndofs, h.max_proxy, h.L2_H,
            isnan(h.qoi) ? "—" : @sprintf("%.6f", h.qoi), h.action)
end
@printf("\nconverged=%s  final: p=%d, knobs=%s, ndofs=%d\n",
        res.converged, res.p, res.knobs, res.dof.ndofs)
