# Separation continuation to a close binary black hole — the supported close-binary workflow.
#
# Two SpEC superposed-Kerr-Schild holes (`SuperposedKerrSchildSpEC`: direct mean curvature
# K = Σₐ wₐ Kₐ, Gaussian attenuation width ≈ separation d) on a two-hole MORTAR mesh
# compactified to i⁰, with the SpEC isolated-horizon excision BCs (Cook–Pfeiffer θ = 0 Robin
# on ψ + no-shear shift), solved by ILU-preconditioned GMRES Newton–Krylov.
#
# With the apparent-horizon BC the per-hole mass is fixed by the excision radius R1 = r₊ = 2M,
# so the common horizon is approached by bringing the excisions together — decreasing the
# separation d — not by raising the mass. We walk d from well-separated (≈ two isolated
# single-BH solves, easy) DOWN toward close, warm-starting each step.
#
# KEY: with the big-cube half-side pinned to A = 2d the mesh TOPOLOGY is d-independent
# (identical element count and DofHandler numbering — only the node coordinates move, the
# near-hole nodes co-moving with their hole), so the warm start is the previous solution
# verbatim, `u0 = U_prev` — a co-moving (Lagrangian) continuation. Only the mortar constraint
# operator C is rebuilt per step.
#
# Mass convention: the bare masses sum to 1 (M₁ = M₂ = ½). The close binary sits near a
# compactness ceiling set by the superposed-seed quality, so the walk may stall before the
# holes merge into a common horizon.
#
# INTENDED FOR A SYMMETRY COMPUTE NODE — run it directly, multi-threaded (no SLURM here; wrap
# with the launcher for a batch job):
#     JULIA_NUM_THREADS=64 julia --project=. examples/continuation_separation.jl [p] [d0] [dtarget]
# Optional CLI args: p (degree, default 2), d0 (start separation), dtarget (final separation).

using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: DofHandler, ReferenceElement
using StaticArrays: SVector
using Printf

# ---- parameters (edit for your run) -------------------------------------------------------
p        = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2        # polynomial degree (p=4 for production)
d0       = length(ARGS) ≥ 2 ? parse(Float64, ARGS[2]) : 8.0  # starting (well-separated) separation
dtarget  = length(ARGS) ≥ 3 ? parse(Float64, ARGS[3]) : 2.2  # final (close) separation
M        = 0.5             # per-hole bare mass (M₁ = M₂; sum to 1)
R1       = 2M              # excision = horizon radius r₊ = 2M (fixed across the walk)
wfac     = 1.0            # attenuation width = wfac·d  (SpEC practice: M ≲ w ≲ d)
Ω₀       = 0.0            # orbital corotation angular velocity (0 = momentarily at rest)
Mnear    = 4              # fine near-hole cells per hole-cube edge
Mfar     = 2              # coarse far-field cells (even; must divide Mnear)
Mh, Mi, Ms = 1, 1, 1     # radial cells: hole inflation / outer inflation / compactified shell
tol      = 1.0e-10       # Newton residual tolerance
accept   = 1.0e-4        # advance the continuation once ‖R‖ ≤ this
maxit    = 25            # max Newton iterations per separation
step0    = 1.0           # initial Δd (descending)
stepfloor = 0.05         # give up once Δd has shrunk below this
verbose  = true          # per-Newton-iteration progress (useful for long compute-node runs)

@assert dtarget > 2R1 "need d > 2·R1 (excisions must not overlap): dtarget=$dtarget, 2R1=$(2R1)"
@assert d0 ≥ dtarget

refel = ReferenceElement(Float64, p)
makemesh(d) = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mnear; A = 2d, M_f = Mfar,
                                             M_h = Mh, M_i = Mi, M_s = Ms,
                                             inner_bc = :dirichlet, outer_bc = :dirichlet)
freedata(d) = SuperposedKerrSchildSpEC([(mass = M, position = ( d / 2, 0.0, 0.0), width = wfac * d),
                                        (mass = M, position = (-d / 2, 0.0, 0.0), width = wfac * d)])

let mesh0 = makemesh(d0), dof0 = DofHandler(mesh0, p)
    @printf("Separation continuation (SpEC, isolated-horizon BCs, ILU-GMRES), compactified to i⁰\n")
    @printf("   M=%.3f/hole (R1=r₊=%.3f)   d: %.3f → %.3f   width=%.2g·d   Ω₀=%.3f\n", M, R1, d0, dtarget, wfac, Ω₀)
    @printf("   mesh A=2d (topology d-independent): Ne=%d  ndofs/field=%d  conforming=%s\n",
            mesh0.Ne, dof0.ndofs, is_conforming(mesh0))
    @printf("   p=%d  accept=%.1e  maxit=%d  threads=%d\n", p, accept, maxit, Threads.nthreads())
    flush(stdout)
end

# One warm-started solve at separation d (`u0 = U_prev`, or `nothing` for the cold anchor).
solve_at(d, u0) = solve_xcts(freedata(d), makemesh(d), p; mortar = true, horizon_bc = true,
                             shift_bc = true, orbital_omega = Ω₀, u0 = u0, init = :seed,
                             linear = :ilu_gmres, globalization = :dogleg, tol = tol,
                             maxit = maxit, verbose = verbose)

# Physical diagnostics of the SOLVED data at separation d: ADM mass/spin (Richardson to the i⁰
# limit) and the common apparent horizon if one has formed — gated on the finder residual |H|
# so a stalled, non-trapped surface is not reported as a horizon.
function report_validity(d, U)
    try
        m = freedata(d); mesh = makemesh(d); dof = DofHandler(mesh, p)
        adm = adm_quantities(m, U, dof, mesh, refel)            # i⁰ limit (auto-scaled R, Richardson)
        @printf("   M_ADM=%.4f  J_ADM=(%.2e, %.2e, %.2e)\n", adm.M_ADM, adm.J_ADM[1], adm.J_ADM[2], adm.J_ADM[3])
        hor = try
            apparent_horizon(m, U, dof, mesh, refel; origin = SVector(0.0, 0.0, 0.0),
                             lmax = 10, r_guess = max(0.7d, 1.2), maxiters = 400)
        catch
            nothing
        end
        if hor !== nothing && hor.success && hor.H_norm < 1.0e-4 && sqrt(hor.area / (4π)) > 1.1 * (d / 2)
            Mirr = sqrt(hor.area / (16π))
            @printf("   common horizon (|H|=%.1e): M_irr=%.4f  Penrose: M_ADM %s √(A/16π)=%.4f\n",
                    hor.H_norm, Mirr, adm.M_ADM ≥ Mirr ? "≥" : "<", Mirr)
        else
            @printf("   no converged common horizon @ d=%.3f (|H|=%.1e); the per-hole excisions are the BHs\n",
                    d, hor === nothing ? Inf : hor.H_norm)
        end
    catch
        @printf("   (validity diagnostics unavailable @ d=%.3f)\n", d)
    end
    flush(stdout)
end

report(sol, d, t) = (h = sol.result.history;
    @printf(" d=%.3f: converged=%s  iters=%d  ‖R‖ %.2e → %.2e   (%.0fs)\n",
            d, sol.result.converged, sol.result.iters, h[1], h[end], t); flush(stdout))
accepted(sol) = sol.result.history[end] ≤ accept

# ---- anchor at the well-separated d0 (cold) -----------------------------------------------
@printf("\nanchor: d=%.3f  (cold init=:seed) ...\n", d0); flush(stdout)
t = @elapsed sol = solve_at(d0, nothing)
report(sol, d0, t)
if !accepted(sol)
    @printf("FAILED at the anchor d=%.3f (‖R‖=%.2e > %.1e) — raise d0.\n=== done ===\n",
            d0, sol.result.history[end], accept)
    exit(0)
end
d = d0; U = sol.U; bestd = d0
report_validity(d, U)

# ---- descend in d, warm-started (u0 = U_prev; A=2d ⇒ identical DOF layout), adaptive step --
step = step0
while d > dtarget
    global d, U, step, bestd, sol, t
    dnext = max(d - step, dtarget)
    @printf("\nstep: d %.3f → %.3f  (Δd=%.3g, warm-started) ...\n", d, dnext, step); flush(stdout)
    t = @elapsed sol = solve_at(dnext, U)
    report(sol, dnext, t)
    if accepted(sol)
        d = dnext; U = sol.U; bestd = d
        step = min(1.5step, 2step0)
        report_validity(d, U)
    else
        step /= 2
        if step < stepfloor
            @printf("\nstall: cannot advance past d=%.3f to ‖R‖≤%.1e even with Δd<%.3g — the close binary\n",
                    d, accept, stepfloor)
            @printf("   is at the compactness ceiling; try higher p, a smaller attenuation width, or Ω₀ ≠ 0.\n")
            break
        end
    end
end

@printf("\n=== done: closest converged separation d=%.3f ===\n", bestd)
flush(stdout)
