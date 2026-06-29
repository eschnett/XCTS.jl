# SEPARATION continuation to a close common-horizon binary on the two-hole MORTAR mesh.
#
# Two SpEC superposed-Kerr-Schild holes (`SuperposedKerrSchildSpEC`, direct K, Gaussian
# attenuation width ≈ d) on `make_two_hole_ball_mortar_mesh`, compactified to i⁰, with
# the isolated-horizon excision BCs (Cook–Pfeiffer θ=0 Robin on ψ + no-shear shift) and
# ILU-preconditioned GMRES Newton-Krylov. With the apparent-horizon BC the per-hole mass
# is fixed by the excision radius R1 (= the horizon r₊ = 2M), so the COMMON horizon is
# approached by bringing the excisions together — i.e. by decreasing the separation d,
# not by raising the mass.
#
# Walk d from well-separated (easy, ≈ two isolated single-BH solves) DOWN toward close,
# warm-starting each step. KEY: with the big-cube half-side pinned to A = 2d the mesh
# TOPOLOGY is d-independent (identical element count and DofHandler numbering — verified),
# so the warm start is the previous solution verbatim, `u0 = U_prev`: a co-moving
# (Lagrangian) continuation in which every DOF keeps its field value as its node
# translates with d, so the near-hole strong-field structure follows the holes.
#
# Mass convention: bare masses sum to 1 (M₁ = M₂ = ½). Realistic resolutions run on
# Symmetry (see run.sh); the close common-horizon binary may stall at the documented
# compactness ceiling.
#
# Run:  JULIA_EXCLUSIVE=1 julia -t N --project=. continuation_separation.jl [p]
# Env:  XCTS_M_HOLE (per-hole mass, default 0.5)   XCTS_R1 (excision, default 2M)
#       XCTS_D0 (start d, default 8) XCTS_DTARGET (end d, default 2.2; needs d > 2 R1)
#       XCTS_WFAC (width = WFAC·d, default 1)  XCTS_OMEGA (orbital Ω₀, default 0)
#       XCTS_M XCTS_MF XCTS_MH XCTS_MI XCTS_MS (mesh)  XCTS_TOL XCTS_ACCEPT XCTS_MAXIT
#       XCTS_STEP0 XCTS_STEPFLOOR  XCTS_LINEAR (default ilu_gmres)

using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: DofHandler, ReferenceElement
using StaticArrays: SVector
using Printf, Dates

p = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
getf(k, d) = haskey(ENV, k) ? parse(Float64, ENV[k]) : d
geti(k, d) = haskey(ENV, k) ? parse(Int, ENV[k]) : d

M       = getf("XCTS_M_HOLE", 0.5)        # per-hole mass (M₁ = M₂; sum to 1)
R1      = getf("XCTS_R1", 2M)             # excision = horizon r₊ = 2M (fixed across d)
d0      = getf("XCTS_D0", 8.0)            # starting (well-separated) separation
dtarget = getf("XCTS_DTARGET", 2.2)       # final (close) separation; needs d > 2 R1
wfac    = getf("XCTS_WFAC", 1.0)          # attenuation width = wfac · d  (SpEC: M ≲ w ≲ d)
Ω₀      = getf("XCTS_OMEGA", 0.0)         # orbital angular velocity (0 = momentarily at rest)
Mnear   = geti("XCTS_M", 4)
Mfar    = geti("XCTS_MF", 2)
Mh      = geti("XCTS_MH", 1)
Mi      = geti("XCTS_MI", 1)
Ms      = geti("XCTS_MS", 1)
tol     = getf("XCTS_TOL", 1.0e-10)
accept  = getf("XCTS_ACCEPT", 1.0e-4)     # advance when ‖R‖ ≤ this
maxit   = geti("XCTS_MAXIT", 30)
step0   = getf("XCTS_STEP0", 1.0)         # initial Δd (descending)
stepfloor = getf("XCTS_STEPFLOOR", 0.05)
linear  = Symbol(get(ENV, "XCTS_LINEAR", "ilu_gmres"))

@assert dtarget > 2R1 "need d > 2·R1 (excisions must not overlap): dtarget=$dtarget, 2R1=$(2R1)"
refel = ReferenceElement(Float64, p)
makemesh(d) = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mnear; A = 2d, M_f = Mfar,
                                             M_h = Mh, M_i = Mi, M_s = Ms,
                                             inner_bc = :dirichlet, outer_bc = :dirichlet)
mk(d) = SuperposedKerrSchildSpEC([(mass = M, position = ( d / 2, 0.0, 0.0), width = wfac * d),
                                  (mass = M, position = (-d / 2, 0.0, 0.0), width = wfac * d)])

let mesh0 = makemesh(d0), dof0 = DofHandler(mesh0, p)
    @printf("SEPARATION continuation on the two-hole MORTAR mesh (SpEC, AH-BC), compactified to i⁰\n")
    @printf("   M=%.3f/hole (R1=r₊=%.3f), d: %.3f → %.3f, width=%.2g·d, Ω₀=%.3f\n", M, R1, d0, dtarget, wfac, Ω₀)
    @printf("   mesh A=2d (topology d-independent): Ne=%d  ndofs/field=%d  conforming=%s\n",
            mesh0.Ne, dof0.ndofs, is_conforming(mesh0))
    @printf("   p=%d  linear=%s  accept=%.1e  maxit=%d  threads=%d\n\n",
            p, linear, accept, maxit, Threads.nthreads())
    flush(stdout)
end

# ≥1/min heartbeat (robust while blocked in a long ILU-GMRES Newton step).
function with_heartbeat(f; interval = 30.0)
    stop = Threads.Atomic{Bool}(false)
    t0 = time()
    Threads.@spawn while !stop[]
        sleep(interval)
        stop[] && break
        println(stderr, @sprintf("    [heartbeat] +%5.0fs  %s", time() - t0, Dates.format(now(), "HH:MM:SS")))
        flush(stderr)
    end
    try
        return f()
    finally
        stop[] = true
    end
end

function trysolve(d, U0)
    m = mk(d)
    mesh = makemesh(d)
    with_heartbeat() do
        solve_xcts(m, mesh, p; mortar = true, horizon_bc = true, shift_bc = true, orbital_omega = Ω₀,
                   u0 = U0, init = :seed, linear = linear, globalization = :dogleg,
                   verbose = true, tol = tol, maxit = maxit)
    end
end

# Physical validity of the SOLVED data at separation d: ADM mass/spin at i⁰, the common
# apparent horizon (the excisions are horizon-fitted, so each individual horizon sits ON
# its excision; the common MOTS, once it forms, is the in-domain observable), and the
# Penrose check M_ADM ≥ √(A_outer/16π).
function report_validity(d, U)
    try
        m = mk(d); mesh = makemesh(d); dof = DofHandler(mesh, p)
        adm = adm_quantities(m, U, dof, mesh, refel)            # Richardson to the i⁰ limit (auto-scaled large R)
        @printf("   M_ADM=%.4f  J_ADM=(%.2e, %.2e, %.2e)\n", adm.M_ADM, adm.J_ADM[1], adm.J_ADM[2], adm.J_ADM[3])
        hor = try
            apparent_horizon(m, U, dof, mesh, refel; origin = SVector(0.0, 0.0, 0.0),
                             lmax = 10, r_guess = max(0.7d, 1.2), maxiters = 400)
        catch
            nothing
        end
        # A genuine MOTS converges to |H| ~ 1e-13; a stalled, non-trapped surface floors
        # at |H| ~ O(0.1–10). Gate on the residual — the finder's `success` flag alone
        # (stall-detection) otherwise reports spurious "common horizons".
        if hor !== nothing && hor.success && hor.H_norm < 1.0e-4 && sqrt(hor.area / (4π)) > 1.1 * (d / 2)
            Mirr = sqrt(hor.area / (16π))
            @printf("   common horizon (solved, |H|=%.1e): M_irr=%.4f  Penrose: M_ADM %s √(A/16π)=%.4f\n",
                    hor.H_norm, Mirr, adm.M_ADM ≥ Mirr ? "≥" : "<", Mirr)
        else
            @printf("   no converged common horizon @ d=%.3f (|H|=%.1e); the per-hole excision spheres are the BHs\n",
                    d, hor === nothing ? Inf : hor.H_norm)
        end
    catch
        @printf("   (validity diagnostics unavailable @ d=%.3f)\n", d)
    end
    flush(stdout)
end

prnt(sol, d, t) = (h = sol.result.history;
    @printf("  d=%.3f converged=%s iters=%d  ‖R‖ %.3e→%.3e  (%.0fs)\n",
            d, sol.result.converged, sol.result.iters, h[1], h[end], t); flush(stdout))
accepted(s) = s.result.history[end] ≤ accept

# Anchor at the well-separated d0 (cold :seed).
@printf("anchor: d=%.3f  cold :seed ...\n", d0); flush(stdout)
t = @elapsed sol = trysolve(d0, nothing)
prnt(sol, d0, t)
if !accepted(sol)
    @printf("FAILED at the anchor d=%.3f (‖R‖=%.2e > %.1e) — raise XCTS_D0.\n=== DONE ===\n",
            d0, sol.result.history[end], accept)
    flush(stdout); exit(0)
end
d = d0; U = sol.U; bestd = d0
report_validity(d, U)

# Descend in d, warm-started (u0 = U_prev; A=2d ⇒ identical DOF layout), adaptive step.
step = step0
while d > dtarget
    global d, U, step, sol, t, bestd
    dnext = max(d - step, dtarget)
    @printf("step: d %.3f → %.3f  (Δd=%.3g, warm-started) ...\n", d, dnext, step); flush(stdout)
    t = @elapsed sol = trysolve(dnext, U)
    prnt(sol, dnext, t)
    if accepted(sol)
        d = dnext; U = sol.U; bestd = d
        step = min(step * 1.5, 2 * step0)
        report_validity(d, U)
    else
        step /= 2
        if step < stepfloor
            @printf("\nFLOOR: cannot advance past d=%.3f to ‖R‖≤%.1e even with Δd<%.3g.\n",
                    d, accept, stepfloor)
            @printf("   → the close binary is at the compactness ceiling; try higher p / nonzero Ω₀.\n")
            break
        end
    end
end

println()
@printf("=== DONE: closest converged separation d=%.3f (‖R‖≤%.1e) ===\n", bestd, accept)
flush(stdout)
