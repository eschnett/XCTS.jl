# MASS continuation to a COMMON-HORIZON binary on the 3D MORTAR mesh.
#
# Two close, full-strength (width=Inf), non-spinning (a=0) superposed Kerr–Schild
# holes on `make_two_hole_ball_mortar_mesh` (fine near-hole resolution `M` decoupled
# from coarse far-field `M_f` through non-conforming mortar interfaces), compactified
# to i⁰. Start at a small per-hole mass M (well-separated → easy; the fixed excision
# sphere is in the WEAK field, so the superposed Dirichlet data is accurate) and walk
# M UP to the target 0.5, feeding each converged solution forward as the next Newton
# guess (u0). The grid — including R1≈0.5 sized for the FINAL M=½ horizon (r₊=2M=1.0)
# — is fixed across all M: at M=½ the (common) horizon is in the domain, while at
# small M the individual horizons (r₊=0.2 at M=0.1) sit inside the excision spheres.
#
# The mortar mesh REPLACES the sheared conforming two-ball frustum O-grid (whose
# scaled-Jacobian ~0.2–0.4 capped the M9 conforming campaign at M≈0.30/hole) with
# fine near-hole inflation cubes + coarse axis-aligned fill — the mesh-quality fix.
# The non-conforming H¹ space is restored by the mortar constraint operator `C`,
# built ONCE here (mesh fixed) and threaded through `solve_xcts`.
#
# For the binary the superposition is NOT an exact solution, so relψ/relβ/relQ are
# DEVIATIONS from the seed, NOT errors. The ACCURACY is the free-DOF Newton residual
# ‖R‖ = sol.result.history[end] (the constraint violation); accept ≤ 1e-4.
#
# Run:  JULIA_EXCLUSIVE=1 julia -t N --project=. continuation_mass_mortar.jl [p] [glob] [method]
#   p       polynomial degree            (default 2)
#   glob    :dogleg | :linesearch | :ptc (default :dogleg)
#   method  :tangent | :lu               (default :tangent;  :gmres not yet mortar-wired)
# Mesh/continuation overridable via ENV: XCTS_D XCTS_R1 XCTS_M0 XCTS_MTARGET
#   XCTS_M (near-field cells/hole-cube edge) XCTS_MF (far-field cells, even & | M)
#   XCTS_MH XCTS_MI XCTS_MS XCTS_TOL XCTS_ACCEPT XCTS_MAXIT XCTS_STEP0 XCTS_STEPFLOOR

using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: DofHandler, ReferenceElement, build_constraints
using StaticArrays: SVector
using Printf, Dates
using LinearAlgebra: BLAS

# ---- configuration -------------------------------------------------------------
p      = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
glob   = length(ARGS) ≥ 2 ? Symbol(ARGS[2]) : :dogleg
method = length(ARGS) ≥ 3 ? Symbol(ARGS[3]) : :tangent

getf(k, d) = haskey(ENV, k) ? parse(Float64, ENV[k]) : d
geti(k, d) = haskey(ENV, k) ? parse(Int, ENV[k]) : d

d       = getf("XCTS_D", 1.5)            # separation (centres ±d/2); needs R1 < d/2
R1      = getf("XCTS_R1", 0.5)           # excision radius, sized for M=½ (r₊=1.0)
M0      = getf("XCTS_M0", 0.1)           # starting per-hole mass
Mtarget = getf("XCTS_MTARGET", 0.5)      # final per-hole mass (common horizon)
Mnear   = geti("XCTS_M", 4)              # fine near-hole cells per hole-cube edge
Mfar    = geti("XCTS_MF", 2)             # coarse far-field cells (even; must divide Mnear)
Mh      = geti("XCTS_MH", p ≥ 6 ? 3 : 2)
Mi      = geti("XCTS_MI", 2)
Ms      = geti("XCTS_MS", 2)
Aval    = haskey(ENV, "XCTS_A") ? parse(Float64, ENV["XCTS_A"]) : nothing  # big-cube half-side; smaller A ⇒ fewer smooth-region elements (default 2d)
tol     = getf("XCTS_TOL", 1.0e-10)
accept  = getf("XCTS_ACCEPT", 1.0e-4)    # advance the continuation when ‖R‖ ≤ this
maxit   = geti("XCTS_MAXIT", 40)
step0   = getf("XCTS_STEP0", 0.05)
stepcap = 0.1
stepfloor = getf("XCTS_STEPFLOOR", 5.0e-3)

# ---- fixed mortar two-ball mesh, sized for the M=½ endpoint; build C once --------
mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mnear;
                                      A = Aval, M_f = Mfar, M_h = Mh, M_i = Mi, M_s = Ms,
                                      inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
dof = DofHandler(mesh, p)
C, indep = build_constraints(dof, mesh, refel)   # mortar constraint operator, built ONCE
nind = length(indep)
@printf("MASS continuation on the MORTAR two-ball mesh, compactified to i⁰\n")
@printf("   d=%.3f (centres ±%.3f), R1=%.3f (M=½ horizon r₊=%.2f), width=Inf, a=0\n", d, d/2, R1, 2Mtarget)
@printf("   M: %.3f → %.3f   mesh: M(near)=%d M_f(far)=%d M_h=%d M_i=%d M_s=%d  Ne=%d  conforming=%s\n",
        M0, Mtarget, Mnear, Mfar, Mh, Mi, Ms, mesh.Ne, is_conforming(mesh))
@printf("   p=%d  ndofs/field=%d  n_indep/field=%d  reduced DOFs=%d (full=%d)  method=%s glob=%s\n",
        p, dof.ndofs, nind, 5*nind, 5*dof.ndofs, method, glob)
@printf("   Newton-tol=%.1e  accept=%.1e  maxit=%d  threads=%d  BLAS=%d\n\n",
        tol, accept, maxit, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)

mk(M) = SuperposedKerrSchild([(mass = M, position = ( d/2, 0.0, 0.0), width = Inf),
                              (mass = M, position = (-d/2, 0.0, 0.0), width = Inf)])

# ---- ≥1/min progress: background heartbeat (robust while blocked in a long LU) ---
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

# Linear solver: :ilu_gmres (ILU-preconditioned GMRES, ~10 resolution-independent
# iterations, avoids the O(N²) direct-LU fill-in — the production-code approach) or
# :lu (direct UMFPACK, the original; only affordable at low p). Default ilu_gmres.
linear = Symbol(get(ENV, "XCTS_LINEAR", "ilu_gmres"))

function trysolve(M, U0)
    m = mk(M)
    with_heartbeat() do
        if U0 === nothing
            solve_xcts(m, mesh, p; C = C, indep = indep, init = :seed, method = method,
                       globalization = glob, linear = linear, verbose = true, tol = tol, maxit = maxit)
        else
            solve_xcts(m, mesh, p; C = C, indep = indep, u0 = U0, method = method,
                       globalization = glob, linear = linear, verbose = true, tol = tol, maxit = maxit)
        end
    end
end

# ---- common-horizon check on the SEED metric (solved ψ moves only ~1e-3). --------
function report_horizon(M)
    m = mk(M)
    rg = max(5.3 * M, 0.3)
    ch = apparent_horizon(m; origin = SVector(0.0, 0.0, 0.0), lmax = 16, r_guess = rg, maxiters = 800)
    if !ch.success
        ch = apparent_horizon(m; origin = SVector(0.05, 0.0, 0.0), lmax = 16, r_guess = rg, maxiters = 800)
    end
    if ch.success
        ar = sqrt(ch.area / (4π))
        tag = ar > 3M ? "COMMON" : "(individual-scale)"
        @printf("   seed horizon @ M=%.3f: areal r=%.3f  %s  (individual r₊=2M=%.3f)\n", M, ar, tag, 2M)
    else
        @printf("   seed horizon @ M=%.3f: finder did not converge (likely no common horizon yet)\n", M)
    end
    flush(stdout)
end

prnt(sol, t) = (h = sol.result.history;
    @printf("  converged=%s iters=%d  ‖R‖ %.3e→%.3e  rel ψ=%.2e β=%.2e Q=%.2e  (%.0fs)\n",
            sol.result.converged, sol.result.iters, h[1], h[end], sol.relψ, sol.relβ, sol.relQ, t);
    @printf("  ‖R‖ history: %s\n", join((@sprintf("%.2e", r) for r in h), " "));
    flush(stdout); flush(stderr))

accepted(s) = s.result.history[end] ≤ accept
floor_of(s) = s.result.history[end]

# ---- anchor solve at M0 (cold :seed) -------------------------------------------
M = M0
@printf("anchor: M=%.3f  (d/2)/r₊=%.2f  cold :seed ...\n", M, (d/2)/(2M)); flush(stdout)
t = @elapsed sol = trysolve(M, nothing)
prnt(sol, t); println()
if !accepted(sol)
    @printf("FAILED at the anchor mass M=%.3f (‖R‖=%.2e > accept=%.1e) — drop M0 (XCTS_M0) and retry.\n=== DONE ===\n",
            M, floor_of(sol), accept)
    flush(stdout); exit(0)
end
U = sol.U
report_horizon(M)
bestM_1e4 = M
bestfloor = floor_of(sol)

# ---- ascend in M, warm-started, adaptive step ----------------------------------
step = step0; n = 1
while M < Mtarget
    global M, U, step, n, sol, t, bestM_1e4, bestfloor
    n += 1
    Mnext = min(M + step, Mtarget)
    @printf("step %d: M %.3f → %.3f  (d/2)/r₊ %.2f → %.2f, ΔM=%.4g, warm-started [%s/%s] ...\n",
            n, M, Mnext, (d/2)/(2M), (d/2)/(2Mnext), step, method, glob); flush(stdout)
    t = @elapsed sol = trysolve(Mnext, U)
    prnt(sol, t)
    if accepted(sol)
        M = Mnext; U = sol.U; bestM_1e4 = M; bestfloor = floor_of(sol)
        step = min(step * 1.5, stepcap)
        report_horizon(M)
    else
        step /= 2
        if step < stepfloor
            @printf("\nFLOOR: cannot advance past M=%.3f to ‖R‖≤%.1e even with ΔM<%.4g (best step floor≈%.2e).\n",
                    M, accept, stepfloor, floor_of(sol))
            @printf("   → retry at higher p / finer near-hole M / different globalization.\n")
            break
        end
    end
end

println()
if M ≥ Mtarget
    @printf("=== REACHED the common-horizon endpoint M=%.3f each at ‖R‖=%.3e (≤%.1e) ===\n",
            Mtarget, bestfloor, accept)
    report_horizon(Mtarget)
end
@printf("=== DONE: largest M with ‖R‖≤%.1e = %.3f (‖R‖=%.2e) ===\n", accept, bestM_1e4, bestfloor)
flush(stdout)
