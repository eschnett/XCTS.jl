# M9 — Fixed-mesh MASS continuation to a COMMON-HORIZON binary on the TANGENT mesh.
#
# Two close, full-strength (width=Inf), non-spinning (a=0) superposed Kerr–Schild
# holes on the TOUCHING ("tangent") two-ball mesh, compactified to i⁰. Start at a
# small per-hole mass M (well-separated → easy convergence; the fixed excision sphere
# is then in the WEAK field, so the superposed Dirichlet data is very accurate) and
# walk M UP to the target 0.5, feeding each converged solution forward as the next
# Newton guess (u0). The grid — including the excision radius R1≈0.5 sized for the
# FINAL M=½ horizon (r₊=2M=1.0) — is fixed across all M: at M=½ the (common) horizon
# is in the domain, while at small M the much smaller individual horizons (r₊=0.2 at
# M=0.1) sit inside the excision spheres and are excised.
#
# The endpoint M=½, d=1.5, R1=0.5, width=Inf is the scale-equivalent of the documented
# stalling M=1, d=3, R1=1.0 case (M6–M8); mass continuation provides a different
# homotopy path/basin, and the run is an EXPERIMENT campaign over solver method
# (:tangent | :lu | :gmres), globalization (:dogleg | :linesearch | :ptc) and mesh
# resolution (p, layer counts, R1) to drive the constraint residual ‖R‖ toward 1e-4.
#
# For the binary the superposition is NOT an exact solution, so relψ/relβ/relQ are
# DEVIATIONS from the seed (physics), NOT errors. The ACCURACY is the free-DOF Newton
# residual ‖R‖ = sol.result.history[end] (the constraint violation).
#
# Run:  JULIA_EXCLUSIVE=1 julia -t N --project=. continuation_mass.jl [p] [glob] [method]
#   p       polynomial degree            (default 2)
#   glob    :dogleg | :linesearch | :ptc (default :dogleg)
#   method  :tangent | :lu | :gmres      (default :tangent)
# Mesh/continuation overridable via ENV: XCTS_D XCTS_R1 XCTS_M0 XCTS_MTARGET
#   XCTS_MANG XCTS_MH XCTS_MB XCTS_MI XCTS_MS XCTS_TOL XCTS_MAXIT XCTS_STEP0

using XCTS
using HexMeshes: make_two_ball_mesh
using HexCGSEM: DofHandler
using StaticArrays: SVector
using Printf, Dates
using LinearAlgebra: BLAS

# ---- configuration -------------------------------------------------------------
p      = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
glob   = length(ARGS) ≥ 2 ? Symbol(ARGS[2]) : :dogleg
method = length(ARGS) ≥ 3 ? Symbol(ARGS[3]) : :tangent

getf(k, d) = haskey(ENV, k) ? parse(Float64, ENV[k]) : d
geti(k, d) = haskey(ENV, k) ? parse(Int, ENV[k]) : d

d       = getf("XCTS_D", 1.5)            # separation (centres ±d/2)
R1      = getf("XCTS_R1", 0.5)           # excision radius, sized for M=½ (r₊=1.0); R1<d/2
M0      = getf("XCTS_M0", 0.1)           # starting per-hole mass
Mtarget = getf("XCTS_MTARGET", 0.5)      # final per-hole mass (common horizon)
Mang    = geti("XCTS_MANG", p ≥ 6 ? 3 : 2)
Mh      = geti("XCTS_MH", p ≥ 6 ? 3 : 2)
Mb      = geti("XCTS_MB", p ≥ 6 ? 2 : 1)
Mi      = geti("XCTS_MI", p ≥ 6 ? 2 : 1)
Ms      = geti("XCTS_MS", 2)
tol     = getf("XCTS_TOL", 1.0e-10)      # Newton target (easy steps reach it in ~4 iters)
accept  = getf("XCTS_ACCEPT", 1.0e-4)    # advance the continuation when ‖R‖ ≤ this (the user's target)
maxit   = geti("XCTS_MAXIT", 40)         # floored steps run to maxit; keep modest for fast floor detection
step0   = getf("XCTS_STEP0", 0.05)
stepcap = 0.1
stepfloor = getf("XCTS_STEPFLOOR", 5.0e-3)

# ---- fixed touching ("tangent") two-ball mesh, sized for the M=½ endpoint --------
# Touching mode forces L=d/2; do NOT pass L. R1<d/2 required.
mesh = make_two_ball_mesh(Float64, R1, Inf, d, Mang; M_h = Mh, M_b = Mb, M_i = Mi, M_s = Ms,
                          inner_bc = :dirichlet, mode = :touching)
dof = DofHandler(mesh, p)
@printf("M9 mass-continuation on the TANGENT (touching) two-ball mesh, compactified to i⁰\n")
@printf("   d=%.3f (centres ±%.3f), R1=%.3f (M=½ horizon r₊=%.2f), width=Inf, a=0\n", d, d/2, R1, 2Mtarget)
@printf("   M: %.3f → %.3f   mesh: Mang=%d Mh=%d Mb=%d Mi=%d Ms=%d  Ne=%d\n",
        M0, Mtarget, Mang, Mh, Mb, Mi, Ms, mesh.Ne)
@printf("   p=%d  ndofs/field=%d  total DOFs=%d  method=%s  glob=%s  Newton-tol=%.1e  accept=%.1e  maxit=%d  threads=%d  BLAS=%d\n\n",
        p, dof.ndofs, 5*dof.ndofs, method, glob, tol, accept, maxit, Threads.nthreads(), BLAS.get_num_threads())
flush(stdout)

mk(M) = SuperposedKerrSchild([(mass = M, position = ( d/2, 0.0, 0.0), width = Inf),
                              (mass = M, position = (-d/2, 0.0, 0.0), width = Inf)])

# ---- ≥1/min progress: a background heartbeat task (robust while the main thread is
#      blocked in a long LU; needs ≥2 threads, which every run uses). -------------
function with_heartbeat(f; interval = 30.0)
    stop = Threads.Atomic{Bool}(false)
    t0 = time()
    hb = Threads.@spawn while !stop[]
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

function trysolve(M, U0)
    m = mk(M)
    with_heartbeat() do
        if U0 === nothing
            solve_xcts(m, mesh, p; init = :seed, method = method, globalization = glob,
                       verbose = true, tol = tol, maxit = maxit)
        else
            solve_xcts(m, mesh, p; u0 = U0, method = method, globalization = glob,
                       verbose = true, tol = tol, maxit = maxit)
        end
    end
end

# ---- common-horizon check on the SEED metric (solved ψ moves only ~1e-3). --------
# Common horizon areal radius scales linearly with M: ≈5.3·M (2.65 at M=½). Individual
# (coordinate) horizon areal radius is r₊=2M; flag "common" when areal radius ≫ 2M.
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

# Advance the continuation whenever the solve reaches the acceptance tolerance (the
# user's 1e-4 target) — full 1e-10 convergence is not required to carry a good warm
# start forward. `floor_of` is the residual the step actually reached.
accepted(s) = s.result.history[end] ≤ accept
floor_of(s) = s.result.history[end]

# ---- anchor solve at M0 (cold :seed) -------------------------------------------
M = M0
@printf("anchor: M=%.3f  (d/2)/r₊=%.2f  cold :seed ...\n", M, (d/2)/(2M)); flush(stdout)
t = @elapsed sol = trysolve(M, nothing)
prnt(sol, t); println()
if !accepted(sol)
    @printf("FAILED at the anchor mass M=%.3f (‖R‖=%.2e > accept=%.1e) — drop M0 (XCTS_M0) and retry.\n=== M9 DONE ===\n",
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
            @printf("   → retry at higher p / different method (:lu, :gmres) / globalization (:ptc) / finer mesh.\n")
            break
        end
    end
end

println()
if M ≥ Mtarget
    @printf("=== M9: REACHED the common-horizon endpoint M=%.3f each at ‖R‖=%.3e (≤%.1e) ===\n",
            Mtarget, bestfloor, accept)
    report_horizon(Mtarget)
end
@printf("=== M9 DONE: largest M with ‖R‖≤%.1e = %.3f (‖R‖=%.2e) ===\n", accept, bestM_1e4, bestfloor)
flush(stdout)
