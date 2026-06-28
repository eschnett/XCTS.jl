# ANALYSIS driver: converged binary SKS on the 3D MORTAR mesh with the iterative
# ILU-GMRES (preconditioned Newton-Krylov) solver, with INDEPENDENT constraint
# evaluation and horizon mass/spin diagnostics at every converged mass, plus a
# checkpoint of the solved field U.
#
# This extends `continuation_mass_mortar.jl` (mass continuation M=M0→Mtarget on a
# fixed mortar two-ball mesh, warm-started) with, at each accepted M:
#   * constraint_norms(...; source=:analytic)  — the free-data (superposition)
#     constraint violation, the source the solve must remove;
#   * constraint_norms(...; source=:solved)    — the independent ADM constraint
#     violation of the actual solution (Hamiltonian H and momentum |M|), the
#     headline validation that the solve produced Einstein-constraint-satisfying data;
#   * horizon_quantities(...) on the SOLVED data — common + individual apparent
#     horizons: area, irreducible & Christodoulou mass, Korzyński spin, axis;
#   * Serialization checkpoint of (M, U, config) to analysis/out/.
#
# Run:  JULIA_EXCLUSIVE=1 julia -t N --project=. analysis/analyze_binary_mortar.jl [p] [glob]
# ENV:  XCTS_D XCTS_R1 XCTS_M0 XCTS_MTARGET XCTS_M XCTS_MF XCTS_MH XCTS_MI XCTS_MS
#       XCTS_A XCTS_TOL XCTS_ACCEPT XCTS_MAXIT XCTS_STEP0 XCTS_STEPFLOOR XCTS_LINEAR
#       XCTS_RWIN (constraint radial window half-extent about each centre; default off)
#       XCTS_OUT  (checkpoint dir; default analysis/out)  XCTS_SPIN (per-hole spin a)

using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: DofHandler, ReferenceElement, build_constraints
using StaticArrays: SVector
using Printf, Dates, Serialization
using LinearAlgebra: BLAS

p      = length(ARGS) ≥ 1 ? parse(Int, ARGS[1]) : 2
glob   = length(ARGS) ≥ 2 ? Symbol(ARGS[2]) : :dogleg
method = length(ARGS) ≥ 3 ? Symbol(ARGS[3]) : :tangent

getf(k, d) = haskey(ENV, k) ? parse(Float64, ENV[k]) : d
geti(k, d) = haskey(ENV, k) ? parse(Int, ENV[k]) : d
gets(k, d) = get(ENV, k, d)

d       = getf("XCTS_D", 1.5)
R1      = getf("XCTS_R1", 0.5)
M0      = getf("XCTS_M0", 0.1)
Mtarget = getf("XCTS_MTARGET", 0.5)
aspin   = getf("XCTS_SPIN", 0.0)
width   = getf("XCTS_WIDTH", Inf)        # Gaussian attenuation width (Inf ⇒ none, the hard seed)
adm_R   = getf("XCTS_ADM_R", 20.0)       # ADM surface-integral radius (R and 2R)
spec    = haskey(ENV, "XCTS_SPEC") && ENV["XCTS_SPEC"] != "0"   # SpEC conformal-data superposition (direct K)
Mnear   = geti("XCTS_M", 4)
Mfar    = geti("XCTS_MF", 2)
Mh      = geti("XCTS_MH", p ≥ 6 ? 3 : 2)
Mi      = geti("XCTS_MI", 2)
Ms      = geti("XCTS_MS", 2)
Aval    = haskey(ENV, "XCTS_A") ? parse(Float64, ENV["XCTS_A"]) : nothing
tol     = getf("XCTS_TOL", 1.0e-10)
accept  = getf("XCTS_ACCEPT", 1.0e-4)
maxit   = geti("XCTS_MAXIT", 20)
step0   = getf("XCTS_STEP0", 0.05)
stepcap = 0.1
stepfloor = getf("XCTS_STEPFLOOR", 1.0e-2)
linear  = Symbol(gets("XCTS_LINEAR", "ilu_gmres"))
rwin    = haskey(ENV, "XCTS_RWIN") ? parse(Float64, ENV["XCTS_RWIN"]) : nothing
outdir  = gets("XCTS_OUT", joinpath(@__DIR__, "out"))
mkpath(outdir)

mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mnear;
                                      A = Aval, M_f = Mfar, M_h = Mh, M_i = Mi, M_s = Ms,
                                      inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
dof = DofHandler(mesh, p)
C, indep = build_constraints(dof, mesh, refel)
nind = length(indep)

@printf("ANALYSIS: binary SKS on the MORTAR two-ball mesh, compactified to i⁰\n")
@printf("   d=%.3f (centres ±%.3f), R1=%.3f, width=%.3g, a=%.2f, ADM R=%.0f, free-data=%s\n",
        d, d/2, R1, width, aspin, adm_R, spec ? "SpEC(γ̃,K direct)" : "3+1-ADM")
@printf("   M: %.3f → %.3f   mesh: M(near)=%d M_f=%d M_h=%d M_i=%d M_s=%d  Ne=%d  conforming=%s\n",
        M0, Mtarget, Mnear, Mfar, Mh, Mi, Ms, mesh.Ne, is_conforming(mesh))
@printf("   p=%d  ndofs/field=%d  n_indep/field=%d  reduced DOFs=%d  method=%s glob=%s linear=%s\n",
        p, dof.ndofs, nind, 5*nind, method, glob, linear)
@printf("   Newton-tol=%.1e accept=%.1e maxit=%d threads=%d BLAS=%d  out=%s\n\n",
        tol, accept, maxit, Threads.nthreads(), BLAS.get_num_threads(), outdir)
flush(stdout)

_holes(M) = [(mass = M, spin = aspin, position = ( d/2, 0.0, 0.0), width = width),
             (mass = M, spin = aspin, position = (-d/2, 0.0, 0.0), width = width)]
mk(M) = spec ? SuperposedKerrSchildSpEC(_holes(M)) : SuperposedKerrSchild(_holes(M))

function with_heartbeat(f; interval = 30.0)
    stop = Threads.Atomic{Bool}(false)
    t0 = time()
    Threads.@spawn while !stop[]
        sleep(interval); stop[] && break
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
        kw = (; C = C, indep = indep, method = method, globalization = glob, linear = linear,
              verbose = true, tol = tol, maxit = maxit)
        U0 === nothing ? solve_xcts(m, mesh, p; init = :seed, kw...) : solve_xcts(m, mesh, p; u0 = U0, kw...)
    end
end

# ---- diagnostics at a converged M -------------------------------------------------
function diagnose(M, sol)
    m = mk(M)
    # (3) independent ADM constraints: free data (the violation to remove) vs solution
    ca = try
        constraint_norms(m, mesh, refel; source = :analytic)
    catch err
        @printf("   [constraints:analytic FAILED: %s]\n", err); nothing
    end
    cs = try
        constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof)
    catch err
        @printf("   [constraints:solved FAILED: %s]\n", err); nothing
    end
    if ca !== nothing && cs !== nothing
        @printf("   constraints  free-data: L2_H=%.3e Linf_H=%.3e L2_M=%.3e | solved: L2_H=%.3e Linf_H=%.3e L2_M=%.3e (skip %d elt)\n",
                ca.L2_H, ca.Linf_H, ca.L2_M, cs.L2_H, cs.Linf_H, cs.L2_M, cs.n_elements_skipped)
    end
    # (4) horizon masses & spins on the SOLVED data. Guard the EXPENSIVE Korzyński
    # spin (Ricci-flow uniformization): only attempt where a horizon can exist, and
    # only if the AH finder actually converges — else the flow spins on a garbage
    # surface (Ricci-flow underflow) and wastes minutes.
    function hq(label, origin, rg, attempt)
        if !attempt
            @printf("   horizon %-8s skipped (M=%.3f: no horizon in domain yet)\n", label, M); return nothing
        end
        try
            hor = apparent_horizon(m, sol.U, dof, mesh, refel; origin = origin, lmax = 12, r_guess = rg, maxiters = 600)
            if !hor.success
                @printf("   horizon %-8s AH finder did not converge (r_guess=%.2f)\n", label, rg); return nothing
            end
            q = horizon_quantities(m, sol.U, dof, mesh, refel; origin = origin, lmax = 12, r_guess = rg, maxiters = 600)
            @printf("   horizon %-8s area=%.4f  M_irr=%.4f  M_Christ=%.4f  spin J=%.3e  axis=%s\n",
                    label, q.area, q.irreducible_mass, q.christodoulou_mass, q.spin, string(round.(Tuple(q.spin_axis); digits=3)))
            return q
        catch err
            @printf("   horizon %-8s FAILED: %s\n", label, err); return nothing
        end
    end
    # common horizon appears once the holes are close/massive enough (~M≳0.18 here);
    # an individual horizon is in the domain only when its r₊=2M exceeds the excision R1.
    qp = hq("hole+", SVector(d / 2, 0.0, 0.0), max(2.0 * M, 0.6), 2M > R1 + 0.05)
    qc = hq("common", SVector(0.0, 0.0, 0.0), max(5.3 * M, 0.7), M ≥ 0.18)
    # ADM mass & angular momentum at i⁰ — the binding-energy / total-spin observable
    adm = try
        a = adm_quantities(m, sol.U, dof, mesh, refel; R = adm_R)
        @printf("   ADM   M_ADM=%.4f  J_ADM=%s  (R=%.0f,%.0f)\n", a.M_ADM,
                string(round.(Tuple(a.J_ADM); digits = 4)), a.R, 2 * a.R)
        a
    catch err
        @printf("   ADM   FAILED: %s\n", err); nothing
    end
    return (; constraints_analytic = ca, constraints_solved = cs, horizon_plus = qp, horizon_common = qc, adm)
end

_wtag() = (spec ? "spec_" : "") * (isfinite(width) ? (@sprintf("w%.2f", width)) : "wInf")
function checkpoint(M, sol, diag, step)
    fn = joinpath(outdir, @sprintf("bin_p%d_%s_M%.4f.jls", p, _wtag(), M))
    cfg = (; d, R1, p, M, step, aspin, width, spec, Mnear, Mfar, Mh, Mi, Ms, A = Aval, Ne = mesh.Ne, ndofs = dof.ndofs,
           linear, method, glob, converged = sol.result.converged, rnorm = sol.result.history[end],
           relψ = sol.relψ, relβ = sol.relβ, relQ = sol.relQ)
    tmp = fn * ".tmp"                              # atomic: a wall-time kill mid-write can't corrupt fn
    serialize(tmp, (; config = cfg, U = sol.U,
                    constraints_analytic = diag.constraints_analytic, constraints_solved = diag.constraints_solved))
    mv(tmp, fn; force = true)
    @printf("   checkpoint → %s\n", fn)
    flush(stdout)
end

# Latest valid checkpoint for THIS config (largest M), for resume after a wall-time
# kill / crash. Config must match (mesh, masses, solver) or the iterate is meaningless.
function latest_checkpoint()
    isdir(outdir) || return nothing
    best = nothing; bestM = -Inf
    for f in readdir(outdir)
        (startswith(f, @sprintf("bin_p%d_%s_M", p, _wtag())) && endswith(f, ".jls")) || continue
        ck = try
            deserialize(joinpath(outdir, f))
        catch
            continue                              # ignore a truncated/corrupt file
        end
        c = ck.config
        same = c.d == d && c.R1 == R1 && c.p == p && c.aspin == aspin && get(c, :width, Inf) == width &&
               get(c, :spec, false) == spec &&
               c.Mnear == Mnear && c.Mfar == Mfar && c.Mh == Mh && c.Mi == Mi && c.Ms == Ms && c.A == Aval &&
               length(ck.U) == 5 * dof.ndofs
        (same && c.converged && c.M > bestM) || continue
        bestM = c.M
        best = (; M = c.M, U = ck.U, step = get(c, :step, step0), file = f)
    end
    return best
end

prnt(sol, t) = (h = sol.result.history;
    @printf("  converged=%s iters=%d  ‖R‖ %.3e→%.3e  rel ψ=%.2e β=%.2e Q=%.2e  (%.0fs)\n",
            sol.result.converged, sol.result.iters, h[1], h[end], sol.relψ, sol.relβ, sol.relQ, t);
    @printf("  ‖R‖ history: %s\n", join((@sprintf("%.2e", r) for r in h), " ")); flush(stdout))

accepted(s) = s.result.history[end] ≤ accept

# ---- resume from the latest checkpoint, or solve the cold anchor ------------------
resume = gets("XCTS_RESUME", "auto") == "off" ? nothing : latest_checkpoint()
if resume !== nothing
    M = resume.M; U = resume.U; step = resume.step; bestM = M
    @printf("RESUME from %s: M=%.4f, step=%.4g (anchor + ramp ≤ M skipped)\n\n", resume.file, M, step)
    flush(stdout)
else
    M = M0; step = step0
    @printf("anchor: M=%.3f  cold :seed ...\n", M); flush(stdout)
    t = @elapsed sol = trysolve(M, nothing)
    prnt(sol, t)
    if !accepted(sol)
        @printf("FAILED at anchor M=%.3f (‖R‖=%.2e > %.1e). Drop XCTS_M0.\n=== DONE ===\n", M, sol.result.history[end], accept)
        flush(stdout); exit(0)
    end
    U = sol.U
    diag = diagnose(M, sol); checkpoint(M, sol, diag, step); println()
    bestM = M
end

# ---- ascend ----------------------------------------------------------------------
n = 1
while M < Mtarget
    global M, U, step, n, sol, t, bestM, diag
    n += 1
    Mnext = min(M + step, Mtarget)
    @printf("step %d: M %.3f → %.3f  (ΔM=%.4g, warm) ...\n", n, M, Mnext, step); flush(stdout)
    t = @elapsed sol = trysolve(Mnext, U)
    prnt(sol, t)
    if accepted(sol)
        M = Mnext; U = sol.U; bestM = M
        step = min(step * 1.5, stepcap)
        diag = diagnose(M, sol); checkpoint(M, sol, diag, step); println()
    else
        @printf("   (not accepted; halving ΔM)\n")
        step /= 2
        if step < stepfloor
            @printf("\nFLOOR: cannot advance past M=%.3f to ‖R‖≤%.1e (best floor ‖R‖≈%.2e).\n", M, accept, sol.result.history[end])
            # still record the stalled iterate's free-data + (partial) solved constraints for the report
            @printf("   stalled-iterate diagnostics at M=%.3f:\n", Mnext)
            diagnose(Mnext, sol)
            break
        end
    end
end

println()
@printf("=== DONE: largest converged M=%.3f (≤ accept=%.1e); checkpoints in %s ===\n", bestM, accept, outdir)
flush(stdout)
