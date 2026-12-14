# Automated mesh adaptation for the XCTS solve — a convergence-driven refinement loop
# (the "B + C + D" of the plan) that removes the manual choice of mesh parameters.
#
# The loop refines from a COARSE seed mesh, so the initial mesh need not be good — the
# whole point is to reach a reasonable, resolution-controlled solution without knowing a
# priori how much resolution is needed. Each level:
#
#   1. (C1) guard the mesh quality — warn on distorted / inverted elements.
#   2. solve `solve_xcts`, warm-started from the previous level via `transfer_solution`.
#   3. evaluate indicators on the SOLVED field:
#        • spectral-decay indicator (HexCGSEM `spectral_indicator`) — per-element truncation
#          proxy + smoothness σ, the primary "where / how under-resolved" signal, which works
#          on any iterate (it does not presuppose a converged good solution);
#        • the independent constraint residual (`constraint_norms`, `weighting=:node`) — a
#          physically-meaningful global error and per-element cross-check. The global norm is
#          NODE-weighted, NOT a physical-volume integral, so the compactified far field cannot
#          dominate it.
#      plus optional physical QoIs (ADM mass, horizon mass) for a Richardson-style self-test.
#   4. stop when the truncation proxy / QoI is below tolerance (or a budget cap is hit).
#   5. (D) otherwise refine: aggregate the proxy per REGION (`element_region`), pick the worst
#      region, and — using its smoothness σ — either raise the global degree `p` (smooth ⇒
#      exponential gain) or bump that region's h-resolution knob (rough ⇒ split).
#
# The per-level `history` (proxy, node-weighted residual, QoIs vs DOF count) IS a deliverable:
# it is the automated version of "vary the mesh to confirm it is optimal", with a defensible
# error estimate. This does NOT change the free-data compactness ceiling (a separate problem);
# it automates resolution selection, improves accuracy-per-DOF, and reports convergence.

using HexCGSEM: ReferenceElement, DofHandler, build_constraints, ndofs, ModalDecay, spectral_indicator
using HexMeshes: Mesh, is_conforming, element_region, regional_reduce, mesh_quality_report, REGIONS

# compact fixed-significant-digit formatting for the verbose log (avoids a Printf dependency)
_sig(x, n = 3) = isfinite(x) ? string(round(x; sigdigits = n)) : string(x)

# Combined per-element spectral indicator over all NF solved field components: the truncation
# proxy is the MAX over components (any under-resolved field flags the element); the smoothness
# σ is the MIN over components (the least-smooth field decides h-vs-p).
function _combined_indicator(md::ModalDecay, dof::DofHandler{3}, U::AbstractVector)
    nd = dof.ndofs
    proxy = zeros(Float64, size(dof.local2global, 2))
    sigma = fill(Inf, size(dof.local2global, 2))
    for f in 1:NF
        r = spectral_indicator(md, dof, view(U, ((f - 1) * nd + 1):(f * nd)))
        @. proxy = max(proxy, r.proxy)
        @. sigma = min(sigma, r.sigma)
    end
    return (; proxy, sigma)
end

# The refinement move for the worst region, given its smoothness σ. Smooth & p-headroom ⇒ raise
# the global degree; otherwise bump the region's resolution knob. Tangential moves (`:hole` /
# `:fill` → M & M_f ×2) preserve the mortar nesting invariants (M_f even, M_f | M); radial moves
# (`:outer` → M_i, `:shell` → M_s) are independent of nesting. Returns (knobs, p, description).
function _refine_move(knobs, p, region::Symbol, σ::Float64; sigma_p_threshold::Float64, max_p::Int)
    if σ > sigma_p_threshold && p < max_p
        return (knobs, p + 1, "p $(p)→$(p + 1) (smooth: σ=$(round(σ; digits = 2)) in :$region)")
    elseif region === :shell
        return ((; knobs..., M_s = knobs.M_s + 1), p, "M_s $(knobs.M_s)→$(knobs.M_s + 1) (:shell)")
    elseif region === :outer
        return ((; knobs..., M_i = knobs.M_i + 1), p, "M_i $(knobs.M_i)→$(knobs.M_i + 1) (:outer)")
    else # :hole or :fill — tangential h-refinement (nesting-safe: both ×2)
        return ((; knobs..., M = 2knobs.M, M_f = 2knobs.M_f), p,
                "M,M_f ×2 ($(knobs.M),$(knobs.M_f))→($(2knobs.M),$(2knobs.M_f)) (:$region)")
    end
end

"""
    solve_xcts_adaptive(m, build_mesh, knobs0, p0; kwargs...) → NamedTuple

Convergence-driven adaptive XCTS solve. `m` is the (fixed) free-data metric; `build_mesh(knobs)`
returns a `Mesh{3}` from a resolution-knob `NamedTuple` `knobs = (; M, M_f, M_h, M_i, M_s)`
(the geometry / physical configuration is captured inside the closure); `knobs0` / `p0` seed a
COARSE starting mesh and degree. The loop refines (per the module docstring) until the global
truncation proxy falls below `proxy_tol`, an optional QoI converges to `qoi_tol`, or a budget
cap (`max_levels`, `max_p`) is hit.

Keywords:
  * `solve_opts::NamedTuple` — splatted into `solve_xcts` (e.g. `horizon_bc`, `shift_bc`,
    `horizon_centers`, `horizon_omega`, `tol`, `maxit`, `globalization`, `linear`); `mortar`,
    `C`, `indep`, `u0`, `init` are managed by the loop.
  * `mortar::Bool = true` — build/pass mortar constraints each level.
  * `proxy_tol = 1e-3`, `sigma_p_threshold = 1.0`, `max_levels = 6`, `max_p = 8`.
  * `max_ndofs = typemax(Int)` — per-field DOF budget: stop (keeping the last solved level)
    rather than attempt a solve whose assembled coupled Jacobian would exceed memory. Set this
    to a machine-safe value when running with tight tolerances / high `max_p`.
  * `weighting = :node` — global constraint-norm weighting (`:node` / `:element` / `:volume`).
  * `qoi = nothing` — optional `(U, mesh, dof, refel) -> Real` for the self-test; converges when
    two consecutive levels agree to `qoi_tol` (relative).
  * `min_scaled_jacobian = 0.2` — C1 guard threshold; `verbose`, `io`.

Returns `(; U, mesh, dof, refel, p, knobs, history, converged)`, where `history` is a vector of
per-level NamedTuples `(; level, p, Ne, ndofs, max_proxy, L2_H, L2_M, qoi, min_scaled_jacobian,
solved, residual, action)`.
"""
function solve_xcts_adaptive(m, build_mesh, knobs0, p0::Integer;
                             solve_opts::NamedTuple = (;),
                             mortar::Bool = true,
                             proxy_tol::Real = 1.0e-3,
                             sigma_p_threshold::Real = 1.0,
                             max_levels::Integer = 6,
                             max_p::Integer = 8,
                             max_ndofs::Integer = typemax(Int),
                             weighting::Symbol = :node,
                             qoi = nothing,
                             qoi_tol::Real = 1.0e-3,
                             min_scaled_jacobian::Real = 0.2,
                             verbose::Bool = true,
                             io::IO = stdout)
    knobs = knobs0
    p = Int(p0)
    history = NamedTuple[]
    # current level's mesh/dof/refel …
    mesh = build_mesh(knobs)
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    # … and the previous solved state, carried across iterations for the warm-start transfer.
    U = nothing
    mesh_prev = dof_prev = refel_prev = nothing
    p_prev = p
    knobs_prev = knobs
    prev_qoi = NaN
    converged = false

    verbose && println(io, "adaptive XCTS: seed knobs=", knobs, " p=", p, "  Ne=", mesh.Ne,
                       " ndofs/field=", dof.ndofs, " conforming=", is_conforming(mesh))

    for level in 0:Int(max_levels)
        # DOF budget guard: never attempt a solve on a refined mesh that exceeds `max_ndofs`
        # (the assembled coupled Jacobian would blow the memory budget). Stop with the last
        # successfully solved level. The seed (level 0, U === nothing) is always solved.
        if U !== nothing && dof.ndofs > Int(max_ndofs)
            verbose && println(io, "stop: ndofs/field=", dof.ndofs, " exceeds budget ", max_ndofs,
                               " — keeping level ", level - 1, " (p=", p_prev, ", knobs=", knobs_prev, ")")
            return (; U, mesh = mesh_prev, dof = dof_prev, refel = refel_prev,
                    p = p_prev, knobs = knobs_prev, history, converged)
        end
        guard = mesh_quality_report(mesh; min_scaled_jacobian = min_scaled_jacobian,
                                    io = io, verbose = verbose)
        C, indep = mortar ? build_constraints(dof, mesh, refel) : (nothing, nothing)
        u0 = U === nothing ? nothing :
             transfer_solution(U, dof_prev, mesh_prev, dof, mesh, refel, m; refel_old = refel_prev)
        sol = solve_xcts(m, mesh, p; mortar = mortar, C = C, indep = indep,
                         init = :seed, u0 = u0, solve_opts...)
        U = sol.U
        residual = sol.result.history[end]

        md = ModalDecay(refel)
        ind = _combined_indicator(md, dof, U)
        cn = constraint_norms(m, mesh, refel; source = :solved, U = U, dof = dof, weighting = weighting)
        qoival = NaN
        if qoi !== nothing
            qoival = try
                Float64(qoi(U, mesh, dof, refel))
            catch err
                verbose && println(io, "   (qoi failed: ", err, ")")
                NaN
            end
        end
        max_proxy = maximum(ind.proxy)

        rec = (; level, p, Ne = mesh.Ne, ndofs = dof.ndofs, max_proxy,
               L2_H = cn.L2_H, L2_M = cn.L2_M, qoi = qoival,
               min_scaled_jacobian = guard.min_scaled_jacobian,
               solved = sol.result.converged, residual)
        verbose && println(io, "L", level, ": p=", p, " Ne=", mesh.Ne, " ndofs=", dof.ndofs,
                           "  maxproxy=", _sig(max_proxy), "  L2_H[", weighting, "]=", _sig(cn.L2_H),
                           "  qoi=", isnan(qoival) ? "—" : _sig(qoival, 6),
                           "  minSJ=", _sig(guard.min_scaled_jacobian),
                           "  ‖R‖=", _sig(residual, 2), sol.result.converged ? " ✓" : " ✗")

        # stopping criteria
        qoi_conv = (qoi !== nothing) && isfinite(qoival) && isfinite(prev_qoi) &&
                   abs(qoival - prev_qoi) ≤ qoi_tol * max(abs(qoival), eps())
        if max_proxy < proxy_tol
            push!(history, (; rec..., action = "stop: proxy<tol"))
            converged = true
            break
        elseif qoi_conv
            push!(history, (; rec..., action = "stop: qoi converged"))
            converged = true
            break
        elseif level == Int(max_levels)
            push!(history, (; rec..., action = "stop: max_levels"))
            break
        end

        # (D) refinement decision: worst region by proxy, its smoothness decides p vs h
        reg = element_region(mesh)
        pr = regional_reduce(reg, ind.proxy; reduce = maximum)
        sg = regional_reduce(reg, ind.sigma; reduce = minimum)
        rstar = argmax(r -> get(pr, r, -Inf), collect(keys(pr)))
        σstar = get(sg, rstar, 0.0)
        knobs_new, p_new, action = _refine_move(knobs, p, rstar, σstar;
                                                sigma_p_threshold = Float64(sigma_p_threshold),
                                                max_p = Int(max_p))
        push!(history, (; rec..., action))
        verbose && println(io, "   → refine: ", action)

        # carry the current level as "prev" for the next warm-start transfer, then refine
        mesh_prev, dof_prev, refel_prev = mesh, dof, refel
        p_prev, knobs_prev = p, knobs
        prev_qoi = qoival
        knobs, p = knobs_new, p_new
        mesh = build_mesh(knobs)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
    end

    return (; U, mesh, dof, refel, p, knobs, history, converged)
end
