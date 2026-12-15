# Damped/globalized Newton engine for the coupled XCTS system. `_newton_core` is
# agnostic to HOW the residual and Jacobian are built — it takes closures
# `residual(u) -> Vector` and `jacobian(u) -> SparseMatrixCSC`, imposing the
# HOMOGENEOUS Dirichlet condition `δu = 0` on the constrained DOFs (the iterate
# already carries the exact Dirichlet values). `solve_xcts` (coupled.jl) supplies
# closures backed by PRECOMPUTED free-data caches (so the expensive conformal
# Ricci/curvature is evaluated once, not every step) and injects the non-symmetric
# linear solve (`solve_dirichlet_lu` / ILU-GMRES) and per-block positivity.
#
# Globalization is either a backtracking line search (default) or a trust-region
# Powell dogleg on the merit ½‖R‖² (robust for the stalling strong-field binary).

using HexCGSEM: solve_dirichlet
using LinearAlgebra: norm, dot, lu, transpose

"""
    NewtonResult{T}

Outcome of a Newton solve: the solution `u`, whether it `converged`, the number of
Newton `iters` taken, the final free-DOF residual norm `rnorm`, and the
per-iteration residual `history`.
"""
struct NewtonResult{T}
    u         :: Vector{T}
    converged :: Bool
    iters     :: Int
    rnorm     :: T
    history   :: Vector{T}
end

# Powell single-dogleg step within trust radius Δ, given the (Gauss-)Newton step
# `δN` (‖·‖=nN) and the Cauchy step `δC` (‖·‖=nC, the unconstrained steepest-descent
# minimizer of the merit model). Full Newton if it fits; clipped Cauchy if even that
# leaves the region; otherwise the Cauchy→Newton chord intersected with ‖δ‖=Δ.
function _dogleg_step(δN, nN, δC, nC, Δ)
    nN ≤ Δ && return δN
    nC ≥ Δ && return (Δ / nC) * δC
    d = δN - δC
    a = dot(d, d)
    b = 2 * dot(δC, d)
    c = dot(δC, δC) - Δ^2
    τ = (-b + sqrt(max(b^2 - 4a * c, zero(b)))) / (2a)
    return δC + τ * d
end

"""
    _newton_core(ndofs, dirichlet, residual, jacobian, u0;
                 tol, rtol, maxit, posfloor, αmin, verbose) → NewtonResult

Damped Newton loop on the free DOFs. `residual(u) -> R::Vector` and
`jacobian(u) -> SparseMatrixCSC` are caller-supplied; convergence is measured by
the free-DOF residual norm. Converges when the residual reaches the absolute `tol`
or drops by the relative factor `rtol` (versus the initial residual). Each step
backtracks (halving `α` down to `αmin`) to stay admissible (`posfloor`, if set) and
to reduce the residual; if even the smallest step cannot reduce it the iterate is
at the numerical floor and the loop stops (stagnation).

`stall_steps > 0` stops the loop, with either globalization, once each of the last
`stall_steps` accepted steps has reduced the residual by less than the factor
`stall_factor` (`‖R‖ > stall_factor · ‖R‖_previous`): the residual floor, where an
unreachable `tol` would otherwise spend every step up to `maxit` (24 steps, 7.4 h, of a
`p = 8` pair solve). `converged` then says whether `tol` was reached, as at `maxit`.
"""
function _newton_core(ndofs::Integer, dirichlet::Dict{Int, T}, residual, jacobian,
                      u0::AbstractVector{T}; tol::Real, rtol::Real = 1.0e-10, maxit::Integer,
                      posfloor::Union{Nothing, Real}, αmin::Real, verbose::Bool,
                      rstag::Real = 0, linsolve = nothing, admissible = nothing,
                      dogleg::Bool = false, tr_radius0::Real = -1.0, tr_radiusmax::Real = 1.0e6,
                      tr_min::Real = 1.0e-12, tr_maxshrink::Integer = 60, tr_eta::Real = 1.0e-4,
                      precond_solve = nothing, linop = nothing,
                      stall_steps::Integer = 0, stall_factor::Real = 0.9) where {T}
    isdir = falses(ndofs)
    for d in keys(dirichlet)
        isdir[d] = true
    end
    free = findall(!, isdir)
    zerodir = Dict{Int, T}(d => zero(T) for d in keys(dirichlet))
    # Default linear solve: SPD reduced-system Cholesky (scalar path). The coupled
    # solve injects `solve_dirichlet_lu` (non-symmetric Jacobian).
    _lin = linsolve === nothing ? ((KJ, b) -> solve_dirichlet(KJ, b, zerodir, ndofs)) : linsolve
    # Default admissibility: a uniform positivity floor on all DOFs. The coupled
    # solve injects a per-block predicate (positivity only on the ψ and Q blocks).
    ok = admissible === nothing ? (u -> posfloor === nothing || all(>(T(posfloor)), u)) : admissible
    rn(R) = norm(@view R[free])

    u = collect(T, u0)
    R = residual(u)
    rnorm = rn(R)
    rnorm0 = rnorm
    history = T[rnorm]
    done(r) = r ≤ tol || r ≤ rtol * rnorm0
    # The last `stall_steps` steps each reduced ‖R‖ by less than `stall_factor`.
    stalled() = stall_steps > 0 && length(history) > stall_steps &&
                all(history[i] > T(stall_factor) * history[i - 1]
                    for i in (length(history) - stall_steps + 1):length(history))
    verbose && @info "newton: initial" rnorm

    # Trust-region Powell dogleg on the merit f(u)=½‖R(u)[free]‖². The reduced
    # free-DOF Jacobian `Jff = J[free,free]` is factorized once per iterate; the
    # (Gauss-)Newton step `δN = -Jff⁻¹ r` and the Cauchy step (steepest descent of the
    # merit model) define the dogleg path. A trial step is accepted by the
    # actual/predicted reduction ratio ρ; rejection SHRINKS the trust radius and
    # re-picks the step WITHOUT refactorizing (cheap). Unlike a line search — which
    # can only rescale the fixed Newton direction and collapses when that direction
    # increases the residual — shrinking Δ rotates the step toward steepest descent, a
    # different, guaranteed-descent direction. Drives to a true root (‖R‖→0) or, if
    # none exists at this resolution, to the nearest stationary point of ‖R‖ (Jᵀr≈0).
    if dogleg
        Δ = T(tr_radius0)                       # <0 ⇒ auto-init from the first Newton step
        η = T(tr_eta)
        f = (rnorm^2) / 2
        for k in 1:maxit
            done(rnorm) && return NewtonResult{T}(u, true, k - 1, rnorm, history)
            rf = R[free]
            # Free-DOF linear operators at this iterate. Assembled path (`linop === nothing`):
            # factor `Jff = J[free,free]` once and back the applies/solve with it (bit-identical to
            # before). Matrix-free path: `linop(u)` supplies `applyJ` (Jff·x), `applyJt` (Jffᵀ·x),
            # and `newton_solve` (matrix-free GMRES) — no assembled matrix.
            local aJ, aJt, nsolve
            if linop === nothing
                J = jacobian(u)
                Jff = J[free, free]
                aJ = x -> Jff * x
                aJt = x -> transpose(Jff) * x
                nsolve = rhs -> (precond_solve === nothing ? (lu(Jff) \ rhs) : precond_solve(Jff, rhs))
            else
                lo = linop(u)
                aJ = lo.applyJ; aJt = lo.applyJt; nsolve = lo.newton_solve
            end
            # Newton step δN = -Jff⁻¹ rf (direct LU / ILU-GMRES / matrix-free GMRES).
            δN = nsolve(-rf)
            nN = norm(δN)
            g = aJt(rf)                         # ∇f on free DOFs = Jᵀr
            Jg = aJ(g)
            gJg = dot(Jg, Jg)
            δC = gJg > 0 ? (-(dot(g, g) / gJg)) * g : zero(g)
            nC = norm(δC)
            Δ < 0 && (Δ = max(nN, T(tr_min)))   # first iterate: trust the Newton step
            δfull = zeros(T, ndofs)
            accepted = false
            for _ in 1:tr_maxshrink
                δ = _dogleg_step(δN, nN, δC, nC, Δ)
                fill!(δfull, zero(T))
                @inbounds for (i, gdof) in enumerate(free)
                    δfull[gdof] = δ[i]
                end
                unew = u + δfull
                ρ = -one(T)
                local Rnew, rnew
                if ok(unew)
                    Rnew = residual(unew)
                    rnew = rn(Rnew)
                    mδ = (norm(rf + aJ(δ))^2) / 2       # merit model at the trial step
                    pred = f - mδ
                    ared = f - (rnew^2) / 2
                    ρ = pred > 0 ? ared / pred : -one(T)
                end
                if ρ > η
                    u = unew
                    R = Rnew
                    rnorm = rnew
                    f = (rnorm^2) / 2
                    (ρ > T(3) / 4 && norm(δ) > T(99) / 100 * Δ) && (Δ = min(2Δ, T(tr_radiusmax)))
                    accepted = true
                    break
                end
                Δ /= 4                          # reject: shrink trust radius, re-pick (no refactor)
                Δ < tr_min && break
            end
            if !accepted
                verbose && @info "dogleg: trust radius collapsed; stop" k rnorm Δ
                break
            end
            push!(history, rnorm)
            verbose && @info "dogleg: step" k Δ rnorm
            verbose && flush(stderr)
            if stalled()
                verbose && @info "dogleg: stalled at the residual floor; stop" k rnorm stall_steps stall_factor
                break
            end
        end
        return NewtonResult{T}(u, done(rnorm), length(history) - 1, rnorm, history)
    end

    for k in 1:maxit
        done(rnorm) && return NewtonResult{T}(u, true, k - 1, rnorm, history)
        KJ = jacobian(u)
        δu = _lin(KJ, -R)
        α = one(T)
        unew = u + α * δu
        Rnew = ok(unew) ? residual(unew) : R
        rnew = ok(unew) ? rn(Rnew) : T(Inf)
        while (!ok(unew) || rnew ≥ rnorm) && α > T(αmin)
            α /= 2
            unew = u + α * δu
            if ok(unew)
                Rnew = residual(unew)
                rnew = rn(Rnew)
            else
                rnew = T(Inf)
            end
        end
        if rnew ≥ rnorm                          # stagnated: cannot reduce residual further
            verbose && @info "newton: stagnated at floor" k rnorm
            break
        end
        # Relative-stagnation stop (opt-in, `rstag > 0`): once a step reduces the
        # residual by less than `rstag` (relative), we are at the numerical floor
        # — e.g. the LU/conditioning limit of a Robin boundary term, where the
        # solution is already at truncation but the residual no longer falls to the
        # absolute `tol`. Accept the step and finish as converged.
        floored = rstag > 0 && rnew ≥ (one(T) - T(rstag)) * rnorm
        u, R, rnorm = unew, Rnew, rnew
        push!(history, rnorm)
        verbose && @info "newton: step" k α rnorm
        if floored
            verbose && @info "newton: numerical floor (relative stagnation)" k rnorm
            return NewtonResult{T}(u, true, length(history) - 1, rnorm, history)
        end
        if stalled()
            verbose && @info "newton: stalled at the residual floor; stop" k rnorm stall_steps stall_factor
            return NewtonResult{T}(u, done(rnorm), length(history) - 1, rnorm, history)
        end
    end
    return NewtonResult{T}(u, done(rnorm), maxit, rnorm, history)
end
