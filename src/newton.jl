# Newton iteration for a scalar variable-coefficient nonlinear elliptic problem on
# a HexCGSEM discretization. Solves the weak residual
#
#     R(u)[i] = ∫ A^{kl}(x) ∂_k u ∂_l φ_i  +  ∫ s(x, u(x)) φ_i  =  0 ,
#
# subject to Dirichlet data `u[d] = dirichlet[d]`. The stiffness coefficient
# `A = coef(x)` is iterate-independent, so the (variable-coefficient) stiffness
# matrix is assembled ONCE; only the reaction term changes between Newton steps.
#
# Because the nonlinearity `s` is pointwise, the exact Jacobian is the fixed
# stiffness plus a reaction matrix whose coefficient is `∂s/∂u` at the current
# iterate. The Newton update solves the SPD-like reduced system with the
# conditioning-insensitive sparse Cholesky `solve_dirichlet`, imposing the
# HOMOGENEOUS Dirichlet condition `δu = 0` on the constrained DOFs (the iterate
# already carries the exact Dirichlet values).
#
# The core `_newton_core` is agnostic to HOW the residual and Jacobian are built —
# it takes closures. The `newton_solve` wrapper builds them from the (general,
# physics-coefficient-as-a-function-of-x) assembly; XCTS's `solve_hamiltonian`
# instead supplies closures backed by PRECOMPUTED free-data caches (so the
# expensive conformal Ricci/curvature is evaluated once, not every step).

using HexMeshes: Mesh
using HexCGSEM: DofHandler, TensorQuadrature, assemble_stiffness, assemble_nonlinear_load,
                assemble_nonlinear_reaction, solve_dirichlet
using LinearAlgebra: norm, dot, lu, transpose
using SparseArrays: SparseMatrixCSC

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
"""
function _newton_core(ndofs::Integer, dirichlet::Dict{Int, T}, residual, jacobian,
                      u0::AbstractVector{T}; tol::Real, rtol::Real = 1.0e-10, maxit::Integer,
                      posfloor::Union{Nothing, Real}, αmin::Real, verbose::Bool,
                      rstag::Real = 0, linsolve = nothing, admissible = nothing,
                      ptc_mass = nothing, ptc_dt0::Real = 1.0, ptc_dtmax::Real = 1.0e12,
                      ptc_maxreject::Integer = 50,
                      dogleg::Bool = false, tr_radius0::Real = -1.0, tr_radiusmax::Real = 1.0e6,
                      tr_min::Real = 1.0e-12, tr_maxshrink::Integer = 60, tr_eta::Real = 1.0e-4,
                      precond_solve = nothing) where {T}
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
    verbose && @info "newton: initial" rnorm

    # Pseudo-transient continuation (Ψtc, Kelley–Keyes SER-A): when `ptc_mass` (an
    # n×n SPD scaling, e.g. the block mass matrix) is supplied, take regularized steps
    #     (J(uᵏ) + (1/Δτₖ) ptc_mass) δ = −R(uᵏ),   uᵏ⁺¹ = uᵏ + δ ,
    # with the pseudo-time tied to the residual reduction so far,
    #     Δτₖ = Δτ₀ · ‖R₀‖/‖Rᵏ‖   (grows → pure Newton as ‖R‖ falls ⇒ quadratic tail).
    # Steps are accepted UNCONDITIONALLY (a transient residual increase is Ψtc's
    # escape mechanism — this is exactly what a backtracking line search forbids and
    # why it collapses on the strong-field XCTS binary, M8); only an INADMISSIBLE
    # step (ψ≤0 / Q≤0) or a catastrophic (>`rcap`×) blow-up is rejected, with Δτ
    # halved for the retry. The lowest-residual iterate seen is returned (Ψtc may
    # overshoot transiently before settling).
    if ptc_mass !== nothing
        dtmin = T(1.0e-10)
        rcap = T(10)
        ubest = copy(u)
        rbest = rnorm
        for k in 1:maxit
            done(rnorm) && break
            Δτ = clamp(T(ptc_dt0) * (rnorm0 / rnorm), dtmin, T(ptc_dtmax))
            J = jacobian(u)
            accepted = false
            unew = u
            Rnew = R
            rnew = T(Inf)
            for _ in 1:ptc_maxreject
                Jτ = J + (one(T) / Δτ) * ptc_mass
                δ = _lin(Jτ, -R)
                unew = u + δ
                if ok(unew)
                    Rnew = residual(unew)
                    rnew = rn(Rnew)
                    rnew ≤ rcap * rnorm && (accepted = true; break)
                end
                Δτ /= 2                              # inadmissible / blow-up: shrink, retry
            end
            if !accepted
                verbose && @info "ptc: no admissible step; stop" k rnorm Δτ
                break
            end
            u, R, rnorm = unew, Rnew, rnew
            push!(history, rnorm)
            if rnorm < rbest
                rbest = rnorm
                copyto!(ubest, u)
            end
            verbose && @info "ptc: step" k Δτ rnorm
        end
        return NewtonResult{T}(ubest, done(rbest), length(history) - 1, rbest, history)
    end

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
            J = jacobian(u)
            Jff = J[free, free]
            rf = R[free]
            # Newton step δN = -Jff⁻¹ rf: direct LU by default, or the injected
            # `precond_solve` (ILU-preconditioned GMRES) to avoid the O(N²) LU fill-in.
            δN = precond_solve === nothing ? (lu(Jff) \ (-rf)) : precond_solve(Jff, -rf)
            nN = norm(δN)
            g = transpose(Jff) * rf             # ∇f on free DOFs = Jᵀr
            Jg = Jff * g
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
                    mδ = (norm(rf + Jff * δ)^2) / 2     # merit model at the trial step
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
    end
    return NewtonResult{T}(u, done(rnorm), maxit, rnorm, history)
end

"""
    newton_solve(dof, mesh, tq, coef, source, dsource, dirichlet, u0;
                 tol = sqrt(eps(T)), maxit = 50, posfloor = nothing,
                 αmin = 1//1024, verbose = false) → NewtonResult

Newton-solve the variable-coefficient nonlinear elliptic problem (see file header),
building the residual/Jacobian from the general function-of-position assembly.

* `coef(x::SVector{D,T}) -> SMatrix{D,D,T}` — symmetric stiffness coefficient `A(x)`.
* `source(x::SVector{D,T}, u::T) -> T` — pointwise residual reaction `s(x,u)`.
* `dsource(x::SVector{D,T}, u::T) -> T` — its derivative `∂s/∂u`.
* `dirichlet::Dict{Int,T}` — constrained DOF values; `u0` must already carry them.
* `posfloor` — if not `nothing`, keep every DOF `> posfloor` (e.g. `0` for the ψ⁻⁷ term).

For an EXPENSIVE, iterate-independent `coef`/`source` (the XCTS free data), prefer a
cached residual/Jacobian via [`_newton_core`] — see `solve_hamiltonian`.
"""
function newton_solve(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                      coef, source, dsource, dirichlet::Dict{Int, T}, u0::AbstractVector{T};
                      tol::Real = sqrt(eps(T)), maxit::Integer = 50,
                      posfloor::Union{Nothing, Real} = nothing, αmin::Real = 1//1024,
                      verbose::Bool = false) where {D, T}
    K = assemble_stiffness(dof, mesh, tq; coef = coef)
    residual(u) = K * u + assemble_nonlinear_load(dof, mesh, tq, u, source)
    jacobian(u) = K + assemble_nonlinear_reaction(dof, mesh, tq, u, dsource)
    return _newton_core(dof.ndofs, dirichlet, residual, jacobian, u0;
                        tol = tol, maxit = maxit, posfloor = posfloor, αmin = αmin, verbose = verbose)
end
