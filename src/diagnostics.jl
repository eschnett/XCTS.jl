# Physical diagnostics for the constructed initial data: apparent-horizon location,
# horizon area, irreducible / Christodoulou mass, and the quasi-local (Korzyński)
# spin — computed through the `ApparentHorizonFinder` and `KorzynskiSpin` adapters
# off the same 3+1 fields (`adm_fields`, `spatial_metric`, `extrinsic_curvature`)
# the solver uses.
#
# These operate on a `SpacetimeMetrics.AbstractMetric` (the analytic background /
# free data). For a single VACUUM hole the solved conformal factor reproduces
# ψ_exact (validated to ~1e-11 in the M1 Hamiltonian solve), so the physical
# solution's horizon mass and spin equal these analytic values to that accuracy.
# (The total ADM mass at i⁰ — the interesting binding-energy observable — is a
# binary-system quantity and is added with the two-hole milestone.)

using SpacetimeMetrics
using ApparentHorizonFinder: ADMVars, find_horizon
using KorzynskiSpin: horizon_spin
using HexMeshes: Mesh, locate_point, element_point_and_jac, tensor_interp_grad
using HexCGSEM: DofHandler, ReferenceElement
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: inv, transpose
using ForwardDiff: ForwardDiff

# ---- Field providers for the horizon finder and the spin -------------------------
#
# ApparentHorizonFinder (≥ 2.1) and KorzynskiSpin (≥ 1.1) evaluate their fields on a whole
# surface in one call when the provider accepts an array of points
# (`Xs::AbstractArray{<:SVector{3}}`), and point by point otherwise; they decide with
# `applicable` on an empty `Matrix{SVector{3,Float64}}`. The providers here accept both: an
# array is evaluated over the threads (each point is independent, and the reconstruction
# of the solved data costs a point location, an interpolation and several dual passes of
# the free data), and a single point is evaluated on its own, which older versions of the
# two packages call.

# `f` at every point of `Xs`, spread over the threads; the result has the shape of `Xs`.
function _threaded_map(f, Xs::AbstractArray)
    isempty(Xs) && return map(f, Xs)
    I = eachindex(Xs)
    y1 = f(Xs[first(I)])
    Y = similar(Xs, typeof(y1))
    Y[first(I)] = y1
    rest = collect(Iterators.drop(I, 1))
    Threads.@threads for i in rest
        Y[i] = f(Xs[i])
    end
    return Y
end

# A provider of one field: `f(x)` at a point, or at every point of a surface.
struct _SurfaceField{F}
    f::F
end
(p::_SurfaceField)(x::AbstractVector{<:Real}) = p.f(x)
(p::_SurfaceField)(Xs::AbstractArray{<:SVector{3}}) = _threaded_map(p.f, Xs)

# The spin asks for the metric and the extrinsic curvature on the same surface in two
# consecutive calls; both come from one evaluation of `f(x) = (γ, K)`, kept for the last
# surface asked for.
mutable struct _SurfaceCache{F}
    const f::F
    X::Any
    Y::Any
end
_SurfaceCache(f) = _SurfaceCache(f, nothing, nothing)
function _evaluate!(c::_SurfaceCache, Xs::AbstractArray)
    if !(c.X !== nothing && size(c.X) == size(Xs) && c.X == Xs)
        c.Y = _threaded_map(c.f, Xs)
        c.X = copy(Xs)
    end
    return c.Y
end

# Component `k` of the cached evaluation, as a provider.
struct _SurfaceComponent{C <: _SurfaceCache}
    cache::C
    k::Int
end
(s::_SurfaceComponent)(x::AbstractVector{<:Real}) = s.cache.f(x)[s.k]
(s::_SurfaceComponent)(Xs::AbstractArray{<:SVector{3}}) = map(y -> y[s.k], _evaluate!(s.cache, Xs))

# The spin of the surface `hor` from `f(x) = (γ, K)`.
function _horizon_spin(hor, f)
    c = _SurfaceCache(f)
    return horizon_spin(hor, _SurfaceComponent(c, 1), _SurfaceComponent(c, 2))
end

"""
    apparent_horizon(m; origin = SVector(0.05, 0.0, 0.0), lmax = 16, r_guess = 2.0,
                     maxiters = 300, verbosity = 0) → horizon

Locate the apparent horizon of the metric `m` with Gundlach's fast-flow finder
(through the `adm_fields` adapter), starting from a sphere of radius `r_guess`
about `origin` with angular resolution `lmax`. Returns the `find_horizon` result
`(; success, iters, origin, hlm, area, H_norm, grid)`.
"""
function apparent_horizon(m::SpacetimeMetrics.AbstractMetric; origin = SVector(0.05, 0.0, 0.0),
                          lmax::Integer = 16, r_guess::Real = 2.0, maxiters::Integer = 300,
                          verbosity::Integer = 0)
    admvars = _SurfaceField(x -> (f = adm_fields(m, x); ADMVars(f.γ, f.∂γ, f.K)))
    return find_horizon(admvars, SVector{3, Float64}(origin), lmax, Float64(r_guess), 0.0, maxiters; verbosity)
end

"""
    horizon_quantities(m; kwargs...) → NamedTuple
    horizon_quantities(m, hor) → NamedTuple

Find the apparent horizon of `m` (or use a precomputed `hor`) and report its
physical quantities: convergence `success`, proper `area`, `irreducible_mass =
√(area/16π)`, quasi-local `spin` `J` (Korzyński), `christodoulou_mass =
√(M_irr² + J²/4M_irr²)`, and the `spin_axis`. For a single Kerr hole of mass `M`
and spin parameter `a`: `area = 8π M r₊` (`r₊ = M + √(M²−a²)`),
`christodoulou_mass = M`, `spin = M a`, `spin_axis = ẑ`.
"""
horizon_quantities(m::SpacetimeMetrics.AbstractMetric; kwargs...) = horizon_quantities(m, apparent_horizon(m; kwargs...))

# When the horizon finder did not converge there is no real horizon to measure.
# Return the failure shape WITHOUT running KorzynskiSpin's Ricci-flow uniformization
# on the (garbage) surface — on a non-horizon it iterates to step-size underflow
# (thousands of steps, ~30-60s) before throwing. Matches the success NamedTuple's
# fields and element types so the result is type-stable across both branches.
_no_horizon() = (; success = false, area = NaN, irreducible_mass = NaN, spin = NaN,
                 christodoulou_mass = NaN, spin_axis = SVector(NaN, NaN, NaN))

function horizon_quantities(m::SpacetimeMetrics.AbstractMetric, hor)
    hor.success || return _no_horizon()
    res = _horizon_spin(hor, x -> (spatial_metric(m, x), extrinsic_curvature(m, x)))
    Mirr = sqrt(res.area / (16π))
    J = res.J
    Mch = sqrt(Mirr^2 + J^2 / (4 * Mirr^2))
    return (; success = hor.success, area = res.area, irreducible_mass = Mirr, spin = J,
            christodoulou_mass = Mch, spin_axis = res.axis_embedding)
end

# ---- Diagnostics on the SOLVED data (not the analytic background) ----------------
#
# The horizon finder/spin need (γ, ∂γ, K) at arbitrary points. For the SOLVED coupled
# data `U` (field-major [ψ; β¹; β²; β³; Q]) these are reconstructed from the
# FE-evaluated solved fields and the analytic free data: γ_ij = ψ⁴ γ̃_ij,
# ∂_k γ_ij = 4ψ³(∂_kψ)γ̃_ij + ψ⁴ ∂_kγ̃_ij, and K_ij = ψ⁻² lower(Ã)_ij + (K/3)γ_ij with
# Ã^{ij} = (ψ⁷/2Q)[(L̃β)^{ij} − ũ^{ij}] — the SAME operators the coupled solve uses (`_Mcov`,
# `_Lf`, `_lower`). ψ, ∇ψ, β, ∂β, Q come from `tensor_interp_grad` at the located
# element/reference point; the conformal free data (γ̃, Γ̃, K, ∂γ̃) from the background.
# Points outside the (excised) domain fall back to the background — benign for a
# horizon that lies in the domain interior (excision strictly inside it).

"""
    solved_spacetime(m, U, dof, mesh, refel, x) → NamedTuple

The 3+1 fields of the SOLVED data `U` at the point `x`, with the spatial gradients a
4-metric's spatial derivatives need: `α` and `dα` (`dα[k] = ∂_kα`), `β` (contravariant)
and `dβ` (`dβ[i,k] = ∂_kβ^i`), `γ`, `∂γ` (`∂γ[i,j,k] = ∂_kγ_ij`) and `K` (`K_ij`). The
lapse is `α = Q/ψ`; γ and K as [`_solved_geometry`](@ref) reconstructs them, from the
FE-evaluated ψ, β, Q and the analytic free data. A point outside the domain (inside an
excised sphere) reads the free data, with their gradients by ForwardDiff. This is what
a host tool needs to put the data onto another code's grid: the 4-metric and its
spatial derivatives at any point, from the spectral basis.
"""
function solved_spacetime(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                          mesh::Mesh{3}, refel::ReferenceElement, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    e, ξ = locate_point(mesh, x)
    if e == 0
        f = adm_fields(m, x)                          # outside the domain: background
        α = lapse(m, x)
        dα = ForwardDiff.gradient(y -> lapse(m, y), x)
        β = SVector{3, Float64}(shift(m, x))
        dβ = SMatrix{3, 3, Float64}(ForwardDiff.jacobian(y -> SVector{3}(shift(m, y)), x))
        return (; α, dα = SVector{3, Float64}(dα), β, dβ, γ = f.γ, ∂γ = f.∂γ, K = f.K)
    end
    N = refel.p + 1
    ndofs = dof.ndofs
    nl = dof.nlocal
    _, J = element_point_and_jac(mesh, e, ξ)
    JiT = transpose(inv(J))
    ue = Array{Float64, 3}(undef, N, N, N)
    function fg(fld)
        @inbounds for nd in 1:nl
            ue[nd] = U[(fld - 1) * ndofs + dof.local2global[nd, e]]
        end
        val, gref = tensor_interp_grad(ue, ξ[1], ξ[2], ξ[3], refel.nodes)
        return val, JiT * gref                        # physical gradient
    end
    ψ, ∇ψ = fg(1)
    b1, gb1 = fg(2); b2, gb2 = fg(3); b3, gb3 = fg(4)
    Q, ∇Q = fg(5)
    dβ = SMatrix{3, 3, Float64}(gb1[1], gb2[1], gb3[1], gb1[2], gb2[2], gb3[2], gb1[3], gb2[3], gb3[3])  # dβ[i,k]=∂_kβ^i
    γ̃d = conformal_metric(m, x)
    γ̃u = inverse_conformal_metric(m, x)
    Γ̃ = conformal_christoffel(m, x)
    K = mean_curvature(m, x)
    ∂γ̃ = ForwardDiff.jacobian(y -> SVector{9}(conformal_metric(m, y)), x)   # ∂_kγ̃_ij (flat ij, col-major)
    γ = ψ^4 * γ̃d
    ∂γ = SArray{Tuple{3, 3, 3}}(4 * ψ^3 * ∇ψ[k] * γ̃d[i, j] + ψ^4 * ∂γ̃[i + 3 * (j - 1), k]
                                for i in 1:3, j in 1:3, k in 1:3)
    Ãup = (ψ^7 / (2 * Q)) * (_Lf(_Mcov(dβ, Γ̃, b1, b2, b3), γ̃u) - conformal_time_derivative(m, x))
    Kij = ψ^(-2) * _lower(Ãup, γ̃d) + (K / 3) * γ
    α = Q / ψ
    dα = SVector{3, Float64}((∇Q[k] - α * ∇ψ[k]) / ψ for k in 1:3)
    return (; α, dα, β = SVector{3, Float64}(b1, b2, b3), dβ, γ, ∂γ, K = Kij)
end

function _solved_geometry(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                          mesh::Mesh{3}, refel::ReferenceElement, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    e, _ = locate_point(mesh, x)
    if e == 0
        f = adm_fields(m, x)                          # outside the domain: background
        return (f.γ, f.∂γ, f.K)
    end
    f = solved_spacetime(m, U, dof, mesh, refel, x)
    return (f.γ, f.∂γ, f.K)
end

"""
    apparent_horizon(m, U, dof, mesh, refel; origin, lmax, r_guess, maxiters, verbosity) → horizon

Locate the apparent horizon of the SOLVED coupled data `U` (from [`solve_xcts`]) on
`mesh` at degree `refel.p`, reconstructing (γ, ∂γ, K) from the solved fields and the
free data of background `m` (see [`_solved_geometry`](@ref)). The excision should lie
strictly inside the horizon so the finder samples within the domain.
"""
function apparent_horizon(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                          mesh::Mesh{3}, refel::ReferenceElement; origin = SVector(0.05, 0.0, 0.0),
                          lmax::Integer = 16, r_guess::Real = 2.0, maxiters::Integer = 300, verbosity::Integer = 0)
    admvars = _SurfaceField(x -> (g = _solved_geometry(m, U, dof, mesh, refel, x); ADMVars(g[1], g[2], g[3])))
    return find_horizon(admvars, SVector{3, Float64}(origin), lmax, Float64(r_guess), 0.0, maxiters; verbosity)
end

"""
    horizon_quantities(m, U, dof, mesh, refel; kwargs...) → NamedTuple

Horizon area / irreducible & Christodoulou mass / Korzyński spin of the SOLVED data
`U`, via the solved-data apparent horizon and reconstructed (γ, K).
"""
horizon_quantities(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                   mesh::Mesh{3}, refel::ReferenceElement; kwargs...) =
    horizon_quantities(m, apparent_horizon(m, U, dof, mesh, refel; kwargs...), U, dof, mesh, refel)

"""
    horizon_quantities(m, hor, U, dof, mesh, refel) → NamedTuple

As above, but reusing an already-located solved-data apparent horizon `hor` (from
[`apparent_horizon(m, U, …)`](@ref)) instead of re-running the finder. Locating the horizon is
the expensive part, so pass `hor` when you already have it (e.g. computed it to report `H_norm`).
"""
function horizon_quantities(m::SpacetimeMetrics.AbstractMetric, hor, U::AbstractVector,
                            dof::DofHandler{3}, mesh::Mesh{3}, refel::ReferenceElement)
    hor.success || return _no_horizon()
    res = _horizon_spin(hor, x -> (g = _solved_geometry(m, U, dof, mesh, refel, x); (g[1], g[3])))
    Mirr = sqrt(res.area / (16π))
    J = res.J
    Mch = sqrt(Mirr^2 + J^2 / (4 * Mirr^2))
    return (; success = hor.success, area = res.area, irreducible_mass = Mirr, spin = J,
            christodoulou_mass = Mch, spin_axis = res.axis_embedding)
end
