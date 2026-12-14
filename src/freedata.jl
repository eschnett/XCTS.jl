# Superposed Kerr-Schild (SKS) free data and the XCTS conformal fields, ported from
# the validated SolveConstraints implementation (SpacetimeMetrics-only; no Gridap).
#
# `SuperposedKerrSchild <: SpacetimeMetrics.AbstractMetric`: defining only `metric`
# inherits `dmetric`, `adm_decompose`, `ExtrinsicCurvature`, `SpatialRicciScalar`,
# and the horizon/spin diagnostics. The 4-metric superposes each hole's deviation
# from flat space with a Gaussian attenuation:
#     g(x) = η + Σₐ wₐ(x)·(gₐ(x) − η),   wₐ(x) = exp(−|x⃗ − cₐ|²/ℓₐ²)
# `width = Inf` ⇒ wₐ ≡ 1, so a single hole reproduces bare Kerr-Schild exactly.
#
# All field callables take the physical 3-position `xs::AbstractVector` (lifted to
# the t=0 slice via `_slice_point`). These are PURE and allocation-light, so they
# are safe to call inside HexCGSEM's threaded assembly chunks.

using SpacetimeMetrics
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: det, tr, inv, dot
using ForwardDiff: ForwardDiff

"""
    SuperposedKerrSchild(components, centers, widths; velocities = zeros)

Low-level constructor. `components` is a vector of `SpacetimeMetrics.AbstractMetric`
(each typically a boosted/translated `KerrSchild`), `centers` their spatial centres
(3-vectors), `widths` their Gaussian attenuation widths (`Inf` disables attenuation).
`velocities` are the holes' physical 3-velocities (default 0): the components must already
move at them, since they are not applied here; they only tell the excision boundary
conditions of `solve_xcts` how each hole moves.
"""
struct SuperposedKerrSchild{C <: Tuple} <: SpacetimeMetrics.AbstractMetric
    components :: C      # Tuple of AbstractMetric — concrete element types ⇒ type-stable, allocation-free eval
    centers    :: Vector{SVector{3, Float64}}
    widths     :: Vector{Float64}
    velocities :: Vector{SVector{3, Float64}}   # each hole's physical velocity (for the excision BCs)
end

function SuperposedKerrSchild(components, centers, widths; velocities = nothing)
    n = length(components)
    (length(centers) == n && length(widths) == n) ||
        throw(ArgumentError("components, centers, widths must have equal length"))
    vs = velocities === nothing ? fill(zero(SVector{3, Float64}), n) :
         [SVector{3, Float64}(v[1], v[2], v[3]) for v in velocities]
    length(vs) == n || throw(ArgumentError("velocities must have one entry per component"))
    comps = Tuple(components)
    return SuperposedKerrSchild{typeof(comps)}(comps, [SVector{3, Float64}(c) for c in centers],
                                               collect(Float64, widths), vs)
end

# A single Kerr-Schild hole with spin of arbitrary magnitude AND direction. `spin`
# is either a scalar Kerr parameter along +ẑ (`KerrSchild(M, a)`, back-compatible,
# sign gives the ±ẑ orientation) or a 3-vector a⃗: then build `KerrSchild(M, |a⃗|)`
# (spin along +ẑ) and `rotate` ẑ → â = a⃗/|a⃗|. `SpacetimeMetrics.rotate(ψ,θ,φ)` uses
# the ZYZ convention `R = R_z(ψ)R_y(θ)R_z(φ)`, for which `R ẑ = (sinθ cosψ, sinθ sinψ,
# cosθ)`, so `ψ = atan(â_y, â_x)`, `θ = acos(â_z)`, `φ = 0` sends ẑ → â.
_spinned_kerrschild(M, spin::Real) = KerrSchild(float(M), float(spin))
function _spinned_kerrschild(M, spin)
    s = SVector{3, Float64}(spin[1], spin[2], spin[3])
    a = sqrt(sum(abs2, s))
    ks = KerrSchild(float(M), a)
    a == 0 && return ks
    â = s / a
    (â[1] == 0 && â[2] == 0 && â[3] > 0) && return ks       # already aligned with +ẑ
    return rotate(ks, atan(â[2], â[1]), acos(clamp(â[3], -1.0, 1.0)), 0.0)
end

"""
    SuperposedKerrSchild(holes)

Convenience constructor. `holes` is a vector of `NamedTuple`s with fields
`mass` (required), `spin` (default 0; either a scalar Kerr parameter along +z with
`|spin| < mass`, or a 3-vector `a⃗` with `|a⃗| < mass` for spin of arbitrary direction),
`velocity` (the hole's physical 3-velocity, `|v| < 1`, default 0), `position` (spatial
centre, default 0), and `width` (attenuation width, default `Inf`). Each hole becomes
`translate(boost(rotate(KerrSchild(mass, |spin|), …), −velocity), position)` — the spin is
oriented first (in the rest frame), then the hole is set in motion, then translated into
place. Note `SpacetimeMetrics.boost(m, v)` boosts the *frame* by `v` (a hole at rest then
moves at `−v`); we boost by `−velocity` so that `velocity` is the hole's physical velocity
and the resulting `P_ADM ≈ +γ·mass·velocity` (so equal-and-opposite velocities give net
`P_ADM ≈ 0`).
"""
function SuperposedKerrSchild(holes::AbstractVector{<:NamedTuple})
    comps = SpacetimeMetrics.AbstractMetric[]
    centers = SVector{3, Float64}[]
    widths = Float64[]
    velocities = SVector{3, Float64}[]
    for h in holes
        comp = _spinned_kerrschild(h.mass, get(h, :spin, 0.0))
        vel = SVector{3, Float64}(get(h, :velocity, (0.0, 0.0, 0.0)))
        pos = SVector{3, Float64}(get(h, :position, (0.0, 0.0, 0.0)))
        any(!iszero, vel) && (comp = boost(comp, -vel))   # physical velocity = +vel ⇒ frame boost by −vel
        any(!iszero, pos) && (comp = translate(comp, SVector(0.0, pos[1], pos[2], pos[3])))
        push!(comps, comp)
        push!(centers, pos)
        push!(widths, float(get(h, :width, Inf)))
        push!(velocities, vel)
    end
    return SuperposedKerrSchild(comps, centers, widths; velocities)
end

# Superpose the 3+1 ADM variables (NOT the 4-metric): each hole contributes its
# deviation from flat space — `α-1`, `β^i`, `γ_ij-δ_ij` — attenuated by `wₐ`, and a
# valid 4-metric is reassembled from the result. This keeps the spatial metric
# positive-definite (`γₐ-δ` is PSD for Kerr-Schild) and the lapse real
# (`α² = α_superposed² ≥ 0`) by construction, unlike superposing `g_μν` directly
# (where the `g_tt` term and the `g_ti` cross-terms can drive the reconstructed
# `α² = -g_tt + βⁱβᵢ` negative — which breaks signature for close holes).
# Type-stable recursion over the heterogeneous component tuple.
@inline _superpose31(::Tuple{}, centers, widths, i, xs, x, γ, βup, α) = (γ, βup, α)
@inline function _superpose31(comps::Tuple, centers, widths, i, xs, x, γ, βup, α)
    h = first(comps)
    r2 = sum(abs2, xs - centers[i])
    w = exp(-r2 / widths[i]^2)                  # width = Inf ⇒ w = 1
    αa, βa, γa = SpacetimeMetrics.adm_decompose(h, x)   # single-hole 3+1 (always valid for KS)
    return _superpose31(Base.tail(comps), centers, widths, i + 1, xs, x,
                        γ + w * (γa - one(γa)), βup + w * βa, α + w * (αa - one(α)))
end

function SpacetimeMetrics.metric(m::SuperposedKerrSchild, x::AbstractVector)
    T = eltype(x)
    xs = SVector(x[2], x[3], x[4])
    γ, βup, α = _superpose31(m.components, m.centers, m.widths, 1, xs, x,
                             one(SMatrix{3, 3, T}), zero(SVector{3, T}), one(T))
    # Reassemble the 4-metric (signature −+++): g_ij = γ_ij, g_0i = β_i = γ_ij β^j,
    # g_00 = −α² + β^i β_i. `adm_decompose` of this returns exactly (α, β, γ).
    βl = γ * βup
    g00 = -α^2 + dot(βup, βl)
    return SMatrix{4, 4, T}(g00, βl[1], βl[2], βl[3],
                            βl[1], γ[1, 1], γ[2, 1], γ[3, 1],
                            βl[2], γ[1, 2], γ[2, 2], γ[3, 2],
                            βl[3], γ[1, 3], γ[2, 3], γ[3, 3])
end

# ---- 3+1 fields on the t=0 slice (work for any AbstractMetric) ----

@inline _slice_point(xs::AbstractVector) = SVector(zero(eltype(xs)), xs[1], xs[2], xs[3])

"Spatial metric γ_ij on the t=0 slice."
spatial_metric(m::SpacetimeMetrics.AbstractMetric, xs) =
    SpacetimeMetrics.adm_decompose(m, _slice_point(xs))[3]

"Extrinsic curvature K_ij on the t=0 slice."
extrinsic_curvature(m::SpacetimeMetrics.AbstractMetric, xs) =
    SpacetimeMetrics.ExtrinsicCurvature(m, _slice_point(xs))

"Mean curvature K = γ^{ij} K_ij."
function mean_curvature(m::SpacetimeMetrics.AbstractMetric, xs)
    γ = spatial_metric(m, xs)
    K = extrinsic_curvature(m, xs)
    return tr(inv(γ) * K)
end

"Lapse α on the t=0 slice."
lapse(m::SpacetimeMetrics.AbstractMetric, xs) = SpacetimeMetrics.adm_decompose(m, _slice_point(xs))[1]

"Shift β^i (an `SVector{3}`) on the t=0 slice."
function shift(m::SpacetimeMetrics.AbstractMetric, xs)
    β = SpacetimeMetrics.adm_decompose(m, _slice_point(xs))[2]
    return SVector{3}(β[1], β[2], β[3])
end

# ---- SpEC-style conformal-data superposition (Lovelace–Owen–Pfeiffer–Chu 2008) ----
#
# Same conformal metric γ̃ as `SuperposedKerrSchild` — both superpose the spatial metric
# (their Eq. 45) — but the mean curvature is the DIRECT superposition `K = Σₐ wₐ Kₐ`
# (their Eq. 46) rather than the trace of the reassembled 4-metric's extrinsic curvature.
# The two agree for a single hole and diverge only for overlapping holes; keeping K
# consistent with the conformal data avoids the asymptotic-mass deficit (Penrose
# violation) that the 3+1-ADM reassembly produces under attenuation. Thin wrapper:
# `metric` (hence spatial_metric, conformal_metric, conformal_factor, shift, lapse, and
# the excision BC/seed) delegates to the base; only `mean_curvature` is overridden, and
# ∇K, Γ̃, R̃, W̃ and all diagnostics follow automatically.
struct SuperposedKerrSchildSpEC{S <: SuperposedKerrSchild} <: SpacetimeMetrics.AbstractMetric
    base :: S
end

"Convenience constructor: `holes` as in [`SuperposedKerrSchild`](@ref)."
SuperposedKerrSchildSpEC(holes::AbstractVector{<:NamedTuple}) = SuperposedKerrSchildSpEC(SuperposedKerrSchild(holes))

SpacetimeMetrics.metric(m::SuperposedKerrSchildSpEC, x::AbstractVector) = SpacetimeMetrics.metric(m.base, x)

# Σₐ wₐ Kₐ with Kₐ = tr(γₐ⁻¹ Kₐ_ij) the isolated hole's mean curvature, wₐ = exp(−|x−cₐ|²/ℓₐ²).
# Type-stable recursion over the heterogeneous component tuple (mirrors `_superpose31`).
@inline _superpose_K(::Tuple{}, centers, widths, i, xs, x, K) = K
@inline function _superpose_K(comps::Tuple, centers, widths, i, xs, x, K)
    h = first(comps)
    w = exp(-sum(abs2, xs - centers[i]) / widths[i]^2)              # width = Inf ⇒ w = 1
    γa = SpacetimeMetrics.adm_decompose(h, x)[3]
    Ka = tr(inv(γa) * SpacetimeMetrics.ExtrinsicCurvature(h, x))
    return _superpose_K(Base.tail(comps), centers, widths, i + 1, xs, x, K + w * Ka)
end

"SpEC mean curvature `K = Σₐ wₐ Kₐ` (direct superposition of each hole's mean curvature)."
function mean_curvature(m::SuperposedKerrSchildSpEC, xs)
    T = eltype(xs)
    xs3 = SVector{3, T}(xs[1], xs[2], xs[3])
    b = m.base
    return _superpose_K(b.components, b.centers, b.widths, 1, xs3, _slice_point(xs3), zero(T))
end

function mean_curvature_time_derivative(m::SuperposedKerrSchildSpEC, xs)
    xs3 = SVector{3, Float64}(xs[1], xs[2], xs[3])
    b = m.base
    return ForwardDiff.derivative(t -> _superpose_K(b.components, b.centers, b.widths, 1, xs3,
                                                    SVector(t, xs3[1], xs3[2], xs3[3]), zero(t)), 0.0)
end

"""
    adm_fields(m, xs) -> (; γ, ∂γ, K)

The data needed to build an `ApparentHorizonFinder.ADMVars`: spatial metric `γ`,
its spatial derivatives `∂γ[i,j,k] = ∂_k γ_ij`, and extrinsic curvature `K`, all
on the t=0 slice as StaticArrays.
"""
function adm_fields(m::SpacetimeMetrics.AbstractMetric, xs)
    p = _slice_point(xs)
    g, ∂g = SpacetimeMetrics.dmetric(m, p)
    K = SpacetimeMetrics.ExtrinsicCurvature(m, p)
    γ = SMatrix{3, 3}(g[i, j] for i in 2:4, j in 2:4)
    ∂γ = SArray{Tuple{3, 3, 3}}(∂g[i, j, k] for i in 2:4, j in 2:4, k in 2:4)
    return (; γ = γ, ∂γ = ∂γ, K = K)
end

# ---- XCTS conformal free-data fields (functions of the physical 3-position xs) ----

# A 4-metric diag(−1, γ̃) carrying the determinant-normalised conformal 3-metric of
# `inner`, so `SpacetimeMetrics.SpatialRicciScalar` of it yields the conformal Ricci R̃.
struct ConformalSlice{M <: SpacetimeMetrics.AbstractMetric} <: SpacetimeMetrics.AbstractMetric
    inner :: M
end
function SpacetimeMetrics.metric(c::ConformalSlice, x::AbstractVector)
    g = SpacetimeMetrics.metric(c.inner, x)
    γ = SMatrix{3, 3}(g[i + 1, j + 1] for i in 1:3, j in 1:3)
    γt = γ / det(γ)^(1 // 3)
    T = eltype(γt)
    o, z = one(T), zero(T)
    return SMatrix{4, 4, T}(-o, z, z, z, z, γt[1, 1], γt[2, 1], γt[3, 1], z, γt[1, 2], γt[2, 2], γt[3, 2],
                            z, γt[1, 3], γt[2, 3], γt[3, 3])
end

"`conformal_factor(m, xs)` — `ψ_exact = (det γ)^{1/12}` of the background data `m`."
conformal_factor(m::SpacetimeMetrics.AbstractMetric, xs) = det(spatial_metric(m, xs))^(1 / 12)

"`inverse_conformal_metric(m, xs)` — `γ̃^{ij} = (det γ)^{1/3} γ^{ij}` (an `SMatrix{3,3}`)."
function inverse_conformal_metric(m::SpacetimeMetrics.AbstractMetric, xs)
    γ = spatial_metric(m, xs)
    return det(γ)^(1 / 3) * inv(γ)
end

"`conformal_metric(m, xs)` — `γ̃_{ij} = (det γ)^{-1/3} γ_{ij}` (det γ̃ = 1), an `SMatrix{3,3}`."
function conformal_metric(m::SpacetimeMetrics.AbstractMetric, xs)
    γ = spatial_metric(m, xs)
    return γ / det(γ)^(1 // 3)
end

"""
    conformal_time_derivative(m, xs) -> SMatrix{3,3}

`ũ^{ij}`: the free data's `ũ_{ij} = ∂_t γ̃_{ij}` at `t = 0`, with both indices raised by
`γ̃^{ij}`. Traceless (`det γ̃ = 1`; the trace left by roundoff is removed). It enters the
XCTS conformal traceless extrinsic curvature as `Ã^{ij} = (ψ⁷/2Q)[(L̃β)^{ij} − ũ^{ij}]`.
Zero for a metric that is static in these coordinates (a hole at rest); a boosted hole
moves, so its `γ̃` changes in time and only with `ũ` are its data an exact solution.
"""
function conformal_time_derivative(m::SpacetimeMetrics.AbstractMetric, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    γ̃t(t) = (γ = SpacetimeMetrics.adm_decompose(m, SVector(t, x[1], x[2], x[3]))[3]; γ / det(γ)^(1 // 3))
    dγ̃ = ForwardDiff.derivative(γ̃t, 0.0)
    γ̃d = conformal_metric(m, x)
    γ̃u = inverse_conformal_metric(m, x)
    dγ̃ = dγ̃ - (tr(γ̃u * dγ̃) / 3) * γ̃d
    return γ̃u * dγ̃ * γ̃u
end

"""
    mean_curvature_time_derivative(m, xs) -> Real

`∂_t K` of the free data at `t = 0`: the time derivative of [`mean_curvature`](@ref) along
the free data's own spacetime (for `SuperposedKerrSchildSpEC`, of the direct superposition
`Σₐ wₐ Kₐ`, each hole's `Kₐ` moving with it and the attenuations `wₐ` fixed, as for `ũ`). It
enters the extended system's lapse equation, which otherwise imposes `∂_t K = 0`. Zero for
a hole at rest; a boosted hole has `∂_t K = −V·∇K`.
"""
function mean_curvature_time_derivative(m::SpacetimeMetrics.AbstractMetric, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    function Kt(t)
        p = SVector(t, x[1], x[2], x[3])
        γ = SpacetimeMetrics.adm_decompose(m, p)[3]
        return tr(inv(γ) * SpacetimeMetrics.ExtrinsicCurvature(m, p))
    end
    return ForwardDiff.derivative(Kt, 0.0)
end

"""
    conformal_christoffel(m, xs) -> SArray{Tuple{3,3,3}}

The conformal Christoffel symbols `Γ̃^k_{ij} = ½ γ̃^{kl}(∂_i γ̃_{lj} + ∂_j γ̃_{li} − ∂_l γ̃_{ij})`
of the determinant-normalised conformal metric γ̃, indexed `Γ[k,i,j] = Γ̃^k_{ij}`.
The metric derivatives `∂_k γ̃_{ij}` come from `ForwardDiff` of `conformal_metric`
(the flattened 9-vector is column-major, `∂γ[i + 3(j-1), k] = ∂_k γ̃_{ij}`).
"""
function conformal_christoffel(m::SpacetimeMetrics.AbstractMetric, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    J = ForwardDiff.jacobian(y -> SVector{9}(conformal_metric(m, y)), x)   # ∂_k γ̃_{ij} (flat ij, col-major)
    γu = inverse_conformal_metric(m, x)
    ∂(i, j, k) = J[i + 3 * (j - 1), k]
    return SArray{Tuple{3, 3, 3}}(0.5 * sum(γu[k, l] * (∂(l, i, j) + ∂(l, j, i) - ∂(i, j, l)) for l in 1:3)
                                  for k in 1:3, i in 1:3, j in 1:3)
end

"`conformal_ricci_scalar(m, xs)` — `R̃`, the Ricci scalar of the conformal metric γ̃."
conformal_ricci_scalar(m::SpacetimeMetrics.AbstractMetric, xs) =
    SpacetimeMetrics.SpatialRicciScalar(ConformalSlice(m), _slice_point(xs))

"`conformal_AA(m, xs)` — `W = Ã_ij Ã^ij = det(γ)·A_ij A^ij`, the conformal traceless-extrinsic-curvature scalar."
function conformal_AA(m::SpacetimeMetrics.AbstractMetric, xs)
    γ = spatial_metric(m, xs)
    γu = inv(γ)
    K = extrinsic_curvature(m, xs)
    A = K - (tr(γu * K) / 3) * γ
    return det(γ) * sum(γu[i, k] * γu[j, l] * A[i, j] * A[k, l] for i in 1:3, j in 1:3, k in 1:3, l in 1:3)
end

# Conformal Laplacian of ψ_exact at xs: ∇̃²ψ = γ̃^{ij}∂_i∂_jψ + (∂_iγ̃^{ij})∂_jψ (det γ̃ = 1).
function _conformal_laplacian_psi(m::SpacetimeMetrics.AbstractMetric, xs)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    ψf(y) = conformal_factor(m, y)
    Hψ = ForwardDiff.hessian(ψf, x)
    gψ = ForwardDiff.gradient(ψf, x)
    γtu = inverse_conformal_metric(m, x)
    jac = ForwardDiff.jacobian(y -> SVector{9}(inverse_conformal_metric(m, y)), x)   # ∂_k γ̃^{ij} (flat ij, col-major)
    divγ = SVector{3}(sum(jac[i + 3 * (j - 1), i] for i in 1:3) for j in 1:3)         # ∂_i γ̃^{ij}
    return dot(γtu, Hψ) + dot(divγ, gψ)
end

"""
    conformal_hamiltonian_residual(m, xs) -> Real

The XCTS Hamiltonian residual `∇̃²ψ − ⅛R̃ψ − 1/12 K²ψ⁵ + ⅛Wψ⁻⁷` evaluated at the
analytic `ψ = ψ_exact` of the background `m`. For vacuum data this is `0` — a
free-data self-consistency check (and a constraint monitor).
"""
function conformal_hamiltonian_residual(m::SpacetimeMetrics.AbstractMetric, xs)
    ψ = conformal_factor(m, xs)
    R̃ = conformal_ricci_scalar(m, xs)
    K = mean_curvature(m, xs)
    W = conformal_AA(m, xs)
    return _conformal_laplacian_psi(m, xs) - (1 / 8) * R̃ * ψ - (1 / 12) * K^2 * ψ^5 + (1 / 8) * W * ψ^(-7)
end
