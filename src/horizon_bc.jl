# Apparent-horizon (Cook–Pfeiffer θ=0) excision boundary condition for ψ.
#
# The marginally-outer-trapped-surface condition Θ = 0 on the excision sphere
# becomes a nonlinear Robin (natural) condition on the conformal factor
# (Cook & Pfeiffer 2004, gr-qc/0407078, Eq. 48):
#
#     s̃ᵏ ∇̃ₖ ln ψ = −¼ ( h̃ⁱʲ ∇̃ᵢ s̃ⱼ − ψ² J ) ,
#
# with s̃ⁱ the γ̃-unit outward (toward-i⁰) normal, h̃ⁱʲ = γ̃ⁱʲ − s̃ⁱs̃ʲ the conformal
# surface projector, H̃ ≔ h̃ⁱʲ ∇̃ᵢ s̃ⱼ = ∇̃ᵢ s̃ⁱ the conformal mean curvature, and
# J = hⁱʲ Kᵢⱼ = ψ⁻⁴ J̃ with J̃ ≔ h̃ⁱʲ Kᵢⱼ (conformal projector, physical K). Hence
# ψ² J = ψ⁻² J̃, and multiplying the condition by ψ gives the explicit-ψ form
#
#     s̃ᵏ ∂ₖψ = −¼ H̃ ψ + ¼ J̃ ψ⁻¹ .
#
# Discretization. det γ̃ = 1 (the conformal metric is determinant-normalised), so
# ∇̃ᵢ s̃ⁱ = ∂ᵢ s̃ⁱ — H̃ is the plain coordinate divergence of the unit-normal FIELD
# s̃ⁱ(x) = γ̃ⁱʲ ∂ⱼF / N of the sphere level set F = |x − c|, evaluated by ForwardDiff.
# Integrating the conformal Laplacian by parts puts the natural flux γ̃ⁱʲ ∂ⱼψ n̂ᵢ on
# the boundary, where n̂ is the DOMAIN-outward coordinate unit normal. Writing the
# toward-i⁰ direction as ŝ = +r̂ and σ = sign(n̂·r̂) (= −1 on the inner excision
# face), the residual gains  ∮ addker(ψ) v dS  with
#
#     addker(ψ) = A ψ + B ψ⁻¹ ,
#     A = ¼ σ √(γ̃ⁿⁿ) H̃ ,   B = −¼ σ √(γ̃ⁿⁿ) J̃ ,   √(γ̃ⁿⁿ) = √(γ̃ⁱʲ n̂ᵢ n̂ⱼ) .
#
# (addker = −(natural flux); at the solution the actual flux γ̃ⁱʲ∂ⱼψ n̂ᵢ = −addker,
# i.e. Eq. 48 holds.) The (A, B) coefficients are ψ-independent here (background K)
# and precomputed once into a `HexCGSEM.BoundaryQuadCache`.

using SpacetimeMetrics
using HexCGSEM: BoundaryQuadCache, boundary_quad_cache, assemble_boundary_load,
                assemble_boundary_reaction
using StaticArrays: SVector, SMatrix
using LinearAlgebra: dot, norm, tr, transpose
using ForwardDiff: ForwardDiff

# γ̃-unit normal of the sphere |x−c| = const, in the outward (+r̂, toward i⁰)
# orientation, as a field on space. Its coordinate divergence ∂ᵢ s̃ⁱ is the
# conformal mean curvature H̃ (because det γ̃ = 1). AD-friendly in `x`.
@inline function _conformal_unit_normal(m::SpacetimeMetrics.AbstractMetric, x, c)
    r = SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3])
    gradF = r / norm(r)                       # ∂ⱼ|x−c| = r̂ⱼ (coordinate covector)
    γu = inverse_conformal_metric(m, x)       # γ̃ⁱʲ
    v = γu * gradF                            # γ̃ⁱʲ ∂ⱼF
    N = sqrt(dot(gradF, v))                   # √(γ̃ⁱʲ ∂ᵢF ∂ⱼF)
    return v / N
end

# (A, B) coefficient of the apparent-horizon boundary kernel at one quadrature
# point, with domain-outward normal n̂ and excision-sphere centre c.
function _horizon_coef(m::SpacetimeMetrics.AbstractMetric, x, n̂, c)
    γu = inverse_conformal_metric(m, x)
    s̃ = _conformal_unit_normal(m, x, c)                 # toward-i⁰ (+r̂) orientation
    sγ = sqrt(dot(n̂, γu * n̂))                           # √(γ̃ⁿⁿ)
    r = SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3])
    σ = sign(dot(n̂, r))                                 # = sign(n̂·r̂); −1 on excision
    H̃ = tr(ForwardDiff.jacobian(y -> _conformal_unit_normal(m, y, c), SVector{3, Float64}(x)))
    K = extrinsic_curvature(m, x)
    h̃u = γu - s̃ * transpose(s̃)                          # h̃ⁱʲ = γ̃ⁱʲ − s̃ⁱs̃ʲ
    J̃ = sum(h̃u[i, j] * K[i, j] for i in 1:3, j in 1:3)
    A = 0.25 * σ * sγ * H̃
    B = -0.25 * σ * sγ * J̃
    return (A, B)
end

# Excision-sphere centres: the hole centres for SuperposedKerrSchild, else origin.
_default_centers(m::SuperposedKerrSchild) = m.centers
_default_centers(::SpacetimeMetrics.AbstractMetric) = [SVector(0.0, 0.0, 0.0)]

@inline function _nearest_center(x, centers)
    best = centers[1]
    bd = sum(abs2, SVector(x[1] - best[1], x[2] - best[2], x[3] - best[3]))
    for k in 2:length(centers)
        c = centers[k]
        d = sum(abs2, SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3]))
        d < bd && (bd = d; best = c)
    end
    return best
end

"""
    horizon_bc_cache(m, dof, mesh, refel, qr; centers = _default_centers(m),
                     tags = (Int8(2),)) → BoundaryQuadCache

Precompute the Cook–Pfeiffer θ = 0 apparent-horizon boundary coefficients `(A, B)`
at every quadrature point of the excision faces (`bdry ∈ tags`) of background `m`.
`centers` are the excision-sphere centres; the radial level-set direction
`r̂ = (x − c)/|x − c|` uses the nearest centre. Pair with [`horizon_bc_load`](@ref)
and [`horizon_bc_reaction`](@ref) inside the Newton residual/Jacobian.
"""
function horizon_bc_cache(m::SpacetimeMetrics.AbstractMetric, dof, mesh, refel, qr;
                          centers = _default_centers(m), tags = (Int8(2),))
    cs = [SVector{3, Float64}(c) for c in centers]
    coef_fn = (x, n̂) -> _horizon_coef(m, x, n̂, _nearest_center(x, cs))
    return boundary_quad_cache(dof, mesh, refel, qr, coef_fn; tags = tags)
end

@inline _addker(AB::Tuple, ψ) = AB[1] * ψ + AB[2] / ψ
@inline _daddker(AB::Tuple, ψ) = AB[1] - AB[2] / ψ^2

"Residual contribution `∮ (Aψ + B/ψ) v dS` of the apparent-horizon BC."
horizon_bc_load(cache::BoundaryQuadCache, u) = assemble_boundary_load(cache, u, _addker)

"Jacobian contribution `∮ (A − B/ψ²) φᵢφⱼ dS` of the apparent-horizon BC."
horizon_bc_reaction(cache::BoundaryQuadCache, u) = assemble_boundary_reaction(cache, u, _daddker)

"""
    lapse_robin_background_a(m, xs, c) → Real

Background-matching Robin coefficient `a(x)` for the lapse `Q = αψ` at the excision:
the value for which the (linear, homogeneous) Robin condition `γ̃ⁱʲ ∂ᵢQ n̂ⱼ + a Q = 0`
is satisfied by the background, with `n̂` the domain-outward coordinate unit normal
(`= −r̂` on the inner face). `a = −(γ̃ⁱʲ ∂ᵢQ_bg n̂ⱼ)/Q_bg`. Imposing it (via
`assemble_robin` on the Q-block, replacing the Q Dirichlet) recovers the background —
the lapse-BC machinery's validation. A physical gauge (e.g. Cook–Pfeiffer Eq. 59a/59b)
just uses a different `a`.
"""
function lapse_robin_background_a(m::SpacetimeMetrics.AbstractMetric, xs, c)
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    Qf(y) = lapse(m, y) * conformal_factor(m, y)
    Qx = Qf(x)
    gQ = ForwardDiff.gradient(Qf, x)
    γu = inverse_conformal_metric(m, x)
    r = SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3])
    n̂ = -r / sqrt(dot(r, r))                  # domain-outward at the inner (excision) face
    return -dot(n̂, γu * gQ) / Qx              # a = −(γ̃ⁱʲ ∂ᵢQ n̂ⱼ)/Q
end

"""
    horizon_bc_residual(m, xs, c = _nearest_center(xs, _default_centers(m))) → Real

Residual of Cook–Pfeiffer Eq. 48 evaluated on the analytic background ψ_exact of
`m` at point `xs` for the excision sphere centred at `c`:
`s̃ᵏ ∂ₖψ − (−¼ H̃ ψ + ¼ J̃ ψ⁻¹)`. It vanishes (to truncation) where the excision
sphere is the apparent horizon — the BC-closure / sign-convention check.
"""
function horizon_bc_residual(m::SpacetimeMetrics.AbstractMetric, xs,
                             c = _nearest_center(xs, _default_centers(m)))
    x = SVector{3, Float64}(xs[1], xs[2], xs[3])
    ψ = conformal_factor(m, x)
    gψ = ForwardDiff.gradient(y -> conformal_factor(m, y), x)   # ∂ₖψ
    s̃ = _conformal_unit_normal(m, x, c)
    lhs = dot(s̃, gψ)                                            # s̃ᵏ ∂ₖψ
    H̃ = tr(ForwardDiff.jacobian(y -> _conformal_unit_normal(m, y, c), x))
    γu = inverse_conformal_metric(m, x)
    K = extrinsic_curvature(m, x)
    h̃u = γu - s̃ * transpose(s̃)
    J̃ = sum(h̃u[i, j] * K[i, j] for i in 1:3, j in 1:3)
    rhs = -0.25 * H̃ * ψ + 0.25 * J̃ / ψ
    return lhs - rhs
end
