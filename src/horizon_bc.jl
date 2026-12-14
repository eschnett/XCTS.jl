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
                assemble_boundary_reaction, DofHandler, ReferenceElement
using HexMeshes: Mesh, locate_point, element_point_and_jac, lagrange_basis, lagrange_basis_deriv
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: dot, norm, tr, transpose, inv
using SparseArrays: sparse, SparseMatrixCSC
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

# Excision-sphere centres: the hole centres for SuperposedKerrSchild (also inside the
# SpEC and conformal-slice wrappers), else origin.
_default_centers(m::SuperposedKerrSchild) = m.centers
_default_centers(m::SuperposedKerrSchildSpEC) = _default_centers(m.base)
_default_centers(m::ConformalSlice) = _default_centers(m.inner)
_default_centers(::SpacetimeMetrics.AbstractMetric) = [SVector(0.0, 0.0, 0.0)]

# The holes' physical velocities, in the order of `_default_centers`, where the free data
# record them; `nothing` (all at rest) where they do not.
_default_velocities(m::SuperposedKerrSchild) = m.velocities
_default_velocities(m::SuperposedKerrSchildSpEC) = _default_velocities(m.base)
_default_velocities(m::ConformalSlice) = _default_velocities(m.inner)
_default_velocities(::SpacetimeMetrics.AbstractMetric) = nothing

# Index of the centre nearest to `x` (the hole whose excision sphere `x` lies on).
@inline function _nearest_index(x, centers)
    best = 1
    bd = sum(abs2, SVector(x[1] - centers[1][1], x[2] - centers[1][2], x[3] - centers[1][3]))
    for k in 2:length(centers)
        c = centers[k]
        d = sum(abs2, SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3]))
        d < bd && (bd = d; best = k)
    end
    return best
end
@inline _nearest_center(x, centers) = centers[_nearest_index(x, centers)]

"""
    kerr_horizon_omega(M, spin) → SVector{3, Float64}

The angular velocity Ω⃗_H = Ω_H â of the horizon of a Kerr hole of mass `M` and spin `spin`:
a scalar Kerr parameter along +ẑ, or a 3-vector a⃗ (as in [`SuperposedKerrSchild`](@ref)).
Ω_H = |a⃗| / (r₊² + a²) with r₊ = M + √(M² − a²), so Ω⃗_H = a⃗ / (r₊² + a²).

Pass one per hole to `solve_xcts(…; horizon_omega = […])`. For a hole at rest this is the
rotation of the Kerr-Schild horizon: there β = α s − Ω⃗_H × (x − c).
"""
function kerr_horizon_omega(M::Real, spin)
    a⃗ = spin isa Real ? SVector(0.0, 0.0, Float64(spin)) : SVector{3, Float64}(spin[1], spin[2], spin[3])
    a2 = dot(a⃗, a⃗)
    M = Float64(M)
    a2 < M^2 || throw(ArgumentError("kerr_horizon_omega: need |a| < M, got |a| = $(sqrt(a2)), M = $M"))
    rp = M + sqrt(M^2 - a2)
    return a⃗ / (rp^2 + a2)
end

# The horizon angular velocity of each hole, in the order of the centres: either
# `horizon_omega` (one 3-vector per hole) or the older single `spin_omega` about `spin_axis`
# for every hole. `spin_omega` has the opposite sense: v∥ = Ω_spin (â × r) = −(Ω⃗ × r) with
# Ω⃗ = −Ω_spin â.
function _horizon_omegas(horizon_omega, spin_omega, spin_axis, n::Integer)
    if horizon_omega !== nothing
        spin_omega == 0 ||
            throw(ArgumentError("solve_xcts: pass `horizon_omega` or `spin_omega`, not both"))
        length(horizon_omega) == n ||
            throw(ArgumentError("solve_xcts: `horizon_omega` needs one angular velocity per hole " *
                                "($n), got $(length(horizon_omega))"))
        return [SVector{3, Float64}(Ω[1], Ω[2], Ω[3]) for Ω in horizon_omega]
    end
    â = SVector{3, Float64}(spin_axis[1], spin_axis[2], spin_axis[3])
    â = â / sqrt(dot(â, â))
    return fill(-Float64(spin_omega) * â, n)
end

# The holes' velocities for the shift BC: `horizon_velocity` (one 3-vector per hole), or the
# free data's own when it is `nothing`.
function _horizon_velocities(horizon_velocity, m::SpacetimeMetrics.AbstractMetric, n::Integer)
    vs = horizon_velocity === nothing ? _default_velocities(m) : horizon_velocity
    vs === nothing && return fill(zero(SVector{3, Float64}), n)
    length(vs) == n ||
        throw(ArgumentError("solve_xcts: `horizon_velocity` needs one velocity per hole ($n), got " *
                            "$(length(vs))" * (horizon_velocity === nothing ?
                                               " from the free data; pass `horizon_velocity`" : "")))
    return [SVector{3, Float64}(v[1], v[2], v[3]) for v in vs]
end

# The no-shear shift BC data at the excision nodes `gs`: the conformal unit normal s̃ and the
# field-independent part v = −Vₐ − Ω⃗ₐ × (x − cₐ) of the hole a whose centre is nearest (its
# translation and its rigid rotation; β = αs + v).
function _shift_bc_data(m::SpacetimeMetrics.AbstractMetric, coords, gs, centers, Ωs,
                        Vs = fill(zero(SVector{3, Float64}), length(centers)))
    shift_s = SVector{3, Float64}[]
    shift_vtan = SVector{3, Float64}[]
    for g in gs
        k = _nearest_index(coords[g], centers)
        c = centers[k]
        r = SVector{3, Float64}(coords[g][1] - c[1], coords[g][2] - c[2], coords[g][3] - c[3])
        Ω = Ωs[k]
        push!(shift_s, _conformal_unit_normal(m, coords[g], c))
        push!(shift_vtan, -Vs[k] - SVector(Ω[2] * r[3] - Ω[3] * r[2], Ω[3] * r[1] - Ω[1] * r[3], Ω[1] * r[2] - Ω[2] * r[1]))
    end
    return shift_s, shift_vtan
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

# ============================================================================================
# SOLVED-K apparent-horizon BC (Cook–Pfeiffer Eq. 48 with the SOLVED extrinsic curvature).
#
# The frozen-background BC above evaluates J̃ = h̃ⁱʲ Kᵢⱼ with the BACKGROUND K, so the excision is
# a MOTS of the background, not of the constructed solution (for a superposed binary the solved K
# differs from the background K by O(1) on the excision, leaving a large residual expansion). The
# proper Cook–Pfeiffer condition uses the SOLVED physical extrinsic curvature
#     Kᵢⱼ = ψ⁻² lower(Ãⁱʲ, γ̃) + (K/3) γᵢⱼ ,   Ãⁱʲ = (ψ⁷/2Q)[(L̃β)ⁱʲ − ũⁱʲ] ,   γᵢⱼ = ψ⁴ γ̃ᵢⱼ ,
# so the boundary kernel `addker(ψ;U) = A·ψ + B(U)·ψ⁻¹` has `B(U) = −¼σ√γ̃ⁿⁿ · h̃ⁱʲKᵢⱼ(ψ,β,∂β,Q)`
# — nonlinear and coupled to β,ψ,Q. The A (H̃) term is unchanged (H̃ is a property of the fixed
# conformal metric γ̃, i.e. background). Because J̃ needs ∂β it depends on the WHOLE element (not
# just the face nodes), so the cache stores, per excision quadrature point, the element + the
# basis value/physical-gradient weights at the point + the U-independent geometry and free data.
#
# At convergence the excision is a true MOTS of the solved data (Θ → 0).

struct HorizonSolvedQP
    e      :: Int                     # element containing this face quadrature point
    facegd :: Vector{Int}            # global ψ-DOFs of the face test nodes (rows to load)
    Vf     :: Vector{Float64}        # face basis values at the point (test function)
    elemgd :: Vector{Int}            # global DOFs (field-1 offset) of all nl element nodes
    Bv     :: Vector{Float64}        # element basis values at the point (nl)
    Wg     :: Matrix{Float64}        # physical-gradient weights (nl×3): ∂ₖf = Σₐ Wg[a,k]·f_a
    fac    :: Float64                # surface measure × quadrature weight
    A      :: Float64                # ¼ σ √γ̃ⁿⁿ H̃   (background H̃ coefficient)
    Bfac   :: Float64                # −¼ σ √γ̃ⁿⁿ     (J̃ prefactor)
    h̃u     :: SMatrix{3, 3, Float64, 9}
    Γ̃      :: SArray{Tuple{3, 3, 3}, Float64, 3, 27}
    Kmean  :: Float64                # background mean curvature K (free data)
    γ̃u     :: SMatrix{3, 3, Float64, 9}
    γ̃d     :: SMatrix{3, 3, Float64, 9}
    ũu     :: SMatrix{3, 3, Float64, 9}  # ũ^{ij} of the free data (`conformal_time_derivative`)
end

"""
    horizon_solved_cache(m, dof, mesh, refel, qr; centers, tags) → Vector{HorizonSolvedQP}

Precompute the per-excision-quadrature-point data for the SOLVED-K apparent-horizon BC: the
element + basis value/gradient weights (so ∂β can be reconstructed from the solved DOFs), the
surface measure and face test nodes, the geometry coefficients `A = ¼σ√γ̃ⁿⁿH̃`, `Bfac = −¼σ√γ̃ⁿⁿ`,
and the conformal free data (`h̃ⁱʲ`, `Γ̃`, `K`, `γ̃ⁱʲ`, `γ̃ᵢⱼ`) — all U-independent. Built once and
reused each Newton step by [`horizon_solved_load`](@ref) / [`horizon_solved_jac`](@ref).
"""
function horizon_solved_cache(m::SpacetimeMetrics.AbstractMetric, dof::DofHandler{3}, mesh::Mesh{3},
                              refel::ReferenceElement, qr; centers = _default_centers(m), tags = (Int8(2),))
    cs = [SVector{3, Float64}(c) for c in centers]
    # coef_fn returns the U-independent bundle at each face quadrature point (incl. x).
    coef_fn = function (x, n̂)
        c = _nearest_center(x, cs)
        γu = inverse_conformal_metric(m, x)
        s̃ = _conformal_unit_normal(m, x, c)
        sγ = sqrt(dot(n̂, γu * n̂))
        r = SVector(x[1] - c[1], x[2] - c[2], x[3] - c[3])
        σ = sign(dot(n̂, r))
        H̃ = tr(ForwardDiff.jacobian(y -> _conformal_unit_normal(m, y, c), SVector{3, Float64}(x)))
        h̃u = γu - s̃ * transpose(s̃)
        γd = conformal_metric(m, x)
        Γ̃ = conformal_christoffel(m, x)
        Kmean = mean_curvature(m, x)
        (SVector{3, Float64}(x[1], x[2], x[3]), 0.25 * σ * sγ * H̃, -0.25 * σ * sγ,
         h̃u, Γ̃, Float64(Kmean), γu, γd, conformal_time_derivative(m, x))
    end
    base = boundary_quad_cache(dof, mesh, refel, qr, coef_fn; tags = tags)
    N = refel.p + 1
    nl = N^3
    qps = HorizonSolvedQP[]
    @inbounds for q in eachindex(base.fac)
        bundle = base.coef[q]
        x = bundle[1]
        e, ξ = locate_point(mesh, x)
        e == 0 && error("horizon_solved_cache: excision quad point not located in the mesh")
        _, J = element_point_and_jac(mesh, e, ξ)
        JiT = transpose(inv(J))
        ℓ = ntuple(d -> lagrange_basis(refel.nodes, ξ[d]), 3)
        ℓp = ntuple(d -> lagrange_basis_deriv(refel.nodes, ξ[d]), 3)
        Bv = Vector{Float64}(undef, nl)
        Wg = Matrix{Float64}(undef, nl, 3)
        a = 0
        for k in 1:N, j in 1:N, i in 1:N    # column-major: i fastest (matches local2global / tensor_interp)
            a += 1
            Bv[a] = ℓ[1][i] * ℓ[2][j] * ℓ[3][k]
            gref = SVector(ℓp[1][i] * ℓ[2][j] * ℓ[3][k], ℓ[1][i] * ℓp[2][j] * ℓ[3][k], ℓ[1][i] * ℓ[2][j] * ℓp[3][k])
            gph = JiT * gref
            Wg[a, 1] = gph[1]; Wg[a, 2] = gph[2]; Wg[a, 3] = gph[3]
        end
        elemgd = Int[dof.local2global[a, e] for a in 1:nl]
        push!(qps, HorizonSolvedQP(e, base.gdofs[q], base.Vf[q], elemgd, Bv, Wg, base.fac[q],
                                   bundle[2], bundle[3], bundle[4], bundle[5], bundle[6], bundle[7], bundle[8], bundle[9]))
    end
    return qps
end

# Interpolate the solved state (ψ, β, ∂β, Q) at one quadrature point from the global vector U.
@inline function _horizon_state(qp::HorizonSolvedQP, U::AbstractVector{T}, ndofs::Int) where {T}
    ψ = zero(T); b1 = zero(T); b2 = zero(T); b3 = zero(T); Q = zero(T)
    d11 = zero(T); d21 = zero(T); d31 = zero(T); d12 = zero(T); d22 = zero(T)
    d32 = zero(T); d13 = zero(T); d23 = zero(T); d33 = zero(T)
    @inbounds for a in eachindex(qp.elemgd)
        g = qp.elemgd[a]; bv = qp.Bv[a]
        u1 = U[g]; uβ1 = U[ndofs + g]; uβ2 = U[2 * ndofs + g]; uβ3 = U[3 * ndofs + g]; uQ = U[4 * ndofs + g]
        ψ += bv * u1; b1 += bv * uβ1; b2 += bv * uβ2; b3 += bv * uβ3; Q += bv * uQ
        w1 = qp.Wg[a, 1]; w2 = qp.Wg[a, 2]; w3 = qp.Wg[a, 3]
        d11 += w1 * uβ1; d21 += w1 * uβ2; d31 += w1 * uβ3      # ∂₁β  (column k=1)
        d12 += w2 * uβ1; d22 += w2 * uβ2; d32 += w2 * uβ3      # ∂₂β
        d13 += w3 * uβ1; d23 += w3 * uβ2; d33 += w3 * uβ3      # ∂₃β
    end
    dβ = SMatrix{3, 3, T}(d11, d21, d31, d12, d22, d32, d13, d23, d33)   # dβ[i,k] = ∂ₖβ^i
    return ψ, b1, b2, b3, dβ, Q
end

# addker(ψ,β,∂β,Q) = A·ψ + Bfac·J̃_solved/ψ, with J̃_solved = h̃ⁱʲ Kᵢⱼ and the SOLVED K.
@inline function _horizon_addker(ψ::T, b1::T, b2::T, b3::T, dβ::SMatrix{3, 3, T}, Q::T,
                                 qp::HorizonSolvedQP) where {T}
    M = _Mcov(dβ, qp.Γ̃, b1, b2, b3)
    Ãup = (ψ^7 / (2 * Q)) * (_Lf(M, qp.γ̃u) - qp.ũu)
    γ = ψ^4 * qp.γ̃d
    Kij = ψ^(-2) * _lower(Ãup, qp.γ̃d) + (qp.Kmean / 3) * γ
    J̃ = qp.h̃u[1, 1] * Kij[1, 1] + qp.h̃u[2, 2] * Kij[2, 2] + qp.h̃u[3, 3] * Kij[3, 3] +
         2 * (qp.h̃u[1, 2] * Kij[1, 2] + qp.h̃u[1, 3] * Kij[1, 3] + qp.h̃u[2, 3] * Kij[2, 3])
    return qp.A * ψ + qp.Bfac * J̃ / ψ
end

"Residual contribution `∮ addker(ψ;U) v dS` (ψ-block) of the SOLVED-K apparent-horizon BC."
function horizon_solved_load(qps::Vector{HorizonSolvedQP}, U::AbstractVector{T}, ndofs::Int) where {T}
    b = zeros(T, ndofs)
    @inbounds for qp in qps
        ψ, b1, b2, b3, dβ, Q = _horizon_state(qp, U, ndofs)
        ak = _horizon_addker(ψ, b1, b2, b3, dβ, Q, qp)
        for i in eachindex(qp.facegd)
            b[qp.facegd[i]] += qp.fac * ak * qp.Vf[i]
        end
    end
    return b
end

# ∂addker/∂(ψ, β, ∂β, Q) as a 14-vector via ForwardDiff (the small pointwise tangent).
@inline function _horizon_addker_grad(ψ, b1, b2, b3, dβ::SMatrix{3, 3}, Q, qp::HorizonSolvedQP)
    st = SVector{14, Float64}(ψ, b1, b2, b3, dβ[1, 1], dβ[2, 1], dβ[3, 1], dβ[1, 2], dβ[2, 2], dβ[3, 2],
                              dβ[1, 3], dβ[2, 3], dβ[3, 3], Q)
    f = s -> _horizon_addker(s[1], s[2], s[3], s[4],
                             SMatrix{3, 3}(s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13]),
                             s[14], qp)
    return ForwardDiff.gradient(f, st)
end

"""
    horizon_solved_jac(qps, U, ndofs, n) → SparseMatrixCSC

Jacobian of [`horizon_solved_load`](@ref): the ψ-row boundary load coupled to the element's
(ψ, β, Q) DOFs (J̃ depends on ∂β, hence on the whole element). The pointwise tangent ∂addker/∂state
(14-vector) is chained to the element DOFs through the basis value/gradient weights.
"""
function horizon_solved_jac(qps::Vector{HorizonSolvedQP}, U::AbstractVector{Float64}, ndofs::Int, n::Int)
    Ii = Int[]; Jj = Int[]; Vv = Float64[]
    @inbounds for qp in qps
        ψ, b1, b2, b3, dβ, Q = _horizon_state(qp, U, ndofs)
        g = _horizon_addker_grad(ψ, b1, b2, b3, dβ, Q, qp)   # g[1]=∂/∂ψ, g[2:4]=∂/∂β, g[5:13]=∂/∂dβ (col-major), g[14]=∂/∂Q
        for i in eachindex(qp.facegd)
            gi = qp.facegd[i]
            w = qp.fac * qp.Vf[i]
            for a in eachindex(qp.elemgd)
                gn = qp.elemgd[a]; bv = qp.Bv[a]
                w1 = qp.Wg[a, 1]; w2 = qp.Wg[a, 2]; w3 = qp.Wg[a, 3]
                # ψ column
                push!(Ii, gi); push!(Jj, gn);             push!(Vv, w * g[1] * bv)
                # β columns: ∂/∂β^ic = g_β[ic]·Bv + Σ_k g_dβ[ic,k]·Wg[:,k]   (dβ index col-major: 4 + ic + 3(k−1))
                push!(Ii, gi); push!(Jj, ndofs + gn);     push!(Vv, w * (g[2] * bv + g[5] * w1 + g[8] * w2 + g[11] * w3))
                push!(Ii, gi); push!(Jj, 2 * ndofs + gn); push!(Vv, w * (g[3] * bv + g[6] * w1 + g[9] * w2 + g[12] * w3))
                push!(Ii, gi); push!(Jj, 3 * ndofs + gn); push!(Vv, w * (g[4] * bv + g[7] * w1 + g[10] * w2 + g[13] * w3))
                # Q column
                push!(Ii, gi); push!(Jj, 4 * ndofs + gn); push!(Vv, w * g[14] * bv)
            end
        end
    end
    return sparse(Ii, Jj, Vv, n, n)
end
