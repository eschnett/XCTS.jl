# ADM mass, linear momentum, and angular momentum at spatial infinity, as surface
# integrals over a large coordinate sphere. The domain is compactified to i⁰, so a large
# finite radius R sits in the well-resolved asymptotic region (1/r is ~linear in the
# compactified coordinate) — the payoff of exact compactification. In Cartesian
# asymptotically-flat coordinates:
#
#   M_ADM = (1/16π) ∮_{S_R} (∂_j γ_ij − ∂_i γ_jj) n̂^i R² dΩ
#   P^k   = (1/8π)  ∮_{S_R} (K_ij − γ_ij K) e_(k)^i n̂^j R² dΩ
#   J^k   = (1/8π)  ∮_{S_R} (K_ij − γ_ij K) ξ_(k)^i n̂^j R² dΩ
#
# with e_(x)=(1,0,0), e_(y)=(0,1,0), e_(z)=(0,0,1) the translational generators (linear
# momentum P) and ξ_(z)=(−y,x,0), ξ_(x)=(0,−z,y), ξ_(y)=(z,0,−x) the rotational generators
# (angular momentum J) — P and J share the integrand (K_ij − γ_ij K), differing only in the
# Killing vector contracted. The result is reported with a two-radius Richardson estimate
# M∞ ≈ 2 M(2R) − M(R) (and likewise for P, J), which cancels the leading 1/R surface-integral
# truncation. For a single Kerr hole this returns M_ADM = M, P_ADM = 0, J_ADM = (0, 0, M a);
# a single hole boosted by velocity v returns P_ADM ≈ M γ v.

using SpacetimeMetrics
using HexMeshes: Mesh
using HexCGSEM: ReferenceElement, DofHandler, QuadratureRule, dof_coords
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: inv, dot
using ForwardDiff: ForwardDiff

# Surface integrals at one radius R. `geom(x) -> (γ, ∂γ, K)` with ∂γ[i,j,k] = ∂_k γ_ij.
function _adm_surface(geom, R::Float64, nμ::Int, nφ::Int)
    qr = QuadratureRule(ReferenceElement(Float64, 1), nμ - 1)   # nμ Gauss nodes on (0,1)
    Mint = 0.0
    Pint = zero(SVector{3, Float64})
    Jint = zero(SVector{3, Float64})
    @inbounds for k in 1:nμ
        μ = 2 * qr.nodes[k] - 1                                  # cos θ on (−1, 1)
        wμ = 2 * qr.weights[k]
        sθ = sqrt(max(0.0, 1 - μ^2))
        for l in 1:nφ
            φ = 2π * (l - 0.5) / nφ
            n̂ = SVector(sθ * cos(φ), sθ * sin(φ), μ)
            x = R * n̂
            γ, ∂γ, K = geom(x)
            w = wμ * (2π / nφ) * R^2
            # mass integrand: Σ_j n̂^j Σ_i (∂_i γ_ij − ∂_j γ_ii)
            mi = 0.0
            for j in 1:3
                s = 0.0
                for i in 1:3
                    s += ∂γ[i, j, i] - ∂γ[i, i, j]
                end
                mi += n̂[j] * s
            end
            Mint += mi * w
            # P and J share the integrand A_ij = K_ij − γ_ij trK; linear momentum contracts
            # it with the constant Cartesian generators e_(c)^i = δ^i_c (so P_c = Σ_j A_cj n̂^j),
            # angular momentum with the rotational generators ξ_(c)^i.
            trK = dot(inv(γ), K)
            A = K - trK * γ
            px = sum(A[1, j] * n̂[j] for j in 1:3)
            py = sum(A[2, j] * n̂[j] for j in 1:3)
            pz = sum(A[3, j] * n̂[j] for j in 1:3)
            Pint += SVector(px, py, pz) * w
            ξz = SVector(-x[2], x[1], 0.0); ξx = SVector(0.0, -x[3], x[2]); ξy = SVector(x[3], 0.0, -x[1])
            jx = sum(A[i, j] * ξx[i] * n̂[j] for i in 1:3, j in 1:3)
            jy = sum(A[i, j] * ξy[i] * n̂[j] for i in 1:3, j in 1:3)
            jz = sum(A[i, j] * ξz[i] * n̂[j] for i in 1:3, j in 1:3)
            Jint += SVector(jx, jy, jz) * w
        end
    end
    return Mint / (16π), Pint / (8π), Jint / (8π)
end

_richardson(a1, a2) = 2 .* a2 .- a1        # cancels the leading 1/R term (a(R)=a∞+c/R)

"""
    adm_quantities(m; R=100.0, nμ=24, nφ=48) -> NamedTuple

ADM mass `M_ADM`, linear-momentum vector `P_ADM`, and angular-momentum vector `J_ADM` of
the analytic metric `m` on the t=0 slice, from surface integrals on coordinate spheres of
radius `R` and `2R` with a Richardson estimate. Also returns the per-radius values `(R, 2R)`
for a convergence check. Single Kerr hole ⇒ `M_ADM ≈ M`, `P_ADM ≈ 0`, `J_ADM ≈ (0, 0, M a)`;
boosted by velocity `v` ⇒ `P_ADM ≈ M γ v`.
"""
function adm_quantities(m::SpacetimeMetrics.AbstractMetric; R::Real = 100.0, nμ::Int = 24, nφ::Int = 48)
    geom = function (x)
        x3 = SVector{3, Float64}(x[1], x[2], x[3])
        γ = spatial_metric(m, x3)
        K = extrinsic_curvature(m, x3)
        Jγ = ForwardDiff.jacobian(y -> SVector{9}(spatial_metric(m, y)), x3)
        ∂γ = SArray{Tuple{3, 3, 3}}(Jγ[i + 3 * (j - 1), k] for i in 1:3, j in 1:3, k in 1:3)
        return (γ, ∂γ, K)
    end
    M1, P1, J1 = _adm_surface(geom, Float64(R), nμ, nφ)
    M2, P2, J2 = _adm_surface(geom, 2 * Float64(R), nμ, nφ)
    return (; M_ADM = _richardson(M1, M2), P_ADM = _richardson(P1, P2), J_ADM = _richardson(J1, J2),
            M_ADM_radii = (M1, M2), P_ADM_radii = (P1, P2), J_ADM_radii = (J1, J2), R = Float64(R))
end

# Largest finite DOF radius. The compactified outer shell maps [this, ∞) onto a single
# (well-resolved) band of elements via `r(a) = R_inner/(1−a)`, with i⁰ at `a = 1`, so the
# surface integral can be evaluated at arbitrarily large `r` (sampling the field there is
# interpolation within the resolved outer element, not extrapolation).
function _outer_finite_radius(dof::DofHandler{3}, mesh::Mesh{3}, refel::ReferenceElement)
    rmax = 0.0
    @inbounds for x in dof_coords(dof, mesh, refel)
        all(isfinite, x) || continue
        r = sqrt(x[1]^2 + x[2]^2 + x[3]^2)
        r > rmax && (rmax = r)
    end
    return rmax
end

"""
    adm_quantities(m, U, dof, mesh, refel; R=nothing, nμ=24, nφ=48) -> NamedTuple

ADM mass, linear momentum, and angular momentum of the SOLVED coupled data `U` (γ, ∂γ, K
reconstructed via [`_solved_geometry`](@ref)). Because the mesh is compactified to i⁰ — `1/r` is linear in the
outer-shell coordinate `a` (`r = R_inner/(1−a)`, i⁰ at `a = 1`) — the integral is
**Richardson-extrapolated to the i⁰ limit**: evaluate on surfaces of radius `R` and `2R` and
take `2M(2R) − M(R)`, cancelling the leading `1/R` truncation (residual O(1/R²)). This
extrapolates *toward* i⁰ — it is not a read-off at the i⁰ node, where the surface-integral
integrand is 0×∞ (∂γ → 0, r² → ∞). With `R = nothing` (default) `R` is auto-set to `10 ×` the
largest finite DOF radius — deep in the resolved outer shell and well past any attenuation
transition. Because the shell resolves arbitrarily large `r`, `R` can be pushed out until the
O(1/R²) residual is negligible, so the value matches the i⁰ limit to high accuracy — unlike a
fixed-coordinate sphere at a radius comparable to the attenuation width, which is contaminated
by the hole→flat transition. Pass an explicit `R` to integrate at a chosen radius.
`M_ADM_radii = (M(R), M(2R))` shows the approach to the limit.
"""
function adm_quantities(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                        mesh::Mesh{3}, refel::ReferenceElement; R::Union{Nothing, Real} = nothing,
                        nμ::Int = 24, nφ::Int = 48)
    Rval = R === nothing ? 10 * _outer_finite_radius(dof, mesh, refel) : Float64(R)
    geom = x -> _solved_geometry(m, U, dof, mesh, refel, SVector{3, Float64}(x[1], x[2], x[3]))
    M1, P1, J1 = _adm_surface(geom, Rval, nμ, nφ)
    M2, P2, J2 = _adm_surface(geom, 2 * Rval, nμ, nφ)
    return (; M_ADM = _richardson(M1, M2), P_ADM = _richardson(P1, P2), J_ADM = _richardson(J1, J2),
            M_ADM_radii = (M1, M2), P_ADM_radii = (P1, P2), J_ADM_radii = (J1, J2), R = Rval)
end
