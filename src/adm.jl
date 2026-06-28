# ADM mass and angular momentum at spatial infinity, as surface integrals over a large
# coordinate sphere. The domain is compactified to i⁰, so a large finite radius R sits
# in the well-resolved asymptotic region (1/r is ~linear in the compactified coordinate)
# — the payoff of exact compactification. In Cartesian asymptotically-flat coordinates:
#
#   M_ADM = (1/16π) ∮_{S_R} (∂_j γ_ij − ∂_i γ_jj) n̂^i R² dΩ
#   J^k   = (1/8π)  ∮_{S_R} (K_ij − γ_ij K) ξ_(k)^i n̂^j R² dΩ
#
# with ξ_(z)=(−y,x,0), ξ_(x)=(0,−z,y), ξ_(y)=(z,0,−x) the rotational generators. The
# result is reported with a two-radius Richardson estimate  M∞ ≈ 2 M(2R) − M(R)  (and
# likewise for J), which cancels the leading 1/R surface-integral truncation. For a
# single Kerr hole this returns M_ADM = M and J_ADM = (0, 0, M a).

using SpacetimeMetrics
using HexMeshes: Mesh
using HexCGSEM: ReferenceElement, DofHandler, QuadratureRule
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: inv, dot
using ForwardDiff: ForwardDiff

# Surface integrals at one radius R. `geom(x) -> (γ, ∂γ, K)` with ∂γ[i,j,k] = ∂_k γ_ij.
function _adm_surface(geom, R::Float64, nμ::Int, nφ::Int)
    qr = QuadratureRule(ReferenceElement(Float64, 1), nμ - 1)   # nμ Gauss nodes on (0,1)
    Mint = 0.0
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
            # angular-momentum integrand: (K_ij − γ_ij trK) ξ_(c)^i n̂^j
            trK = dot(inv(γ), K)
            A = K - trK * γ
            ξz = SVector(-x[2], x[1], 0.0); ξx = SVector(0.0, -x[3], x[2]); ξy = SVector(x[3], 0.0, -x[1])
            jx = sum(A[i, j] * ξx[i] * n̂[j] for i in 1:3, j in 1:3)
            jy = sum(A[i, j] * ξy[i] * n̂[j] for i in 1:3, j in 1:3)
            jz = sum(A[i, j] * ξz[i] * n̂[j] for i in 1:3, j in 1:3)
            Jint += SVector(jx, jy, jz) * w
        end
    end
    return Mint / (16π), Jint / (8π)
end

_richardson(a1, a2) = 2 .* a2 .- a1        # cancels the leading 1/R term (a(R)=a∞+c/R)

"""
    adm_quantities(m; R=100.0, nμ=24, nφ=48) -> NamedTuple

ADM mass `M_ADM` and angular-momentum vector `J_ADM` of the analytic metric `m` on the
t=0 slice, from surface integrals on coordinate spheres of radius `R` and `2R` with a
Richardson estimate. Also returns the per-radius values `(R, 2R)` for a convergence
check. Single Kerr hole ⇒ `M_ADM ≈ M`, `J_ADM ≈ (0, 0, M a)`.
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
    M1, J1 = _adm_surface(geom, Float64(R), nμ, nφ)
    M2, J2 = _adm_surface(geom, 2 * Float64(R), nμ, nφ)
    return (; M_ADM = _richardson(M1, M2), J_ADM = _richardson(J1, J2),
            M_ADM_radii = (M1, M2), J_ADM_radii = (J1, J2), R = Float64(R))
end

"""
    adm_quantities(m, U, dof, mesh, refel; R=40.0, nμ=24, nφ=48) -> NamedTuple

ADM mass and angular momentum of the SOLVED coupled data `U`, reconstructing (γ, ∂γ, K)
from the solution (see [`_solved_geometry`](@ref)) on spheres of radius `R` and `2R`.
Use a radius well inside i⁰ but in the asymptotic regime (R ≫ total mass and excision).
"""
function adm_quantities(m::SpacetimeMetrics.AbstractMetric, U::AbstractVector, dof::DofHandler{3},
                        mesh::Mesh{3}, refel::ReferenceElement; R::Real = 40.0, nμ::Int = 24, nφ::Int = 48)
    geom = x -> _solved_geometry(m, U, dof, mesh, refel, SVector{3, Float64}(x[1], x[2], x[3]))
    M1, J1 = _adm_surface(geom, Float64(R), nμ, nφ)
    M2, J2 = _adm_surface(geom, 2 * Float64(R), nμ, nφ)
    return (; M_ADM = _richardson(M1, M2), J_ADM = _richardson(J1, J2),
            M_ADM_radii = (M1, M2), J_ADM_radii = (J1, J2), R = Float64(R))
end
