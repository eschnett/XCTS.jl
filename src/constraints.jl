# Independent evaluation of the physical ADM Einstein constraints
#
#   Hamiltonian:  H   = ³R + K² − K_ij K^ij                       (vacuum ⇒ 0)
#   Momentum:     M^i = D_j (K^ij − γ^ij K)                       (vacuum ⇒ 0)
#
# These are computed PURELY from the physical 3+1 fields (γ_ij, K_ij) via the
# textbook ADM formulae — completely independent of the XCTS elliptic operator the
# solver minimises (`coupled.jl`'s `_fluxsource`). They are therefore a genuine
# check that a converged solution satisfies Einstein's equations, and a quantitative
# measure of how badly the (unsolved) superposed free data violates them.
#
# Sign/index conventions (matching SpacetimeMetrics + the rest of XCTS):
#   * NR/ADM extrinsic curvature  K_ij = −½ £_n γ_ij, so the vacuum Hamiltonian is
#     ³R + K² − K_ij K^ij = 0 (Baumgarte–Shapiro).  No sign flip when combining
#     `SpatialRicciScalar` with `ExtrinsicCurvature`.
#   * ∂γ[i,j,k]   = ∂_k γ_ij ;   ∂²γ[i,j,k,l] = ∂_l ∂_k γ_ij ;   ∂K[i,j,k] = ∂_k K_ij
#   * Γ[k,i,j]    = Γ^k_{ij}  (physical Levi-Civita connection of γ — NOT γ̃)
#
# Two data sources:
#   * ANALYTIC free data  `m::AbstractMetric`  — point methods reuse SpacetimeMetrics
#     (`SpatialRicciScalar`, `ExtrinsicCurvature`) and ForwardDiff for ∂K.
#   * SOLVED data `U`      — domain norms via an element-local pass that reconstructs
#     (γ, K) from the FE fields and differentiates them by NODAL SPECTRAL
#     differentiation (the reference matrix `refel.D` + the element Jacobian J⁻ᵀ,
#     applied twice for ∂²γ).  This avoids ForwardDiff-through-FE (`locate_point` /
#     `element_point_and_jac` strip Duals) and stays independent of the operator.

using SpacetimeMetrics
using HexMeshes: Mesh, element_point_and_jac
using HexCGSEM: ReferenceElement, DofHandler
using StaticArrays: SVector, SMatrix, SArray, MMatrix
using LinearAlgebra: inv, det, tr, dot, transpose
using ForwardDiff: ForwardDiff

# ============================================================================
#  Pure-tensor helpers (the independent differential geometry)
# ============================================================================

"""
    christoffel_from_fields(γ, ∂γ) -> SArray{Tuple{3,3,3}}

Physical Christoffel symbols `Γ^k_{ij} = ½ γ^{kl}(∂_i γ_{lj} + ∂_j γ_{li} − ∂_l γ_{ij})`
of the spatial metric `γ` from its first derivatives `∂γ[i,j,k] = ∂_k γ_{ij}`,
indexed `Γ[k,i,j] = Γ^k_{ij}`.
"""
@inline function christoffel_from_fields(γ::SMatrix{3,3}, ∂γ)
    γu = inv(γ)
    ∂(i, j, k) = ∂γ[i, j, k]                      # ∂_k γ_ij
    return SArray{Tuple{3,3,3}}(0.5 * sum(γu[k, l] * (∂(l, j, i) + ∂(l, i, j) - ∂(i, j, l)) for l in 1:3)
                                for k in 1:3, i in 1:3, j in 1:3)
end

"`∂γu[a,b,m] = ∂_m γ^{ab} = −γ^{ac} γ^{bd} ∂_m γ_{cd}` from γ⁻¹ and ∂γ."
@inline function _dinvmetric(γu::SMatrix{3,3}, ∂γ)
    return SArray{Tuple{3,3,3}}(-sum(γu[a, c] * γu[b, d] * ∂γ[c, d, m] for c in 1:3, d in 1:3)
                                for a in 1:3, b in 1:3, m in 1:3)
end

"""
    ricci_from_fields(γ, ∂γ, ∂²γ) -> (R3::SMatrix{3,3}, R::Float64)

Physical spatial Ricci tensor `³R_{ij}` and scalar `³R = γ^{ij} ³R_{ij}` from the
metric and its first/second derivatives, using
`R_{ij} = ∂_k Γ^k_{ij} − ∂_j Γ^k_{ki} + Γ^k_{kl} Γ^l_{ij} − Γ^k_{jl} Γ^l_{ki}`
(symmetrised). Validated against `SpacetimeMetrics.SpatialRicciScalar`.
"""
function ricci_from_fields(γ::SMatrix{3,3}, ∂γ, ∂²γ)
    γu = inv(γ)
    Γ = christoffel_from_fields(γ, ∂γ)
    ∂γu = _dinvmetric(γu, ∂γ)
    # ∂_m Γ^k_{ij}
    ∂Γ = SArray{Tuple{3,3,3,3}}(
        0.5 * sum(∂γu[k, l, m] * (∂γ[l, j, i] + ∂γ[l, i, j] - ∂γ[i, j, l]) +
                  γu[k, l] * (∂²γ[l, j, i, m] + ∂²γ[l, i, j, m] - ∂²γ[i, j, l, m]) for l in 1:3)
        for k in 1:3, i in 1:3, j in 1:3, m in 1:3)
    R = SMatrix{3,3}(
        sum(∂Γ[k, i, j, k] - ∂Γ[k, k, i, j] for k in 1:3) +
        sum(Γ[k, k, l] * Γ[l, i, j] - Γ[k, j, l] * Γ[l, k, i] for k in 1:3, l in 1:3)
        for i in 1:3, j in 1:3)
    R = (R + transpose(R)) / 2                    # exact symmetry; cancels index round-off
    return R, dot(γu, R)
end

"""
    hamiltonian_from_fields(γ, K, ∂γ, ∂²γ) -> Real

`H = ³R + K² − K_{ij} K^{ij}` (vacuum ⇒ 0) from the physical fields, with
`K = γ^{ij} K_{ij}` and `K_{ij} K^{ij} = γ^{ik} γ^{jl} K_{ij} K_{kl}`.
"""
function hamiltonian_from_fields(γ::SMatrix{3,3}, K::SMatrix{3,3}, ∂γ, ∂²γ)
    γu = inv(γ)
    _, R = ricci_from_fields(γ, ∂γ, ∂²γ)
    trK = dot(γu, K)                              # γ^{ij} K_ij
    Kup = γu * K * γu                             # K^{ij}
    KK = dot(Kup, K)                              # K^{ij} K_ij
    return R + trK^2 - KK
end

"""
    momentum_from_fields(γ, K, ∂γ, ∂K) -> (M::SVector{3}, normM::Real)

Momentum constraint `M^i = D_j(K^{ij} − γ^{ij} K)` (vacuum ⇒ 0) and its physical
norm `|M| = √(γ_{ij} M^i M^j)`. Uses `T_{ab} = K_{ab} − γ_{ab} K`, covariantly
differentiated with the physical connection, then raised:
`M^i = γ^{ia} γ^{jb} D_j T_{ab}`.
"""
function momentum_from_fields(γ::SMatrix{3,3}, K::SMatrix{3,3}, ∂γ, ∂K)
    γu = inv(γ)
    Γ = christoffel_from_fields(γ, ∂γ)
    trK = dot(γu, K)
    ∂γu = _dinvmetric(γu, ∂γ)
    # ∂_l K = ∂_l(γ^{ab} K_ab) = (∂_l γ^{ab}) K_ab + γ^{ab} ∂_l K_ab
    ∂trK = SVector{3}(sum(∂γu[a, b, l] * K[a, b] + γu[a, b] * ∂K[a, b, l] for a in 1:3, b in 1:3)
                      for l in 1:3)
    T(a, b) = K[a, b] - γ[a, b] * trK
    # ∂_l T_ab = ∂_l K_ab − (∂_l γ_ab) K − γ_ab ∂_l K
    ∂T(a, b, l) = ∂K[a, b, l] - ∂γ[a, b, l] * trK - γ[a, b] * ∂trK[l]
    # D_l T_ab = ∂_l T_ab − Γ^m_{la} T_mb − Γ^m_{lb} T_am
    DT(a, b, l) = ∂T(a, b, l) - sum(Γ[m, l, a] * T(m, b) + Γ[m, l, b] * T(a, m) for m in 1:3)
    M = SVector{3}(sum(γu[i, a] * γu[j, b] * DT(a, b, j) for a in 1:3, b in 1:3, j in 1:3)
                   for i in 1:3)
    normM = sqrt(max(0.0, dot(M, γ * M)))
    return M, normM
end

# ============================================================================
#  Analytic free-data point methods (reuse SpacetimeMetrics where possible)
# ============================================================================

"""
    hamiltonian_constraint(m, xs) -> Real

Hamiltonian constraint `H = ³R + K² − K_{ij}K^{ij}` of the analytic metric `m` at
the spatial point `xs`, on the t=0 slice. `³R` reuses
`SpacetimeMetrics.SpatialRicciScalar`; `K_{ij}` reuses `extrinsic_curvature`.
"""
function hamiltonian_constraint(m::SpacetimeMetrics.AbstractMetric, xs)
    γ = spatial_metric(m, xs)
    K = extrinsic_curvature(m, xs)
    γu = inv(γ)
    R = SpacetimeMetrics.SpatialRicciScalar(m, _slice_point(xs))
    trK = dot(γu, K)
    Kup = γu * K * γu
    return R + trK^2 - dot(Kup, K)
end

"""
    momentum_constraint(m, xs) -> (M::SVector{3}, normM::Real)

Momentum constraint `M^i = D_j(K^{ij} − γ^{ij}K)` of the analytic metric `m` at the
spatial point `xs`. `∂_k K_{ij}` comes from `ForwardDiff` of `extrinsic_curvature`
(pattern of `conformal_christoffel`), `∂_k γ_{ij}` from the analytic metric.
"""
function momentum_constraint(m::SpacetimeMetrics.AbstractMetric, xs)
    x = SVector{3,Float64}(xs[1], xs[2], xs[3])
    γ = spatial_metric(m, x)
    K = extrinsic_curvature(m, x)
    Jγ = ForwardDiff.jacobian(y -> SVector{9}(spatial_metric(m, y)), x)   # ∂_k γ_ij (col-major ij)
    JK = ForwardDiff.jacobian(y -> SVector{9}(extrinsic_curvature(m, y)), x)
    ∂γ = SArray{Tuple{3,3,3}}(Jγ[i + 3 * (j - 1), k] for i in 1:3, j in 1:3, k in 1:3)
    ∂K = SArray{Tuple{3,3,3}}(JK[i + 3 * (j - 1), k] for i in 1:3, j in 1:3, k in 1:3)
    return momentum_from_fields(γ, K, ∂γ, ∂K)
end

# ============================================================================
#  Element-local domain norms (analytic free data OR solved data)
# ============================================================================

# Reference-coordinate gradient of a nodal field `f[N,N,N]` at node (i,j,k):
# ∇_ξ f = (Σ_a D[i,a]f[a,j,k], Σ_b D[j,b]f[i,b,k], Σ_c D[k,c]f[i,j,c]).
@inline function _ref_grad(f::AbstractArray, D::AbstractMatrix, i, j, k, N)
    g1 = 0.0; g2 = 0.0; g3 = 0.0
    @inbounds for a in 1:N
        g1 += D[i, a] * f[a, j, k]
        g2 += D[j, a] * f[i, a, k]
        g3 += D[k, a] * f[i, j, a]
    end
    return SVector(g1, g2, g3)
end

# Physical gradient of a nodal SCALAR field at every node: returns g[N,N,N]::SVector{3}.
function _nodal_grad(f::Array{Float64,3}, D, JiT::Array{SMatrix{3,3,Float64,9},3}, N)
    g = Array{SVector{3,Float64},3}(undef, N, N, N)
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        g[i, j, k] = JiT[i, j, k] * _ref_grad(f, D, i, j, k, N)
    end
    return g
end

# Per-element contribution to the constraint norms. `getfields(i,j,k) -> (γ, K)` gives
# the physical fields at GLL node (i,j,k); they are then differentiated nodally to
# form (∂γ, ∂²γ, ∂K) and the constraints are evaluated and GLL-quadrature-integrated.
# Returns (∫H² , ∫|M|² , vol , max|H| , max|M|) over the element, plus the same with
# an excision-adjacent shell of `nshell` boundary node-layers dropped from the L∞.
function _element_constraint_acc(getfields, refel::ReferenceElement, Jij::Array{SMatrix{3,3,Float64,9},3},
                                 detJ::Array{Float64,3}, xnode::Array{SVector{3,Float64},3},
                                 rmin::Float64, rmax::Float64, N::Int;
                                 center::SVector{3,Float64} = zero(SVector{3,Float64}))
    D = refel.D
    w = refel.weights
    JiT = Array{SMatrix{3,3,Float64,9},3}(undef, N, N, N)
    @inbounds for idx in eachindex(Jij)
        JiT[idx] = transpose(inv(Jij[idx]))
    end
    # Pass 1: nodal γ (per component) and K fields.
    γf = Array{SMatrix{3,3,Float64,9},3}(undef, N, N, N)
    Kf = Array{SMatrix{3,3,Float64,9},3}(undef, N, N, N)
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        γf[i, j, k], Kf[i, j, k] = getfields(i, j, k)
    end
    # Pass 2: nodal ∂γ[i,j,k]=∂_k γ_ij, ∂²γ, ∂K via spectral differentiation.
    # Store ∂γ as 9 scalar fields (one per metric component) so the second pass can
    # differentiate them; likewise ∂K.
    comp(F, a, b) = (out = Array{Float64,3}(undef, N, N, N); @inbounds for idx in eachindex(F); out[idx] = F[idx][a, b]; end; out)
    ∂γ_nodal = Array{SArray{Tuple{3,3,3},Float64,3,27},3}(undef, N, N, N)
    ∂K_nodal = Array{SArray{Tuple{3,3,3},Float64,3,27},3}(undef, N, N, N)
    # gradients of each γ_ab and K_ab component
    gγ = Array{Array{SVector{3,Float64},3},2}(undef, 3, 3)
    gK = Array{Array{SVector{3,Float64},3},2}(undef, 3, 3)
    for b in 1:3, a in 1:3
        gγ[a, b] = _nodal_grad(comp(γf, a, b), D, JiT, N)
        gK[a, b] = _nodal_grad(comp(Kf, a, b), D, JiT, N)
    end
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        ∂γ_nodal[i, j, k] = SArray{Tuple{3,3,3}}(gγ[a, b][i, j, k][c] for a in 1:3, b in 1:3, c in 1:3)
        ∂K_nodal[i, j, k] = SArray{Tuple{3,3,3}}(gK[a, b][i, j, k][c] for a in 1:3, b in 1:3, c in 1:3)
    end
    # Pass 3: ∂²γ[i,j,k,l]=∂_l(∂_k γ_ij) by differentiating the nodal ∂γ field.
    g2 = Array{Array{SVector{3,Float64},3},3}(undef, 3, 3, 3)  # ∂_l of (∂_k γ_ab)
    for c in 1:3, b in 1:3, a in 1:3
        fld = Array{Float64,3}(undef, N, N, N)
        @inbounds for idx in eachindex(∂γ_nodal); fld[idx] = ∂γ_nodal[idx][a, b, c]; end
        g2[a, b, c] = _nodal_grad(fld, D, JiT, N)
    end
    # Pass 4: constraints + integrate (nodes within the radial window [rmin,rmax];
    # the spectral differentiation above already used all element nodes).
    sumH2 = 0.0; sumM2 = 0.0; vol = 0.0; maxH = 0.0; maxM = 0.0
    sumH2_uw = 0.0; sumM2_uw = 0.0; ncnt = 0        # UNWEIGHTED (equal-per-node) sums + count
    @inbounds for k in 1:N, j in 1:N, i in 1:N
        r = sqrt(sum(abs2, xnode[i, j, k] - center))
        (r < rmin || r > rmax) && continue
        γ = γf[i, j, k]; K = Kf[i, j, k]
        ∂γ = ∂γ_nodal[i, j, k]; ∂K = ∂K_nodal[i, j, k]
        ∂²γ = SArray{Tuple{3,3,3,3}}(g2[a, b, c][i, j, k][l] for a in 1:3, b in 1:3, c in 1:3, l in 1:3)
        H = hamiltonian_from_fields(γ, K, ∂γ, ∂²γ)
        _, nM = momentum_from_fields(γ, K, ∂γ, ∂K)
        wq = w[i] * w[j] * w[k] * abs(detJ[i, j, k])
        sumH2 += H^2 * wq
        sumM2 += nM^2 * wq
        vol += wq
        sumH2_uw += H^2; sumM2_uw += nM^2; ncnt += 1
        maxH = max(maxH, abs(H)); maxM = max(maxM, nM)
    end
    return (sumH2, sumM2, vol, maxH, maxM, sumH2_uw, sumM2_uw, ncnt)
end

"""
    constraint_norms(m, mesh, refel; source=:solved, U=nothing,
                     dof=DofHandler(mesh, refel.p)) -> NamedTuple

Domain norms of the independent ADM constraints over `mesh` at degree `refel.p`:
`(; L2_H, Linf_H, L2_M, Linf_M, volume)`. The L² norms are mass-weighted RMS
(`√(∫H²/∫1)`) integrated element-by-element with the GLL quadrature (robust on
non-conforming/mortar meshes — no hanging-node double count). `source=:solved`
reconstructs (γ,K) from the coupled solution `U=[ψ;β¹;β²;β³;Q]`; `source=:analytic`
samples the free data of `m`. Both differentiate the fields by the SAME nodal
spectral differentiation, so the two are directly comparable on one mesh. The radial
window `rmin ≤ |x − center| ≤ rmax` is about `center` (default the origin), so a shell
about one hole of a pair is `center = c_A`.

Pass `per_element=true` to additionally return per-element residual fields
`(; elem_L2_H, elem_L2_M, elem_volume, elem_Linf_H, elem_Linf_M)` (length `Ne`,
`NaN` on skipped / out-of-window elements) — a physically-meaningful refinement
indicator. The default (`per_element=false`) return is unchanged.

`weighting` sets how the global L² norms are formed. `:volume` (default) is the
physical-volume GLL integral `√(∫H²dV/∫dV)`; on the compactified (i⁰) mesh the
far-field elements carry enormous volume and dominate it, so for adaptivity use
`:node` (equal weight per collocation node, `√(ΣH²/N)` — the user-suggested,
geometry-agnostic norm) or `:element` (equal weight per element, mean of the
element-RMS²). All three exclude i⁰/out-of-window nodes identically; only the
weighting of the retained nodes differs. `per_element` fields are always the
element-internal RMS and are unaffected by `weighting`.
"""
function constraint_norms(m::SpacetimeMetrics.AbstractMetric, mesh::Mesh{3}, refel::ReferenceElement;
                          source::Symbol = :solved, U = nothing, rmin::Real = 0.0, rmax::Real = Inf,
                          dof::DofHandler{3} = DofHandler(mesh, refel.p), per_element::Bool = false,
                          weighting::Symbol = :volume, center = SVector(0.0, 0.0, 0.0))
    source in (:solved, :analytic) || throw(ArgumentError("source must be :solved or :analytic"))
    (source === :solved && U === nothing) && throw(ArgumentError("source=:solved needs U"))
    weighting in (:volume, :node, :element) ||
        throw(ArgumentError("weighting must be :volume, :node, or :element"))
    N = refel.p + 1
    nl = dof.nlocal
    ndofs = dof.ndofs
    nodes = refel.nodes
    rmn = Float64(rmin); rmx = Float64(rmax); c0 = SVector{3,Float64}(center[1], center[2], center[3])
    sH2 = 0.0; sM2 = 0.0; vol = 0.0; maxH = 0.0; maxM = 0.0; nskip = 0
    # Alternative (compactification-robust) global weightings, accumulated alongside the
    # physical-volume integral: `:node` = equal weight per collocation node
    # (√(ΣH²/N)); `:element` = equal weight per element (mean of element-RMS²). Both
    # avoid the far-field over-weighting a physical-volume integral suffers on the
    # compactified (i⁰) mesh.
    sH2u = 0.0; sM2u = 0.0; ncnt = 0                 # :node
    sRMSH = 0.0; sRMSM = 0.0; nel = 0                # :element
    # Per-element residual fields (opt-in refinement indicator). Skipped / out-of-window
    # elements stay NaN so a driver ignores them; the finite entries reconstruct the
    # global norms exactly: L2_H == √(Σ elem_L2_H²·elem_volume / Σ elem_volume).
    eL2H   = per_element ? fill(NaN, mesh.Ne) : Float64[]
    eL2M   = per_element ? fill(NaN, mesh.Ne) : Float64[]
    eVol   = per_element ? zeros(mesh.Ne)     : Float64[]
    eLinfH = per_element ? fill(NaN, mesh.Ne) : Float64[]
    eLinfM = per_element ? fill(NaN, mesh.Ne) : Float64[]
    # element-node geometry buffers (reused per element)
    Jij = Array{SMatrix{3,3,Float64,9},3}(undef, N, N, N)
    detJ = Array{Float64,3}(undef, N, N, N)
    xnode = Array{SVector{3,Float64},3}(undef, N, N, N)
    for e in 1:mesh.Ne
        finite = true
        @inbounds for k in 1:N, j in 1:N, i in 1:N
            ξ = SVector(nodes[i], nodes[j], nodes[k])
            xp, J = element_point_and_jac(mesh, e, ξ)
            x = SVector{3,Float64}(xp[1], xp[2], xp[3])
            d = det(J)
            xnode[i, j, k] = x
            Jij[i, j, k] = J
            detJ[i, j, k] = d
            (all(isfinite, x) && all(isfinite, J) && isfinite(d) && abs(d) > 0) || (finite = false)
        end
        # Skip elements touching i⁰ (compactified outer face → non-finite coordinate /
        # Jacobian) and any element fully outside the radial window.
        if !finite || all(sqrt(sum(abs2, xnode[i, j, k] - c0)) > rmx for k in 1:N, j in 1:N, i in 1:N) ||
           all(sqrt(sum(abs2, xnode[i, j, k] - c0)) < rmn for k in 1:N, j in 1:N, i in 1:N)
            nskip += 1
            continue
        end
        getfields = if source === :analytic
            (i, j, k) -> (spatial_metric(m, xnode[i, j, k]), extrinsic_curvature(m, xnode[i, j, k]))
        else
            # reconstruct (γ,K) from the solved fields at this element's nodes
            ψe = Array{Float64,3}(undef, N, N, N)
            b1e = similar(ψe); b2e = similar(ψe); b3e = similar(ψe); Qe = similar(ψe)
            @inbounds for nd in 1:nl
                g = dof.local2global[nd, e]
                ψe[nd] = U[g]
                b1e[nd] = U[ndofs + g]; b2e[nd] = U[2ndofs + g]; b3e[nd] = U[3ndofs + g]
                Qe[nd] = U[4ndofs + g]
            end
            JiT = Array{SMatrix{3,3,Float64,9},3}(undef, N, N, N)
            @inbounds for idx in eachindex(Jij); JiT[idx] = transpose(inv(Jij[idx])); end
            # physical ∂β (∂β[i,k] = ∂_k β^i) at each node
            gb1 = _nodal_grad(b1e, refel.D, JiT, N)
            gb2 = _nodal_grad(b2e, refel.D, JiT, N)
            gb3 = _nodal_grad(b3e, refel.D, JiT, N)
            function (i, j, k)
                x = xnode[i, j, k]
                ψ = ψe[i, j, k]; Q = Qe[i, j, k]
                b1 = b1e[i, j, k]; b2 = b2e[i, j, k]; b3 = b3e[i, j, k]
                γ̃d = conformal_metric(m, x); γ̃u = inverse_conformal_metric(m, x)
                Γ̃ = conformal_christoffel(m, x); Kmean = mean_curvature(m, x)
                dβ = SMatrix{3,3}(gb1[i, j, k][1], gb2[i, j, k][1], gb3[i, j, k][1],
                                  gb1[i, j, k][2], gb2[i, j, k][2], gb3[i, j, k][2],
                                  gb1[i, j, k][3], gb2[i, j, k][3], gb3[i, j, k][3])  # dβ[i,k]=∂_kβ^i
                γ = ψ^4 * γ̃d
                Ãup = (ψ^7 / (2 * Q)) * (_Lf(_Mcov(dβ, Γ̃, b1, b2, b3), γ̃u) - conformal_time_derivative(m, x))
                K = ψ^(-2) * _lower(Ãup, γ̃d) + (Kmean / 3) * γ
                return (γ, K)
            end
        end
        eH2, eM2, ev, eMaxH, eMaxM, eH2u, eM2u, ecnt =
            _element_constraint_acc(getfields, refel, Jij, detJ, xnode, rmn, rmx, N; center = c0)
        sH2 += eH2; sM2 += eM2; vol += ev
        maxH = max(maxH, eMaxH); maxM = max(maxM, eMaxM)
        sH2u += eH2u; sM2u += eM2u; ncnt += ecnt
        if ev > 0
            sRMSH += eH2 / ev; sRMSM += eM2 / ev; nel += 1
        end
        if per_element
            eVol[e] = ev
            eL2H[e] = ev > 0 ? sqrt(eH2 / ev) : NaN
            eL2M[e] = ev > 0 ? sqrt(eM2 / ev) : NaN
            eLinfH[e] = eMaxH; eLinfM[e] = eMaxM
        end
    end
    vol > 0 || throw(ArgumentError("constraint_norms: no finite elements in the radial window [$rmn, $rmx]"))
    L2H, L2M = if weighting === :volume
        (sqrt(sH2 / vol), sqrt(sM2 / vol))
    elseif weighting === :node
        (sqrt(sH2u / ncnt), sqrt(sM2u / ncnt))
    else # :element
        (sqrt(sRMSH / nel), sqrt(sRMSM / nel))
    end
    base = (; L2_H = L2H, Linf_H = maxH, L2_M = L2M, Linf_M = maxM,
            volume = vol, n_elements_skipped = nskip)
    return per_element ?
        merge(base, (; elem_L2_H = eL2H, elem_L2_M = eL2M, elem_volume = eVol,
                     elem_Linf_H = eLinfH, elem_Linf_M = eLinfM)) : base
end

"""
    constraint_norms_exact(m, mesh, refel; rmin=0, rmax=Inf, center=0) -> NamedTuple

The EXACT analytic-free-data constraint norms: `H` and `|M|` of the analytic metric
`m` evaluated at the mesh GLL nodes via the point methods (`hamiltonian_constraint`,
`momentum_constraint` — `³R` from `SpacetimeMetrics.SpatialRicciScalar`, `∂K` from
ForwardDiff), with NO nodal spectral differentiation, hence NO diagnostic truncation
floor. This is the rigorous "how badly does the superposed free data violate the
constraints" baseline, integrated with the GLL quadrature (same window/skip rules as
[`constraint_norms`]).
"""
function constraint_norms_exact(m::SpacetimeMetrics.AbstractMetric, mesh::Mesh{3}, refel::ReferenceElement;
                                rmin::Real = 0.0, rmax::Real = Inf, center = SVector(0.0, 0.0, 0.0))
    N = refel.p + 1
    nodes = refel.nodes
    w = refel.weights
    rmn = Float64(rmin); rmx = Float64(rmax); c0 = SVector{3,Float64}(center[1], center[2], center[3])
    sH2 = 0.0; sM2 = 0.0; vol = 0.0; maxH = 0.0; maxM = 0.0; nskip = 0
    for e in 1:mesh.Ne
        @inbounds for k in 1:N, j in 1:N, i in 1:N
            ξ = SVector(nodes[i], nodes[j], nodes[k])
            xp, J = element_point_and_jac(mesh, e, ξ)
            x = SVector{3,Float64}(xp[1], xp[2], xp[3])
            dJ = det(J)
            r = sqrt(sum(abs2, x - c0))
            (all(isfinite, x) && isfinite(dJ) && abs(dJ) > 0) || (nskip += 1; continue)
            (r < rmn || r > rmx) && continue
            H = hamiltonian_constraint(m, x)
            _, nM = momentum_constraint(m, x)
            (isfinite(H) && isfinite(nM)) || (nskip += 1; continue)
            wq = w[i] * w[j] * w[k] * abs(dJ)
            sH2 += H^2 * wq; sM2 += nM^2 * wq; vol += wq
            maxH = max(maxH, abs(H)); maxM = max(maxM, nM)
        end
    end
    vol > 0 || throw(ArgumentError("constraint_norms_exact: no finite nodes in [$rmn, $rmx]"))
    return (; L2_H = sqrt(sH2 / vol), Linf_H = maxH, L2_M = sqrt(sM2 / vol), Linf_M = maxM,
            volume = vol, n_nodes_skipped = nskip)
end
