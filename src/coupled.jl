# Full 5-field coupled XCTS solve: conformal factor ψ, shift βⁱ (vector), and
# Q = αψ, on a HexMeshes/HexCGSEM mesh. Ports the physics-validated weak forms of
# the SolveConstraints reference to the spectral stack.
#
# Unknowns are laid out FIELD-MAJOR in a single vector of length 5·ndofs:
#     U = [ψ; β¹; β²; β³; Q],   block index gidx(f,g) = (f-1)·ndofs + g .
# The five fields share the one scalar `DofHandler` connectivity (C⁰), so no change
# to `DofHandler` is needed — the block structure lives entirely here.
#
# Residual weak forms (test functions v scalar, w vector, r scalar):
#   rH = ∫ ∇v·(γ̃ᵘ∇ψ) + (⅛R̃ψ + 1/12 K²ψ⁵ − ⅛W̃ψ⁻⁷) v
#   rM = ∫ ½ Ã^{ij} lower(L̃w)_{ij} + ⅔ ψ⁶ (w·∇K)
#   rL = ∫ ∇r·(γ̃ᵘ∇Q) + (Q[⅞ψ⁻⁸W̃ + 5/12 ψ⁴K² + ⅛R̃] + ψ⁵(β·∇K − ∂_tK)) r
# with the conformal longitudinal operator and traceless extrinsic curvature
#   M[i,j] = ∇̃_j β^i = ∂_j β^i + Σ_l Γ̃^i_{jl} β^l ,
#   (L̃β)^{ij} = (Mγ̃ᵘ)^{ij} + (Mγ̃ᵘ)^{ji} − ⅔ tr(M) γ̃^{ij} ,
#   Ã^{ij} = (ψ⁷/2Q)[(L̃β)^{ij} − ũ^{ij}] ,   lower(A)_{ij} = γ̃_{ik}A^{kl}γ̃_{lj} ,   W̃ = Ã^{ij} lower(Ã)_{ij} .
#
# The ψ/β/Q-INDEPENDENT free data (γ̃ᵘ, γ̃ᵈ, Γ̃, R̃, K, ∇K, ũ, ∂_tK — Γ̃ and R̃ are expensive
# nested-AD) is precomputed once at every Gauss point. The Jacobian is built by
# element-level ForwardDiff of the element residual (the coupled Jacobian is
# NON-symmetric ⇒ solved with `solve_dirichlet_lu`, not Cholesky). The line search
# keeps ψ>0 and Q>0 (per-block positivity; β may be negative).

using HexMeshes: Mesh, is_conforming
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                boundary_dofs, gauss_weights, gauss_jacobian_inv, precompute_gauss,
                solve_dirichlet_lu, build_constraints
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: LinearAlgebra, dot, transpose, mul!, ldiv!, Diagonal, norm
using SparseArrays: sparse, SparseMatrixCSC, blockdiag, findnz, rowvals, nonzeros, nzrange
using ForwardDiff: ForwardDiff
using Krylov: gmres
using IncompleteLU: ilu

const NF = 5                                  # ψ, β¹, β², β³, Q
@inline gidx(f::Integer, g::Integer, ndofs::Integer) = (f - 1) * ndofs + g

# Contiguous element-range chunks, one per Julia thread (mirrors HexCGSEM's
# `_assemble_galerkin`). Used to parallelize the coupled residual/Jacobian element
# loops: each element owns a disjoint output slice, so the chunking — hence the
# thread count — does not change the result.
function _elem_chunks(Ne::Integer)
    nchunks = max(1, min(Ne, Threads.nthreads()))
    bnds = round.(Int, range(0, Ne; length = nchunks + 1))
    return [(bnds[t] + 1, bnds[t + 1]) for t in 1:nchunks]
end

# The process's memory in GB, for the verbose log: its peak so far (`maxrss`), its resident
# set now (Linux only, else NaN) and the GC's count of live bytes (those its last collection
# kept plus everything allocated since, garbage included).
function _memgb()
    rss = NaN
    if Sys.islinux()
        f = split(read("/proc/self/statm", String))
        rss = parse(Int, f[2]) * Int(ccall(:getpagesize, Cint, ())) / 2^30
    end
    r(x) = round(x; digits = 2)
    return (maxrss = r(Sys.maxrss() / 2^30), rss = r(rss), live = r(Base.gc_live_bytes() / 2^30))
end

"Precomputed, iterate-independent free data at one Gauss point."
struct CoupledFreeData{T}
    γu :: SMatrix{3, 3, T, 9}             # γ̃^{ij}
    γd :: SMatrix{3, 3, T, 9}             # γ̃_{ij}
    Γ  :: SArray{Tuple{3, 3, 3}, T, 3, 27}  # Γ̃^k_{ij}  (Γ[k,i,j])
    R  :: T                               # R̃
    K  :: T                               # mean curvature
    gK :: SVector{3, T}                   # ∇K
    u  :: SMatrix{3, 3, T, 9}             # ũ^{ij} = γ̃^{ik}γ̃^{jl}∂_tγ̃_{kl} (`conformal_time_derivative`)
    dtK :: T                              # ∂_t K (`mean_curvature_time_derivative`)
end
# Without ∂_t K: the extended system's ∂_t K = 0 (holes at rest).
CoupledFreeData(γu, γd, Γ, R, K, gK, u) = CoupledFreeData(γu, γd, Γ, R, K, gK, u, zero(K))

# Conformal longitudinal operator (L̃β)^{ij} from M[i,j] = ∇̃_j β^i and γ̃ᵘ.
@inline function _Lf(M::SMatrix{3, 3}, γu::SMatrix{3, 3})
    Mγ = M * γu                           # (Mγ̃ᵘ)^{ij} = Σ_k M[i,k] γ̃^{kj}
    trM = M[1, 1] + M[2, 2] + M[3, 3]
    return Mγ + transpose(Mγ) - (2 / 3) * trM * γu
end

# Lower both indices of a (2,0) tensor with the conformal metric: A^{ij} → A_{ij}.
@inline _lower(A::SMatrix{3, 3}, γd::SMatrix{3, 3}) = γd * A * γd

# Σ_{m,l} A[m,l] Γ[l,m,c], unrolled (a `sum(... for m,l)` generator allocates ~1 KB
# per call under both Float64 and ForwardDiff Duals — lethal in the per-Gauss loop).
@inline function _trΓ(A::SMatrix{3, 3}, Γ, c::Int)
    @inbounds return A[1, 1] * Γ[1, 1, c] + A[1, 2] * Γ[2, 1, c] + A[1, 3] * Γ[3, 1, c] +
                     A[2, 1] * Γ[1, 2, c] + A[2, 2] * Γ[2, 2, c] + A[2, 3] * Γ[3, 2, c] +
                     A[3, 1] * Γ[1, 3, c] + A[3, 2] * Γ[2, 3, c] + A[3, 3] * Γ[3, 3, c]
end

# Covariant derivative M[i,j] = ∂_j β^i + Σ_l Γ̃^i_{jl} β^l, built explicitly (no
# generator splat — that is type-unstable and lethal under ForwardDiff). `dβ[i,j]`
# is ∂_{x_j}β^i; `Γ[k,i,j]` = Γ̃^k_{ij}; (b1,b2,b3) = β^l.
@inline function _Mcov(dβ::SMatrix{3, 3}, Γ, b1, b2, b3)
    @inbounds return SMatrix{3, 3}(dβ[1, 1] + Γ[1, 1, 1] * b1 + Γ[1, 1, 2] * b2 + Γ[1, 1, 3] * b3,
                                   dβ[2, 1] + Γ[2, 1, 1] * b1 + Γ[2, 1, 2] * b2 + Γ[2, 1, 3] * b3,
                                   dβ[3, 1] + Γ[3, 1, 1] * b1 + Γ[3, 1, 2] * b2 + Γ[3, 1, 3] * b3,
                                   dβ[1, 2] + Γ[1, 2, 1] * b1 + Γ[1, 2, 2] * b2 + Γ[1, 2, 3] * b3,
                                   dβ[2, 2] + Γ[2, 2, 1] * b1 + Γ[2, 2, 2] * b2 + Γ[2, 2, 3] * b3,
                                   dβ[3, 2] + Γ[3, 2, 1] * b1 + Γ[3, 2, 2] * b2 + Γ[3, 2, 3] * b3,
                                   dβ[1, 3] + Γ[1, 3, 1] * b1 + Γ[1, 3, 2] * b2 + Γ[1, 3, 3] * b3,
                                   dβ[2, 3] + Γ[2, 3, 1] * b1 + Γ[2, 3, 2] * b2 + Γ[2, 3, 3] * b3,
                                   dβ[3, 3] + Γ[3, 3, 1] * b1 + Γ[3, 3, 2] * b2 + Γ[3, 3, 3] * b3)
end

# Test-function covariant derivative for w^i = δ^i_c φ_a: Mw[i,j] = δ^i_c ga[j] + Γ̃^i_{jc} va.
# All-Float64 (test data, u-independent), built explicitly.
@inline function _Mw(c::Int, ga::SVector{3}, Γ, va)
    @inbounds return SMatrix{3, 3}((1 == c ? ga[1] : 0.0) + Γ[1, 1, c] * va,
                                   (2 == c ? ga[1] : 0.0) + Γ[2, 1, c] * va,
                                   (3 == c ? ga[1] : 0.0) + Γ[3, 1, c] * va,
                                   (1 == c ? ga[2] : 0.0) + Γ[1, 2, c] * va,
                                   (2 == c ? ga[2] : 0.0) + Γ[2, 2, c] * va,
                                   (3 == c ? ga[2] : 0.0) + Γ[3, 2, c] * va,
                                   (1 == c ? ga[3] : 0.0) + Γ[1, 3, c] * va,
                                   (2 == c ? ga[3] : 0.0) + Γ[2, 3, c] * va,
                                   (3 == c ? ga[3] : 0.0) + Γ[3, 3, c] * va)
end

# Physical gradient of a field at Gauss point qf: ∇ₓu = J⁻ᵀ ∇_ξ u, with the field's
# local DOFs at `uloc[off+1 : off+nl]`.
@inline function _phys_grad(uloc, off::Int, qf::Int, nl::Int, B, Ji)
    T = eltype(uloc)
    g1 = zero(T); g2 = zero(T); g3 = zero(T)
    @inbounds for a in 1:nl
        u = uloc[off + a]
        g1 += B[1][qf, a] * u
        g2 += B[2][qf, a] * u
        g3 += B[3][qf, a] * u
    end
    return transpose(Ji) * SVector(g1, g2, g3)
end

# Physical gradient of the test basis function φ_a at Gauss point qf (Float64).
@inline _basis_grad(qf::Int, a::Int, B, Ji::SMatrix{3, 3}) =
    transpose(Ji) * SVector(B[1][qf, a], B[2][qf, a], B[3][qf, a])

# Flux/source form of the coupled residual integrand at one Gauss point. The weak
# residual for every field is `∫ ∇φ·Flux(state) + φ·Source(state)`, with the test
# basis FACTORED OUT, so `state = (ψ, ∇ψ, β, ∂β, Q, ∇Q)` (20 scalars) → 20 outputs:
#   Fψ(3), Sψ(1), FQ(3), SQ(1), Fβ(3×3, col c = the flux of β^c), σβ(3).
# The momentum flux/source come from expanding ½ Ã^{ij} lower(L̃w)_{ij} (Ã traceless):
#   = Ã^m_l ∂_m w^l + (Ã^m_l Γ̃^l_{mc}) w^c ,   Ã^m_l = (Ãup·γ̃)^m_l ,
# so Fβ[:,c] = (Ãup·γ̃)[:,c] and σβ[c] = Σ_{m,l}(Ãup·γ̃)[m,l] Γ̃^l_{mc} + ⅔ψ⁶ ∂_cK.
# AD-ing THIS small map (20→20) per Gauss point gives the pointwise tangent cheaply
# (vs differentiating the whole element residual w.r.t. all 5nl local DOFs).
const _SVALCOL = (1, 5, 6, 7, 17)              # state index of each field's VALUE (ψ,β¹,β²,β³,Q)
const _SGRADCOL = ((2, 3, 4), (8, 11, 14), (9, 12, 15), (10, 13, 16), (18, 19, 20))  # gradient indices

function _fluxsource(s::SVector{20, T}, γu::SMatrix{3, 3}, γd::SMatrix{3, 3}, Γ,
                     R̃, K, ∇K::SVector{3}, ũ::SMatrix{3, 3}, dtK) where {T}
    ψ = s[1]
    ∇ψ = SVector(s[2], s[3], s[4])
    b1 = s[5]; b2 = s[6]; b3 = s[7]
    dβ = SMatrix{3, 3, T}(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16])  # dβ[i,k]=∂_{x_k}β^i
    Q = s[17]
    ∇Q = SVector(s[18], s[19], s[20])
    M = _Mcov(dβ, Γ, b1, b2, b3)
    Ãup = (ψ^7 / (2 * Q)) * (_Lf(M, γu) - ũ)
    lowÃ = _lower(Ãup, γd)
    W̃ = Ãup[1, 1] * lowÃ[1, 1] + Ãup[2, 2] * lowÃ[2, 2] + Ãup[3, 3] * lowÃ[3, 3] +
         2 * (Ãup[1, 2] * lowÃ[1, 2] + Ãup[1, 3] * lowÃ[1, 3] + Ãup[2, 3] * lowÃ[2, 3])
    Ãmix = Ãup * γd                             # Ã^m_l
    Fψ = γu * ∇ψ
    Sψ = R̃ * ψ / 8 + K^2 * ψ^5 / 12 - W̃ * ψ^(-7) / 8
    FQ = γu * ∇Q
    βgK = b1 * ∇K[1] + b2 * ∇K[2] + b3 * ∇K[3]
    SQ = Q * (7 * ψ^(-8) * W̃ / 8 + 5 * ψ^4 * K^2 / 12 + R̃ / 8) + ψ^5 * (βgK - dtK)
    σ1 = _trΓ(Ãmix, Γ, 1) + (2 / 3) * ψ^6 * ∇K[1]
    σ2 = _trΓ(Ãmix, Γ, 2) + (2 / 3) * ψ^6 * ∇K[2]
    σ3 = _trΓ(Ãmix, Γ, 3) + (2 / 3) * ψ^6 * ∇K[3]
    return SVector{20, T}(Fψ[1], Fψ[2], Fψ[3], Sψ, FQ[1], FQ[2], FQ[3], SQ,
                          Ãmix[1, 1], Ãmix[2, 1], Ãmix[3, 1], Ãmix[1, 2], Ãmix[2, 2], Ãmix[3, 2],
                          Ãmix[1, 3], Ãmix[2, 3], Ãmix[3, 3], σ1, σ2, σ3)
end

# Element residual (length NF·nl, field-major: Re[(f-1)·nl + a]). Generic in
# eltype(uloc) so it is reused for the Float64 residual and, under ForwardDiff
# Duals, for the element Jacobian. `wcol`/`Jicol`/`fdcol` are the element's columns
# of the precomputed weights / J⁻¹ / free data.
function _coupled_element_residual!(Re, uloc, tq::TensorQuadrature{3}, wcol, Jicol, fdcol)
    nl = tq.nl
    V = tq.V
    B = tq.B
    T = eltype(uloc)
    fill!(Re, zero(T))
    @inbounds for qf in 1:tq.nq
        Ji = Jicol[qf]
        # Field values at the Gauss point.
        ψ = zero(T); Q = zero(T); b1 = zero(T); b2 = zero(T); b3 = zero(T)
        for a in 1:nl
            v = V[qf, a]
            ψ += v * uloc[a]
            b1 += v * uloc[nl + a]
            b2 += v * uloc[2nl + a]
            b3 += v * uloc[3nl + a]
            Q += v * uloc[4nl + a]
        end
        β = SVector(b1, b2, b3)
        # Physical gradients.
        ∇ψ = _phys_grad(uloc, 0, qf, nl, B, Ji)
        ∇Q = _phys_grad(uloc, 4nl, qf, nl, B, Ji)
        gβ1 = _phys_grad(uloc, nl, qf, nl, B, Ji)
        gβ2 = _phys_grad(uloc, 2nl, qf, nl, B, Ji)
        gβ3 = _phys_grad(uloc, 3nl, qf, nl, B, Ji)
        dβ = SMatrix{3, 3, T}(gβ1[1], gβ2[1], gβ3[1], gβ1[2], gβ2[2], gβ3[2], gβ1[3], gβ2[3], gβ3[3])  # dβ[i,k]=∂_{x_k}β^i
        fd = fdcol[qf]
        γu = fd.γu; γd = fd.γd; Γ = fd.Γ; R̃ = fd.R; K = fd.K; ∇K = fd.gK
        # Operators at the iterate.
        M = _Mcov(dβ, Γ, b1, b2, b3)
        Ãup = (ψ^7 / (2 * Q)) * (_Lf(M, γu) - fd.u)
        lowÃ = _lower(Ãup, γd)
        W̃ = Ãup[1, 1] * lowÃ[1, 1] + Ãup[2, 2] * lowÃ[2, 2] + Ãup[3, 3] * lowÃ[3, 3] +
             2 * (Ãup[1, 2] * lowÃ[1, 2] + Ãup[1, 3] * lowÃ[1, 3] + Ãup[2, 3] * lowÃ[2, 3])
        βgK = b1 * ∇K[1] + b2 * ∇K[2] + b3 * ∇K[3]
        γu∇ψ = γu * ∇ψ
        γu∇Q = γu * ∇Q
        sH = R̃ * ψ / 8 + K^2 * ψ^5 / 12 - W̃ * ψ^(-7) / 8
        sL = Q * (7 * ψ^(-8) * W̃ / 8 + 5 * ψ^4 * K^2 / 12 + R̃ / 8) + ψ^5 * (βgK - fd.dtK)
        wq = wcol[qf]
        for a in 1:nl
            va = V[qf, a]
            ga = _basis_grad(qf, a, B, Ji)
            Re[a] += wq * (dot(ga, γu∇ψ) + sH * va)                         # rH (ψ)
            Re[4nl + a] += wq * (dot(ga, γu∇Q) + sL * va)                   # rL (Q)
            for c in 1:3                                                    # rM (β^c)
                lowLfw = _lower(_Lf(_Mw(c, ga, Γ, va), γu), γd)
                contractM = Ãup[1, 1] * lowLfw[1, 1] + Ãup[2, 2] * lowLfw[2, 2] + Ãup[3, 3] * lowLfw[3, 3] +
                            2 * (Ãup[1, 2] * lowLfw[1, 2] + Ãup[1, 3] * lowLfw[1, 3] + Ãup[2, 3] * lowLfw[2, 3])
                Re[c * nl + a] += wq * (contractM / 2 + (2 / 3) * ψ^6 * va * ∇K[c])
            end
        end
    end
    return Re
end

"""
    assemble_coupled_residual(U, dof, mesh, tq, w, Ji, P) → Vector

Global residual of the coupled XCTS system at the iterate `U` (length `NF·ndofs`,
field-major). `w`/`Ji`/`P` are the precomputed Gauss-point weights / `J⁻¹` / free
data (`gauss_weights`, `gauss_jacobian_inv`, `precompute_gauss`).
"""
function assemble_coupled_residual(U::AbstractVector{TU}, dof::DofHandler{3}, mesh::Mesh{3},
                                   tq::TensorQuadrature{3}, w, Ji, P) where {TU}
    nl = tq.nl
    ndofs = dof.ndofs
    l2g = dof.local2global
    nb = NF * nl
    R = zeros(TU, NF * ndofs)
    # Pass 1 (threaded over disjoint element chunks): compute each element's local
    # residual into its own column of `Reall`. Pass 2 (serial, fixed element order):
    # scatter into the global vector. Splitting compute (the expensive Gauss loop,
    # parallel) from scatter (cheap O(nl·Ne) adds, serial) keeps the global residual
    # BIT-IDENTICAL to the serial assembly — the floating-point add order per DOF is
    # unchanged — and therefore independent of the thread count.
    Reall = Matrix{TU}(undef, nb, mesh.Ne)
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{TU}(undef, nb)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                    end
                end
                _coupled_element_residual!(view(Reall, :, e), uloc, tq, view(w, :, e), view(Ji, :, e), view(P, :, e))
            end
        end
    end
    @inbounds for e in 1:mesh.Ne
        for a in 1:nl
            g = l2g[a, e]
            for f in 1:NF
                R[(f - 1) * ndofs + g] += Reall[(f - 1) * nl + a, e]
            end
        end
    end
    return R
end

# Packed 20-component state (ψ, ∇ψ, β, ∂β, Q, ∇Q) at a Gauss point from local DOFs.
@inline function _state_at(uloc, qf::Int, nl::Int, V, B, Ji)
    T = eltype(uloc)
    ψ = zero(T); Q = zero(T); b1 = zero(T); b2 = zero(T); b3 = zero(T)
    @inbounds for a in 1:nl
        v = V[qf, a]
        ψ += v * uloc[a]
        b1 += v * uloc[nl + a]; b2 += v * uloc[2nl + a]; b3 += v * uloc[3nl + a]
        Q += v * uloc[4nl + a]
    end
    ∇ψ = _phys_grad(uloc, 0, qf, nl, B, Ji)
    g1 = _phys_grad(uloc, nl, qf, nl, B, Ji)
    g2 = _phys_grad(uloc, 2nl, qf, nl, B, Ji)
    g3 = _phys_grad(uloc, 3nl, qf, nl, B, Ji)
    ∇Q = _phys_grad(uloc, 4nl, qf, nl, B, Ji)
    return SVector{20, T}(ψ, ∇ψ[1], ∇ψ[2], ∇ψ[3], b1, b2, b3,
                          g1[1], g2[1], g3[1], g1[2], g2[2], g3[2], g1[3], g2[3], g3[3],
                          Q, ∇Q[1], ∇Q[2], ∇Q[3])
end

# Add the test-(f) contraction of a flux/source output `o` (20) with test basis
# (va, ga) into the element-Jacobian column `col`, at the field-block rows.
@inline function _accum_test!(Je, col, nl, a, wq, va, ga, o)
    @inbounds begin
        Je[a, col]        += wq * (ga[1] * o[1] + ga[2] * o[2] + ga[3] * o[3] + va * o[4])         # ψ
        Je[nl + a, col]   += wq * (ga[1] * o[9] + ga[2] * o[10] + ga[3] * o[11] + va * o[18])      # β¹
        Je[2nl + a, col]  += wq * (ga[1] * o[12] + ga[2] * o[13] + ga[3] * o[14] + va * o[19])     # β²
        Je[3nl + a, col]  += wq * (ga[1] * o[15] + ga[2] * o[16] + ga[3] * o[17] + va * o[20])     # β³
        Je[4nl + a, col]  += wq * (ga[1] * o[5] + ga[2] * o[6] + ga[3] * o[7] + va * o[8])         # Q
    end
end

# Scatter a dense element block `Je` (nblk×nblk) into the global COO triplets at this
# element's fixed disjoint base offset (e-1)·nblk² (field-major block DOF map) — shared
# by both tangent backends, so the triplet layout (hence `sparse`'s result) is identical.
@inline function _scatter_tangent!(Ii, Jj, Vv, Je, e, nl, nblk, ndofs, l2g)
    pos = (e - 1) * nblk * nblk
    @inbounds for fj in 1:NF, b in 1:nl
        gcol = (fj - 1) * ndofs + l2g[b, e]
        jc = (fj - 1) * nl + b
        for fi in 1:NF, a in 1:nl
            pos += 1
            Ii[pos] = (fi - 1) * ndofs + l2g[a, e]
            Jj[pos] = gcol
            Vv[pos] = Je[(fi - 1) * nl + a, jc]
        end
    end
end

"""
    assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P) → SparseMatrixCSC

Coupled Jacobian by the POINTWISE TANGENT: at each Gauss point, ForwardDiff the
small flux/source map `_fluxsource` (20→20) w.r.t. the state, then assemble the
element block via basis contractions (the state depends linearly on the local DOFs
through `V` and the physical basis gradients). The AD is tiny (20 inputs, not 5nl)
so it compiles in seconds and avoids re-evaluating the operators per directional
derivative. Element-parallel over disjoint element chunks (per-chunk scratch
uloc/Je/ga/δO) with a fixed per-element COO base offset, so the result is
BIT-IDENTICAL regardless of thread count.
"""
function assemble_coupled_jacobian_tangent(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                           tq::TensorQuadrature{3}, w, Ji, P)
    nl = tq.nl
    ndofs = dof.ndofs
    l2g = dof.local2global
    nblk = NF * nl
    V = tq.V
    B = tq.B
    cap = nblk * nblk * mesh.Ne
    Ii = Vector{Int}(undef, cap)
    Jj = Vector{Int}(undef, cap)
    Vv = Vector{Float64}(undef, cap)
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{Float64}(undef, nblk)
            Je = Matrix{Float64}(undef, nblk, nblk)
            ga = Vector{SVector{3, Float64}}(undef, nl)
            δO = Matrix{Float64}(undef, 20, NF)        # δo for the 5 trial fields at one (qf, b)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                    end
                end
                fill!(Je, 0.0)
                Jicol = view(Ji, :, e); fdcol = view(P, :, e); wcol = view(w, :, e)
                for qf in 1:tq.nq
                    Jiq = Jicol[qf]
                    for a in 1:nl
                        ga[a] = _basis_grad(qf, a, B, Jiq)
                    end
                    s = _state_at(uloc, qf, nl, V, B, Jiq)
                    fd = fdcol[qf]
                    dG = ForwardDiff.jacobian(z -> _fluxsource(z, fd.γu, fd.γd, fd.Γ, fd.R, fd.K, fd.gK, fd.u, fd.dtK), s)
                    wq = wcol[qf]
                    for b in 1:nl
                        vb = V[qf, b]; gb = ga[b]
                        for gfld in 1:NF
                            vc = _SVALCOL[gfld]; gc = _SGRADCOL[gfld]
                            for k in 1:20
                                δO[k, gfld] = vb * dG[k, vc] + gb[1] * dG[k, gc[1]] + gb[2] * dG[k, gc[2]] + gb[3] * dG[k, gc[3]]
                            end
                        end
                        for a in 1:nl
                            va = V[qf, a]; gaa = ga[a]
                            for gfld in 1:NF
                                col = (gfld - 1) * nl + b
                                o = view(δO, :, gfld)
                                _accum_test!(Je, col, nl, a, wq, va, gaa, o)
                            end
                        end
                    end
                end
                _scatter_tangent!(Ii, Jj, Vv, Je, e, nl, nblk, ndofs, l2g)
            end
        end
    end
    return sparse(Ii, Jj, Vv, NF * ndofs, NF * ndofs)
end

# Exact background fields (ψ, βⁱ, Q=αψ) at a physical point, as a 5-tuple.
@inline function _exact_fields(m, x)
    ψ = conformal_factor(m, x)
    β = shift(m, x)
    return (ψ, β[1], β[2], β[3], lapse(m, x) * ψ)
end

# ∫ e² over the mesh by the solve's quadrature: `eᵀ M e` with the consistent mass matrix `M`
# (`HexCGSEM.assemble_mass`, `Vᵀ diag(w) V` an element), without assembling it. `M` has
# `(p + 1)⁶` triplets an element, 6.7·10⁹ for the p = 10 pair, about 360 GB while `sparse`
# builds it and 90 GB held through the solve, for the final relative norms alone. Per element
# on the threads, summed in element order (thread-count independent).
function _mnorm2(e::AbstractVector, dof::DofHandler{3}, mesh::Mesh{3}, tq::TensorQuadrature{3}, w)
    nl = tq.nl; l2g = dof.local2global; V = tq.V
    s = Vector{Float64}(undef, mesh.Ne)
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            el = Vector{Float64}(undef, nl)
            @inbounds for k in lo:hi
                for a in 1:nl
                    el[a] = e[l2g[a, k]]
                end
                acc = 0.0
                for q in 1:tq.nq
                    v = 0.0
                    for a in 1:nl
                        v += V[q, a] * el[a]
                    end
                    acc += w[q, k] * v^2
                end
                s[k] = acc
            end
        end
    end
    return sum(s)
end

# Embed a scalar `ndofs × ndofs` block matrix into the (f,f) diagonal block of the
# coupled `NF·ndofs` Jacobian (field-major), shifting its `findnz` indices by `off =
# (f-1)·ndofs`. Used for the ψ-block apparent-horizon reaction (off=0) and the Q-block
# lapse Robin matrix (off=4·ndofs).
function _embed_block(Jb::SparseMatrixCSC{Float64, Int}, n::Int, off::Int)
    I, J, V = findnz(Jb)
    return sparse(I .+ off, J .+ off, V, n, n)
end

# Jacobian rows of the Killing-horizon shift constraint  β^i − (Q/ψ³) s̃^i = 0  at
# the excision nodes (`gs` scalar DOFs, `ss` their conformal unit normals). Each β^i
# row (field i+1, global index i·ndofs+g) gets ∂/∂β^i = 1, ∂/∂Q = −s̃^i/ψ³,
# ∂/∂ψ = 3Q s̃^i/ψ⁴ — the cross-field coupling that makes the BC consistent with the
# solved (ψ,Q). Pairs with zeroing those rows of the assembled Jacobian.
function _shift_constraint_jac(U, gs::Vector{Int}, ss::Vector{SVector{3, Float64}}, ndofs::Int, n::Int)
    II = Int[]; JJ = Int[]; VV = Float64[]
    @inbounds for (k, g) in enumerate(gs)
        ψg = U[g]; Qg = U[4 * ndofs + g]; s = ss[k]
        for i in 1:3
            row = i * ndofs + g
            push!(II, row); push!(JJ, i * ndofs + g); push!(VV, 1.0)            # ∂/∂β^i
            push!(II, row); push!(JJ, 4 * ndofs + g); push!(VV, -s[i] / ψg^3)   # ∂/∂Q
            push!(II, row); push!(JJ, g); push!(VV, 3 * Qg * s[i] / ψg^4)       # ∂/∂ψ
        end
    end
    return sparse(II, JJ, VV, n, n)
end

# ---- Fixed lapse (standard XCTS) ----------------------------------------------------
# With `lapse = :fixed` the densitized lapse α̃ = αψ⁻⁶ is free data, not solved for. The
# five fields stay; each free Q row of the residual becomes the nodal equation
#     Q_k − α̃_k ψ_k⁷ = 0 ,
# so Q = αψ = α̃ψ⁷ at the nodes and Ã = (ψ⁷/2Q)(L̃β) = (1/2α̃)(L̃β) there: the Hamiltonian
# and momentum constraints are standard XCTS's, whose ψ⁻⁷ term has the sign that makes the
# solution unique, and the extended system's lapse equation (∂_t K = 0) is dropped.
#
# The rows are unweighted. Weighting them by ∫φ_g, to match the weak-form rows, made the
# far field's rows (∫φ_g is large in the compactified shell) dominate ½‖R‖² through ψ⁷'s
# second-order term, and Newton from the superposed pair's data stalled at its first
# step. The vector has `nper` DOFs per field (`ndofs`, or `n_indep` in the mortar-reduced
# space, where the rows go on independent DOFs only — a dependent DOF interpolates its
# masters, so the nodal equation cannot also hold there).
function _lapse_residual!(R::AbstractVector, U::AbstractVector, nper::Int,
                          ks::Vector{Int}, at::Vector{Float64})
    @inbounds for (i, k) in enumerate(ks)
        R[4 * nper + k] = U[4 * nper + k] - at[i] * U[k]^7
    end
    return R
end

# The densitized lapse α̃ = αψ⁻⁶ of the background at a point. (A top-level function:
# inside `solve_xcts` the keyword `lapse` shadows `lapse(m, x)`.)
_densitized_lapse(m, x) = lapse(m, x) * conformal_factor(m, x)^(-6)

# The rows of `_lapse_residual!`'s Jacobian: ∂/∂Q_k = 1, ∂/∂ψ_k = −7 α̃_k ψ_k⁶.
function _lapse_jac(U::AbstractVector, nper::Int, ks::Vector{Int}, at::Vector{Float64}, n::Int)
    II = Int[]; JJ = Int[]; VV = Float64[]
    @inbounds for (i, k) in enumerate(ks)
        row = 4 * nper + k
        push!(II, row); push!(JJ, row); push!(VV, 1.0)
        push!(II, row); push!(JJ, k); push!(VV, -7 * at[i] * U[k]^6)
    end
    return sparse(II, JJ, VV, n, n)
end

# The diagonal row mask of the lapse rows (1 on each replaced row).
function _lapse_mask(nper::Int, ks::Vector{Int}, n::Int)
    d = zeros(Float64, n)
    for k in ks
        d[4 * nper + k] = 1.0
    end
    return Diagonal(d)
end

# Zero, in place, the stored entries of the rows of `M` where `mask` is nonzero (their pattern
# stays): the first half of replacing those rows by BC rows, `M − D·M + A` with `D =
# Diagonal(mask)`, without the two full copies `D·M` and `M − D·M` make. The sum with `A` that
# follows drops the zeros, so the result is that expression's, bit for bit.
function _zero_rows!(M::SparseMatrixCSC, mask::AbstractVector)
    rows = rowvals(M); vals = nonzeros(M)
    Threads.@threads for j in 1:size(M, 2)
        @inbounds for k in nzrange(M, j)
            mask[rows[k]] != 0 && (vals[k] = zero(eltype(vals)))
        end
    end
    return M
end

# ---- Lagged LOR preconditioner ------------------------------------------------------
# Building the LOR preconditioner (assembly + ILU, both serial) dominates a matrix-free Newton
# step on a large mesh. The Jacobian is applied exactly either way, so a preconditioner from an
# earlier iterate only costs GMRES iterations, not Newton's convergence. `_lagged_solve`
# reuses the last one for up to `every` solves, and rebuilds at once — and solves again — when
# GMRES does not converge with a stale one.
mutable struct _LaggedPrec
    op::Any
    uses::Int
end
_LaggedPrec() = _LaggedPrec(nothing, 0)

#
# With `eta > 0` the Newton step is inexact: GMRES's relative tolerance is ‖r‖ (the current
# Newton residual, `rhs = −r`), capped at `eta` and never below `rtol`. Newton then still
# converges superlinearly, and the early steps — far from the root, where a 1e-12 solve is
# wasted — cost a fraction of the GMRES iterations.
#
# The memory between the solve's phases is returned before the next one: a full collection
# at every call, before the build and before GMRES. Each phase leaves garbage of its own size
# (the old preconditioner, the build's copies of the LOR operator, the last GMRES basis, 30 GB
# for the p = 10 pair), and the GC, left to itself, finds it only well after the next phase
# has allocated as much again. A collection costs about a second there, a Newton step about
# twenty minutes.
# On glibc the freed memory goes back to the system too (`malloc_trim`): the arrays below
# glibc's mmap threshold (32 MB at most, GMRES's basis vectors up to p = 6) are freed into
# its heap otherwise and stay resident.
const _MALLOC_TRIM = Ref{Union{Nothing, Bool}}(nothing)
function _reclaim!()
    GC.gc()
    if Sys.islinux() && _MALLOC_TRIM[] !== false
        try
            ccall(:malloc_trim, Cint, (Csize_t,), 0)
            _MALLOC_TRIM[] = true
        catch
            _MALLOC_TRIM[] = false                 # not glibc
        end
    end
    return nothing
end

# A new preconditioner in `lag`. The old one is dropped and collected before the new one is
# built, so that the two are never held at once (an ILU factor of the p = 10 pair is 74 GB),
# and the build's intermediates are collected before GMRES allocates its basis.
function _fresh_prec!(lag::_LaggedPrec, mkprec, U)
    lag.op = nothing
    _reclaim!()
    lag.op = mkprec(U)
    lag.uses = 0
    _reclaim!()
    return lag
end

function _lagged_solve(lag::_LaggedPrec, every::Integer, mkprec, U, apply!, rhs, n::Int;
                       rtol::Real, verbose::Bool, eta::Real = 0)
    fresh = false
    if lag.op === nothing || lag.uses >= every
        _fresh_prec!(lag, mkprec, U); fresh = true
    else
        _reclaim!()
    end
    lag.uses += 1
    rtol = eta > 0 ? max(rtol, min(eta, norm(rhs))) : rtol
    # The relative residual GMRES reached (one more apply; only when verbose).
    _rel(x) = (y = similar(rhs); apply!(y, x); norm(y - rhs) / norm(rhs))
    t = @elapsed x, st = matfree_gmres(apply!, rhs, n; N = lag.op, rtol = rtol, memory = 200)
    verbose && (@info "matfree-gmres" niter = st.niter solved = st.solved fresh rtol reached = _rel(x) seconds = t mem = _memgb();
                flush(stderr))
    if !st.solved && !fresh
        _fresh_prec!(lag, mkprec, U); lag.uses = 1
        t = @elapsed x, st = matfree_gmres(apply!, rhs, n; N = lag.op, rtol = rtol, memory = 200)
        verbose && (@info "matfree-gmres (rebuilt)" niter = st.niter solved = st.solved reached = _rel(x) seconds = t mem = _memgb();
                    flush(stderr))
    end
    return x
end

# ---- Mortar (non-conforming mesh) coupling for the field-major coupled vector ----
# The scalar constraint operator `C` (ndofs × n_indep, `u_full = C·u_indep`, from
# `build_constraints`) is applied per field — the coupled constraint is the
# block-diagonal `Ccpl = blockdiag(C, …, C)` (NF copies). These helpers apply
# `C`/`Cᵀ` block-by-block (never materializing the kron) and restrict a full vector
# to independent DOFs; `Ccpl` itself is built only for the Galerkin triple product
# `Ccplᵀ J Ccpl` in the reduced Jacobian.

# out(NF·ndofs) = Ccpl · x(NF·n_indep)   (lift independent → full, per field)
function _lift_fields!(out::AbstractVector, x::AbstractVector, C, ndofs::Int, n_indep::Int)
    @inbounds for f in 1:NF
        @views mul!(out[((f - 1) * ndofs + 1):(f * ndofs)], C, x[((f - 1) * n_indep + 1):(f * n_indep)])
    end
    return out
end

# out(NF·n_indep) = Ccplᵀ · y(NF·ndofs)   (project full → independent, per field)
function _project_fields!(out::AbstractVector, y::AbstractVector, Ct, ndofs::Int, n_indep::Int)
    @inbounds for f in 1:NF
        @views mul!(out[((f - 1) * n_indep + 1):(f * n_indep)], Ct, y[((f - 1) * ndofs + 1):(f * ndofs)])
    end
    return out
end

# Restrict a full coupled vector to independent DOFs per field. Exact (no projection):
# `C` is the identity on independent DOFs, so this just selects those rows.
function _restrict_fields(U::AbstractVector, indep::Vector{Int}, ndofs::Int, n_indep::Int)
    Uw = Vector{eltype(U)}(undef, NF * n_indep)
    @inbounds for f in 1:NF, (k, g) in enumerate(indep)
        Uw[(f - 1) * n_indep + k] = U[(f - 1) * ndofs + g]
    end
    return Uw
end

# ---- ILU-preconditioned GMRES linear solve (replaces the O(N²) direct LU) --------
# The coupled XCTS Jacobian is assembled cheaply (≈7% of a Newton step), but its
# direct sparse LU is the bottleneck (≈90%, and O(N²) fill-in in 3D). An incomplete
# LU of the free submatrix is a low-order/FD-style preconditioner that makes GMRES
# converge in ~10 iterations INDEPENDENT of resolution (the κ∝N⁴ spectral conditioning
# is absorbed by the preconditioner) — the standard SpEC/TwoPunctures approach.

# Krylov preconditioner operator: `mul!(y, P, x)` returns y = P⁻¹x ≈ A⁻¹x.
struct _PrecOp{F}
    f::F
    n::Int
end
Base.size(P::_PrecOp) = (P.n, P.n)
Base.size(P::_PrecOp, d::Integer) = d <= 2 ? P.n : 1
Base.eltype(::_PrecOp) = Float64
LinearAlgebra.mul!(y::AbstractVector, P::_PrecOp, x::AbstractVector) = (P.f(y, x); y)

# Solve the FREE system `Aff xf = bf` by ILU(τ)-preconditioned GMRES.
function _ilu_gmres_free(Aff::SparseMatrixCSC{Float64, Int}, bf::Vector{Float64};
                         rtol::Real = 1.0e-8, itmax::Integer = 400, τ::Real = 0.01,
                         memory::Integer = 100, verbose::Bool = false)
    F = ilu(Aff; τ = Float64(τ))
    Pop = _PrecOp((y, x) -> ldiv!(y, F, x), length(bf))
    xf, st = gmres(Aff, bf; N = Pop, ldiv = false, rtol = Float64(rtol), itmax = Int(itmax), memory = Int(memory))
    verbose && @info "ilu-gmres" niter = st.niter solved = st.solved
    return xf
end

# Full-space drop-in for `solve_dirichlet_lu` (homogeneous-Dirichlet Newton update):
# restrict to free DOFs, ILU-GMRES, scatter back.
function _solve_dirichlet_ilu_gmres(K::SparseMatrixCSC{Float64, Int}, b::AbstractVector{Float64},
                                    dirichlet::Dict{Int, Float64}, n::Int;
                                    rtol::Real = 1.0e-8, τ::Real = 0.01, verbose::Bool = false)
    isd = falses(n)
    for d in keys(dirichlet)
        isd[d] = true
    end
    free = findall(!, isd)
    xf = _ilu_gmres_free(K[free, free], collect(b[free]); rtol = rtol, τ = τ, verbose = verbose)
    x = zeros(Float64, n)
    @inbounds for (i, g) in enumerate(free)
        x[g] = xf[i]
    end
    return x
end

"""
    solve_xcts(m, mesh, p; q = p+2, inner_tags = (Int8(2),), outer_tags = (Int8(1),),
               compactified = true, tol = 1e-10, maxit = 50, verbose = false) → NamedTuple

Solve the full 5-field coupled XCTS system for the background `m` on `mesh` at
degree `p`. Inner excision Dirichlet from the analytic background; outer either the
compactified i⁰ values (ψ=1, β=0, Q=1) or, with `compactified=false`, the exact
background (finite-domain validation). Returns `(; U, result, relψ, relβ, relQ,
dof, tq)` with per-field mass-weighted relative L² errors versus the background.

With `horizon_bc = true` the excision faces carry the Cook–Pfeiffer θ = 0
apparent-horizon Robin condition on ψ instead of Dirichlet, with the extrinsic curvature
of the solved fields, so that at convergence the excision is a MOTS of the solution; the
excision sphere should be horizon-fitted. The excision-sphere centres are the hole
centres of the free data (`horizon_centers` overrides them); each excision node belongs
to the nearest centre.

`lapse_bc` sets the lapse Q = αψ at the excision when `horizon_bc = true`: `:neumann` (the
default) leaves Q free, so that the natural zero-flux condition ∂_s(αψ) = 0 holds;
`:dirichlet` pins Q to the background (exact for a single hole). Without `horizon_bc`, Q
is Dirichlet to the background.

With `shift_bc = true` the excision β carries the no-shear (Killing-horizon) condition
β^i = (Q/ψ³) s̃^i + v^i with v = −Vₐ − Ω⃗ₐ × (x − cₐ) for hole a, imposed by replacing the β
rows of the residual/Jacobian with that (ψ,Q)-coupled constraint. v is field-independent,
so it enters only the residual.

* With v = 0 the horizon is at rest: β⊥ = α, which the Kerr-Schild horizon satisfies
  exactly, so a horizon-fitted non-rotating solve recovers the background.
* Vₐ is the hole's velocity: `horizon_velocity`, one 3-vector per hole in the order of the
  centres, by default the free data's own (`velocity` in [`SuperposedKerrSchild`](@ref);
  zero for free data that record none). It is SpEC's corotating-frame condition seen from
  the inertial frame, and is needed for every moving hole, also when the centre of mass is
  at rest.
* Ω⃗ₐ is the horizon's angular velocity: `horizon_omega`, one 3-vector per hole;
  [`kerr_horizon_omega`](@ref)`(M, a⃗)` gives Kerr's, the right value for a spinning hole at
  rest (on a round excision sphere, which a spinning Kerr-Schild horizon is not, the solve
  then comes close to the background, not onto it). Corotating holes add the orbital
  angular velocity Ω₀. The older `spin_omega` about `spin_axis` sets Ω⃗ = −Ω_spin â for every
  hole (note the sign); pass one or the other.

`orbital_omega` is ignored: the frame is asymptotically inertial (β → 0 at i⁰), and orbital
motion goes into the holes' velocities.

`lapse` chooses the system. `:solved` (the default) is the EXTENDED system: Q is solved
from the lapse equation with ∂_t K of the free data (`mean_curvature_time_derivative`: zero
for holes at rest, −V·∇K for a moving one). `:fixed` is STANDARD XCTS: the densitized lapse
α̃ = αψ⁻⁶ is free data, taken from the background (`lapse(m, x) · conformal_factor(m,
x)⁻⁶`), and only the Hamiltonian and momentum constraints are solved; Q stays a field,
tied to ψ by the nodal equation Q = α̃ψ⁷ (`_lapse_residual!`), so every consumer of the
solution reads it as before (α = Q/ψ). For one exact hole the two agree. The extended
system can lose its solution at a turning point for strong data (Pfeiffer and York
2005), where the standard one is unique.

The matrix-free path's preconditioner (`loworder.jl`) and its Newton steps:

* `ilu_scale = true` factorizes it after scaling to unit diagonal, so that `ilu_tau` is a
  relative drop threshold (`1e-3` is what worked for the harmonic pair; the default is
  unscaled, as before).
* `precond_every` rebuilds it every that many Newton solves (default 1, every solve), and at
  once when GMRES does not converge with an older one (`_lagged_solve`).
* `lor_full = true` keeps the reaction terms and the couplings between fields, not only the
  principal part.
* `precond = :amg` replaces the incomplete LU by algebraic multigrid on the same LOR
  operator, with memory of order the operator's instead of the factor's fill: one
  smoothed-aggregation hierarchy per field, swept in block Gauss–Seidel order,
  `amg_cycles` V-cycles per application (3: on the pair at `p = 6` one cycle costs two more
  Newton steps), with the strength threshold `amg_theta` (0; `0.08` was worse).
  `ilu_tau` and `ilu_scale` then do not apply. See `build_loworder_preconditioner`.
* `gmres_eta > 0` makes the Newton steps inexact: GMRES stops at the relative tolerance ‖r‖,
  capped at `gmres_eta` and never below `gmres_rtol`.

`stall_steps > 0` stops Newton at the residual floor: once each of the last `stall_steps`
steps reduced ‖R‖ by less than `stall_factor` (0.9). Off by default; see `_newton_core`.
"""
function solve_xcts(m::SpacetimeMetrics.AbstractMetric, mesh::Mesh{3}, p::Integer;
                    q::Integer = p + 2, inner_tags = (Int8(2),), outer_tags = (Int8(1),),
                    horizon_bc::Bool = false, shift_bc::Bool = false, horizon_centers = nothing,
                    lapse_bc::Symbol = :neumann, lapse::Symbol = :solved,
                    horizon_omega = nothing, horizon_velocity = nothing, spin_omega::Real = 0.0, spin_axis = SVector(0.0, 0.0, 1.0),
                    orbital_omega::Real = 0.0, orbital_axis = SVector(0.0, 0.0, 1.0),
                    orbital_center = nothing,
                    compactified::Bool = true, tol::Real = 1.0e-10, maxit::Integer = 50,
                    verbose::Bool = false, init::Symbol = :flat,
                    u0::Union{Nothing, AbstractVector} = nothing,
                    globalization::Symbol = :linesearch,
                    gmres_rtol::Real = 1.0e-8, linear::Symbol = :matrix_free, ilu_tau::Real = 0.01,
                    ilu_scale::Bool = false, precond_every::Integer = 1, lor_full::Bool = false, gmres_eta::Real = 0,
                    precond::Symbol = :ilu, amg_theta::Real = 0.0, amg_cycles::Integer = 3,
                    stall_steps::Integer = 0, stall_factor::Real = 0.9,
                    mortar::Bool = false,
                    C::Union{Nothing, SparseMatrixCSC{Float64, Int}} = nothing,
                    indep::Union{Nothing, Vector{Int}} = nothing)
    orbital_omega != 0 && @warn "solve_xcts: `orbital_omega` is deprecated and IGNORED. The " *
        "compactified-i⁰ domain uses the asymptotically-inertial frame (β→0 at i⁰), in which a " *
        "global corotation (SpEC's β→Ω₀×r) is not representable. Supply orbital motion via per-hole " *
        "boost velocities instead; use `horizon_omega` for intrinsic horizon spin." maxlog=1
    lapse in (:solved, :fixed) ||
        throw(ArgumentError("lapse must be :solved (extended XCTS) or :fixed (standard XCTS, " *
                            "the densitized lapse from the background), got :$lapse"))
    fixed_lapse = lapse === :fixed

    refel = ReferenceElement(Float64, p)
    qr = QuadratureRule(refel, q)
    tq = TensorQuadrature(refel, qr, Val(3))
    dof = DofHandler(mesh, p)
    ndofs = dof.ndofs

    # Mortar constraint operator (non-conforming mesh): `u_full = C·u_indep`. Either
    # passed in precomputed (the campaign builds it once for its fixed mesh), built
    # here when `mortar=true`, or absent for a conforming mesh. `Cmat === nothing`
    # (conforming, or a non-conforming mesh that turned out aligned) takes the original
    # full-space path — bit-identical to before.
    (C !== nothing && indep === nothing) &&
        throw(ArgumentError("solve_xcts: pass both `C` and `indep`, or neither"))
    Cmat, indepv = C !== nothing ? (C, indep) :
                   mortar ? build_constraints(dof, mesh, refel) :
                   (nothing, collect(1:ndofs))

    w = gauss_weights(mesh, tq)
    Ji = gauss_jacobian_inv(mesh, tq)
    function freedata(x)
        return CoupledFreeData(inverse_conformal_metric(m, x), conformal_metric(m, x),
                               conformal_christoffel(m, x), conformal_ricci_scalar(m, x),
                               mean_curvature(m, x),
                               ForwardDiff.gradient(y -> mean_curvature(m, y), SVector{3, Float64}(x)),
                               conformal_time_derivative(m, x),
                               fixed_lapse ? 0.0 : mean_curvature_time_derivative(m, x))   # only the lapse equation uses ∂_t K
    end
    P = precompute_gauss(mesh, tq, freedata)
    verbose && (@info "solve_xcts: free data" mem = _memgb(); flush(stderr))

    coords = dof_coords(dof, mesh, refel)
    finite = [all(isfinite, x) for x in coords]

    # Apparent-horizon (Cook–Pfeiffer Eq. 48, θ=0) Robin BC on the ψ-block at the excision
    # faces, using the SOLVED extrinsic curvature: J̃ = h̃ⁱʲKᵢⱼ with Kᵢⱼ from the solved
    # Ã = (ψ⁷/2Q)L̃β (the H̃ term stays background — γ̃ is fixed free data). The boundary load
    # is added to the ψ rows of the residual; its Jacobian couples the ψ-rows to the element's
    # (ψ,β,Q) DOFs (J̃ depends on ∂β) and is added to the full Jacobian below. At convergence the
    # excision is a true MOTS of the constructed solution (Θ→0), unlike the frozen-background BC.
    hcache = horizon_bc ?
        (horizon_centers === nothing ?
            horizon_solved_cache(m, dof, mesh, refel, qr; tags = inner_tags) :
            horizon_solved_cache(m, dof, mesh, refel, qr; centers = horizon_centers, tags = inner_tags)) :
        nothing

    # No-shear (Killing-horizon) shift BC: replace the inner β Dirichlet with the
    # Cook–Pfeiffer condition β^i = (Q/ψ³) s̃^i + v^i, in the inertial frame:
    #   v = −Vₐ − Ω⃗ₐ × (x−cₐ)
    # for the excision node's hole a (nearest centre cₐ). With v = 0 the normal part is β⊥ = α =
    # Q/ψ (s̃ = background conformal unit normal): a horizon at rest; the Kerr-Schild horizon
    # satisfies it exactly (at r=2M), so a horizon-fitted non-rotating solve recovers the
    # background.
    #   −Vₐ: the hole moves at Vₐ (`horizon_velocity`, else the free data's velocities). This is
    #     SpEC's corotating-frame condition (holes at rest, β_corot = αs + spin) seen from the
    #     inertial frame, β = β_corot − Ω₀ × x, with Ω₀ × cₐ = Vₐ; a horizon moving at Vₐ has
    #     the null generator ∂_t + Vₐ = αn + β + Vₐ ∝ α(n + s). It has a normal part (β⊥ = α −
    #     Vₐ·s) and a tangential one, the projection of a constant vector, conformal Killing on
    #     the round sphere ⇒ no shear.
    #   −Ω⃗ₐ × (x−cₐ): intrinsic horizon spin of hole a about its centre, from `horizon_omega` (or
    #     −Ω_spin â for all holes from the older `spin_omega`/`spin_axis`); a rigid rotation, no
    #     shear. The sign is Kerr's: a Kerr-Schild hole with spin a⃗ has β = αs − Ω⃗_H × (x−c) on
    #     its horizon, Ω⃗_H = `kerr_horizon_omega(M, a⃗)`. Corotating holes add Ω₀ to Ω⃗ₐ (the rest
    #     of SpEC's −Ω₀ × x about cₐ); irrotational ones do not.
    # v is field-independent, so the constraint enters only the residual (the Jacobian rows are
    # the (ψ,Q)-coupled ∂/∂β,∂/∂Q,∂/∂ψ of β^i−(Q/ψ³)s̃^i; v drops out).
    #
    # The outer boundary is β→0 at i⁰, the asymptotically-INERTIAL frame: a global frame rotation
    # (SpEC's β→Ω₀×r at a finite outer boundary, Cook–Pfeiffer Eq. 16b) is not representable.
    # Orbital motion therefore lives in the holes' velocities (free data and Vₐ above);
    # `orbital_omega` is deprecated/ignored (see the warning in the signature).
    shift_g = Int[]
    shift_s = SVector{3, Float64}[]
    shift_vtan = SVector{3, Float64}[]
    if shift_bc
        cs = horizon_centers === nothing ? _default_centers(m) :
             [SVector{3, Float64}(c) for c in horizon_centers]
        Ωs = _horizon_omegas(horizon_omega, spin_omega, spin_axis, length(cs))
        Vs = _horizon_velocities(horizon_velocity, m, length(cs))
        append!(shift_g, boundary_dofs(dof, mesh; tags = inner_tags))
        ss, vs = _shift_bc_data(m, coords, shift_g, cs, Ωs, Vs)
        append!(shift_s, ss)                    # append, not rebind: closures below capture these
        append!(shift_vtan, vs)
    end

    dir = Dict{Int, Float64}()
    # ψ (field 1) is free under the horizon Robin BC; β (2,3,4) under the no-shear shift BC; the
    # lapse Q (field 5) under `lapse_bc`: `:neumann` (default, Cook–Pfeiffer Eq. 59) leaves Q
    # un-pinned so the natural zero-flux ∂_s(αψ)=0 holds and the lapse can respond to the
    # companion's tidal field; `:dirichlet` pins Q to the background (exact for a single hole,
    # but ties the binary lapse to the unphysical superposed background). Anything not excised
    # here keeps Dirichlet-to-background at the excision.
    lapse_bc in (:neumann, :dirichlet) ||
        throw(ArgumentError("lapse_bc must be :neumann or :dirichlet, got :$lapse_bc"))
    neumann_lapse = horizon_bc && lapse_bc === :neumann
    innerfields = Tuple(f for f in 1:NF
                        if !(horizon_bc && f == 1) && !(shift_bc && 2 <= f <= 4) && !(neumann_lapse && f == 5))
    for g in boundary_dofs(dof, mesh; tags = inner_tags)
        fields = _exact_fields(m, coords[g])
        for f in innerfields
            dir[gidx(f, g, ndofs)] = fields[f]
        end
    end
    for g in boundary_dofs(dof, mesh; tags = outer_tags)
        fields = compactified ? (1.0, 0.0, 0.0, 0.0, 1.0) : _exact_fields(m, coords[g])
        for f in 1:NF
            dir[gidx(f, g, ndofs)] = fields[f]
        end
    end

    # Fixed lapse: the densitized lapse α̃ = αψ⁻⁶ of the background at every free Q node.
    # On the Dirichlet nodes the background values already satisfy Q = α̃ψ⁷.
    _atilde(g) = _densitized_lapse(m, coords[g])
    lapse_k = fixed_lapse ? [g for g in 1:ndofs if finite[g] && !haskey(dir, gidx(5, g, ndofs))] : Int[]
    lapse_a = Float64[_atilde(g) for g in lapse_k]

    function residual(U)
        R = assemble_coupled_residual(U, dof, mesh, tq, w, Ji, P)
        horizon_bc && (@views R[1:ndofs] .+= horizon_solved_load(hcache, U, ndofs))
        if shift_bc
            @inbounds for (k, g) in enumerate(shift_g)
                c = U[4 * ndofs + g] / U[g]^3        # Q/ψ³
                s = shift_s[k]; v = shift_vtan[k]
                for i in 1:3
                    R[i * ndofs + g] = U[i * ndofs + g] - c * s[i] - v[i]
                end
            end
        end
        fixed_lapse && _lapse_residual!(R, U, ndofs, lapse_k, lapse_a)
        return R
    end

    # Initial guess: an explicit `u0` (e.g. a previous solution in a CONTINUATION
    # over the same fixed mesh — M7) takes precedence; otherwise `:flat` (ψ≡1, β≡0,
    # Q≡1) or `:seed` (the superposed background everywhere). `:seed` is far better
    # for strong/close binaries — the superposition nearly satisfies the constraints,
    # so Newton from flat may stall. The Dirichlet values are imposed on top.
    U0 = zeros(Float64, NF * ndofs)
    if u0 !== nothing
        length(u0) == NF * ndofs ||
            throw(ArgumentError("u0 has length $(length(u0)), expected NF*ndofs = $(NF * ndofs)"))
        copyto!(U0, u0)
    elseif init === :seed
        for g in 1:ndofs
            if finite[g]
                fv = _exact_fields(m, coords[g])
                for f in 1:NF
                    U0[(f - 1) * ndofs + g] = fv[f]
                end
            else
                U0[g] = 1.0
                U0[4 * ndofs + g] = 1.0
            end
        end
    else
        U0[1:ndofs] .= 1.0
        U0[(4 * ndofs + 1):(5 * ndofs)] .= 1.0
    end
    for (d, v) in dir
        U0[d] = v
    end

    n = NF * ndofs
    zerodir = Dict{Int, Float64}(d => 0.0 for d in keys(dir))

    # Linear solver. `:matrix_free` (default): never assemble the O((p+1)⁶) coupled Jacobian —
    # apply it (and its transpose) via the pointwise tangent, GMRES-preconditioned by the sparse
    # low-order-refined operator (`loworder.jl`); this is the production path and the only one that
    # scales to high p on modest memory. `:ilu_gmres` / `:lu` ASSEMBLE the full Jacobian (ILU-GMRES
    # or direct UMFPACK) and are kept for small single-BH validation (`:lu` → machine precision).
    linear in (:lu, :ilu_gmres, :matrix_free) ||
        throw(ArgumentError("linear must be :lu, :ilu_gmres, or :matrix_free, got :$linear"))
    precond in (:ilu, :amg) || throw(ArgumentError("precond must be :ilu or :amg, got :$precond"))
    (precond === :amg && linear !== :matrix_free) &&
        throw(ArgumentError("precond = :amg preconditions the matrix-free path (`linear = :matrix_free`) only; " *
                            "the assembled paths factor the Jacobian itself"))
    amg_opts = (; precond, amg_theta, amg_cycles)
    precond_solve = (linear === :ilu_gmres) ?
        ((Aff, rhs) -> _ilu_gmres_free(Aff, rhs; rtol = gmres_rtol, τ = ilu_tau, verbose = verbose)) : nothing
    _full_lin(KJ, b, zd, nn) = linear === :ilu_gmres ?
        _solve_dirichlet_ilu_gmres(KJ, b, zd, nn; rtol = gmres_rtol, τ = ilu_tau, verbose = verbose) :
        solve_dirichlet_lu(KJ, b, zd, nn)

    # Shift-BC β-row mask (used by both the assembled Jacobian wrapper and the matrix-free apply).
    shift_rowmask = zeros(Float64, n)
    if shift_bc
        for g in shift_g, i in 1:3
            shift_rowmask[i * ndofs + g] = 1.0
        end
    end
    Lmask = _lapse_mask(ndofs, lapse_k, n)
    # BC modification of a sparse bulk operator M (matches the residual's BCs): add the
    # apparent-horizon Robin Jacobian (ψ-rows coupled to (ψ,β,Q) via J̃(∂β)), then replace the
    # excision β rows with the Killing-horizon shift constraint, and with a fixed lapse the
    # free Q rows with the nodal Q = α̃ψ⁷ rows. Cheap — boundary/algebraic.
    # `M` is the caller's own: the replaced rows are zeroed in place, and the replacement rows
    # (small) added at once, which is `M − Dmask·M + S` and then `− Lmask·M + L` bit for bit
    # (the masks' rows are disjoint fields, and S and L live on their own rows only) without
    # their full copies of the operator (16 GB each for the LOR operator at p = 10).
    _bc_modify(M, U) = begin
        horizon_bc && (M = M + horizon_solved_jac(hcache, U, ndofs, n))
        if shift_bc || fixed_lapse
            shift_bc && _zero_rows!(M, shift_rowmask)
            fixed_lapse && _zero_rows!(M, Lmask.diag)
            A = shift_bc ? _shift_constraint_jac(U, shift_g, shift_s, ndofs, n) : nothing
            fixed_lapse && (L = _lapse_jac(U, ndofs, lapse_k, lapse_a, n); A = A === nothing ? L : A + L)
            M = M + A
        end
        M
    end

    if linear === :matrix_free
        # `jacobian(U)` returns a lightweight forward/adjoint operator (NamedTuple), never a matrix:
        # `fwd(v) = J·v`, `adj(x) = Jᵀ·x`, full-space, BCs included (bulk matrix-free; the cheap
        # sparse horizon/shift Jacobians applied around it, consistent with the assembled path).
        # Per-element JVP/VJP output scratch, allocated ONCE per solve and reused across every matvec
        # (separate buffers so a forward and adjoint apply never share storage); avoids a ~O(n)
        # allocation per GMRES iteration. Sized NF·nl·Ne (the local-DOF layout `_bulk_jvp!` fills).
        _jvp_scratch = Matrix{Float64}(undef, NF * tq.nl, mesh.Ne)
        _vjp_scratch = Matrix{Float64}(undef, NF * tq.nl, mesh.Ne)
        # The pointwise tangent's cache, one per solve, refilled in place at every iterate: an
        # old cache is never beside the new one (26 GB each for the p = 10 pair). An operator
        # applied after a later `jacobian` call would read the later iterate's tangent, so it
        # refuses (`dggen`).
        dgref = Ref{Matrix{SMatrix{20, 20, Float64, 400}}}()
        dggen = Ref(0)
        # Buffers of the in-place applies (`fwd!`, `adj!`): a BC product, added afterwards as
        # `y .+= A * v` added it, and the adjoint's masked copy of its argument.
        bctmp = Vector{Float64}(undef, n)
        adjtmp = Vector{Float64}(undef, n)
        jacobian = function (U)
            Hsp = horizon_bc ? horizon_solved_jac(hcache, U, ndofs, n) : nothing
            Ssp = shift_bc ? _shift_constraint_jac(U, shift_g, shift_s, ndofs, n) : nothing
            Lsp = fixed_lapse ? _lapse_jac(U, ndofs, lapse_k, lapse_a, n) : nothing
            isassigned(dgref) || (dgref[] = Matrix{SMatrix{20, 20, Float64, 400}}(undef, tq.nq, mesh.Ne))
            dgc = dgref[]
            gen = (dggen[] += 1)
            tdg = @elapsed precompute_dg!(dgc, U, dof, mesh, tq, Ji, P)   # dG once per iterate (matvec-invariant)
            verbose && (@info "dG cache" seconds = tdg mem = _memgb(); flush(stderr))
            current() = dggen[] == gen ||
                error("solve_xcts: a Jacobian operator applied after a later iterate refilled the dG cache")
            # y = J·v, in place (`y` is overwritten; full space, BCs included)
            fwd! = function (y, v)
                current()
                _bulk_jvp!(y, U, v, dof, mesh, tq, w, Ji, P; dg = dgc, scratch = _jvp_scratch)
                Hsp === nothing || (mul!(bctmp, Hsp, v); y .+= bctmp)
                if shift_bc
                    @inbounds for g in shift_g, i in 1:3
                        y[i * ndofs + g] = 0.0
                    end
                    mul!(bctmp, Ssp, v); y .+= bctmp
                end
                if fixed_lapse
                    @inbounds for g in lapse_k
                        y[4 * ndofs + g] = 0.0
                    end
                    mul!(bctmp, Lsp, v); y .+= bctmp
                end
                return y
            end
            # y = Jᵀ·x, in place
            adj! = function (y, x)
                current()
                xm = copyto!(adjtmp, x)
                if shift_bc
                    @inbounds for g in shift_g, i in 1:3
                        xm[i * ndofs + g] = 0.0
                    end
                end
                if fixed_lapse
                    @inbounds for g in lapse_k
                        xm[4 * ndofs + g] = 0.0
                    end
                end
                _bulk_vjp!(y, U, xm, dof, mesh, tq, w, Ji, P; dg = dgc, scratch = _vjp_scratch)
                Hsp === nothing || (mul!(bctmp, transpose(Hsp), xm); y .+= bctmp)
                Ssp === nothing || (mul!(bctmp, transpose(Ssp), x); y .+= bctmp)
                Lsp === nothing || (mul!(bctmp, transpose(Lsp), x); y .+= bctmp)
                return y
            end
            fwd = v -> fwd!(Vector{Float64}(undef, n), v)
            adj = x -> adj!(Vector{Float64}(undef, n), x)
            return (; U = U, fwd = fwd, adj = adj, fwd! = fwd!, adj! = adj!)
        end
    else
        jacobian = U -> assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P)
        # Assembled BC Jacobians, consistent with the residual's boundary load / β-row replacement.
        if horizon_bc || shift_bc || fixed_lapse
            base_jac = jacobian
            jacobian = U -> _bc_modify(base_jac(U), U)
        end
    end
    linsolve = (KJ, b) -> _full_lin(KJ, b, zerodir, n)   # assembled paths (matrix-free overrides below)

    # Keep ψ (block 1) and Q (block 5) positive; β may be negative.
    function admissible(U)
        @inbounds for g in 1:ndofs
            (U[g] > 0 && U[4 * ndofs + g] > 0) || return false
        end
        return true
    end

    # Globalization. `:linesearch` (default) = backtracking line search. `:dogleg` =
    # trust-region Powell dogleg on ½‖R‖² — the robust method for the stalling
    # strong-field binary: when the full Newton step would increase the residual (where
    # the line search collapses) it rotates toward steepest descent instead.
    globalization in (:linesearch, :dogleg) ||
        throw(ArgumentError("globalization must be :linesearch or :dogleg, got :$globalization"))
    use_dogleg = globalization === :dogleg

    verbose && (@info "solve_xcts: set up" n mem = _memgb(); flush(stderr))
    if Cmat === nothing
        ls, lop = linsolve, nothing
        if linear === :matrix_free
            freeidx = findall(d -> !haskey(dir, d), 1:n)
            _emb(x) = (xf = zeros(Float64, n); @inbounds for (i, g) in enumerate(freeidx); xf[g] = x[i]; end; xf)
            _Jf(KJ, x) = KJ.fwd(_emb(x))[freeidx]
            _Jtf(KJ, x) = KJ.adj(_emb(x))[freeidx]
            # GMRES's apply, `_Jf` without its three temporaries a call: a solve's 400 applies
            # would otherwise leave GBs of garbage each, for the GC to find late.
            xfbuf = zeros(Float64, n); yfbuf = Vector{Float64}(undef, n)
            _Jf!(y, KJ, x) = begin
                fill!(xfbuf, 0.0)
                @inbounds for (i, g) in enumerate(freeidx)
                    xfbuf[g] = x[i]
                end
                KJ.fwd!(yfbuf, xfbuf)
                @inbounds for (i, g) in enumerate(freeidx)
                    y[i] = yfbuf[g]
                end
                y
            end
            _mkprec(U) = build_loworder_preconditioner(U, dof, mesh, refel, freedata;
                             bc_modify = M -> _bc_modify(M, U), free = freeidx, τ = ilu_tau,
                             scale = ilu_scale, full = lor_full, verbose = verbose, amg_opts...)
            lag = _LaggedPrec()
            _solvef(KJ, rhs) = _lagged_solve(lag, precond_every, _mkprec, KJ.U, (y, x) -> _Jf!(y, KJ, x),
                                             rhs, length(freeidx); rtol = gmres_rtol, verbose = verbose, eta = gmres_eta)
            ls = (KJ, b) -> _emb(_solvef(KJ, b[freeidx]))
            lop = u -> (KJ = jacobian(u); (; applyJ = x -> _Jf(KJ, x), applyJt = x -> _Jtf(KJ, x),
                                           newton_solve = rhs -> _solvef(KJ, rhs)))
        end
        res = _newton_core(n, dir, residual, jacobian, U0;
                           tol = tol, maxit = maxit, posfloor = nothing, αmin = 1 // 1024,
                           verbose = verbose, linsolve = ls, admissible = admissible,
                           dogleg = use_dogleg, precond_solve = precond_solve, linop = lop,
                           stall_steps, stall_factor)
    else
        # Mortar reduction: run Newton in the INDEPENDENT coupled space (NF·n_indep),
        # reusing the full-space `residual`/`jacobian` assemblers wrapped by the
        # per-field constraint. Reduced residual = Ccplᵀ·R(Ccpl·Uw); reduced Jacobian
        # = Ccplᵀ·J·Ccpl (still non-symmetric ⇒ ILU-GMRES or UMFPACK LU on the free DOFs).
        nind = length(indepv)
        nw = NF * nind
        Ct = transpose(Cmat)
        Ccpl = blockdiag(ntuple(_ -> Cmat, NF)...)
        colof = Dict(g => k for (k, g) in enumerate(indepv))
        # Invariant: no Dirichlet (excision / i⁰) DOF is a mortar slave — the only
        # non-conforming seams are interior. Violation ⇒ pin an eliminated DOF.
        dir_w = Dict{Int, Float64}()
        for (gcpl, v) in dir
            f = (gcpl - 1) ÷ ndofs + 1
            g = (gcpl - 1) % ndofs + 1
            haskey(colof, g) ||
                throw(ArgumentError("solve_xcts: boundary DOF $g is a mortar slave (eliminated); " *
                                    "the excision / i⁰ boundary must not lie on a non-conforming seam"))
            dir_w[(f - 1) * nind + colof[g]] = v
        end
        zerodir_w = Dict{Int, Float64}(d => 0.0 for d in keys(dir_w))
        U0_w = _restrict_fields(U0, indepv, ndofs, nind)
        # Fixed lapse: the nodal rows go on the reduced space's free INDEPENDENT Q DOFs,
        # replacing the projected rows there (a dependent DOF interpolates its masters, so
        # its own nodal equation cannot also hold; `C` is the identity on independent DOFs,
        # so Uw[k] is the field's value at node indepv[k]).
        lapse_kw = fixed_lapse ?
            [k for (k, g) in enumerate(indepv) if finite[g] && !haskey(dir_w, 4 * nind + k)] : Int[]
        lapse_aw = Float64[_atilde(indepv[k]) for k in lapse_kw]
        Lmask_w = _lapse_mask(nind, lapse_kw, nw)
        residual_w = function (Uw)
            Uf = zeros(Float64, n)
            _lift_fields!(Uf, Uw, Cmat, ndofs, nind)
            Rw = _project_fields!(zeros(eltype(Uf), nw), residual(Uf), Ct, ndofs, nind)
            fixed_lapse && _lapse_residual!(Rw, Uw, nind, lapse_kw, lapse_aw)
            return Rw
        end
        admissible_w = function (Uw)
            @inbounds for k in 1:nind
                (Uw[k] > 0 && Uw[4 * nind + k] > 0) || return false
            end
            return true
        end
        _liftw(Uw) = (Uf = zeros(Float64, n); _lift_fields!(Uf, Uw, Cmat, ndofs, nind); Uf)
        if linear === :matrix_free
            # Reduced matrix-free operator: (Ccplᵀ J Ccpl) applied without assembling J. `jacobian_w`
            # returns the FULL-space forward/adjoint op at Uf = Ccpl·Uw; the reduced applies wrap it
            # with Ccpl / Ccplᵀ and restrict to the reduced free DOFs. LOR reduced likewise.
            # With a fixed lapse the reduced operator is (I − D)·Ccplᵀ J Ccpl + L_w: the reduced
            # lapse rows replace the projected ones (`Lw` carried in the operator).
            jacobian_w = Uw -> (KJ = jacobian(_liftw(Uw));
                                fixed_lapse ? (; KJ..., Lw = _lapse_jac(Uw, nind, lapse_kw, lapse_aw, nw)) : KJ)
            free_w = findall(d -> !haskey(dir_w, d), 1:nw)
            _embw(x) = (xw = zeros(Float64, nw); @inbounds for (i, g) in enumerate(free_w); xw[g] = x[i]; end; xw)
            _projw(yf) = (yw = zeros(Float64, nw); _project_fields!(yw, yf, Ct, ndofs, nind); yw)
            _Jfw(KJ, x) = begin
                xw = _embw(x)
                y = _projw(KJ.fwd(_liftw(xw)))
                if fixed_lapse
                    @inbounds for k in lapse_kw
                        y[4 * nind + k] = 0.0
                    end
                    y .+= KJ.Lw * xw
                end
                y[free_w]
            end
            _Jtfw(KJ, x) = begin
                xw = _embw(x)
                xm = fixed_lapse ? xw - Lmask_w * xw : xw
                y = _projw(KJ.adj(_liftw(xm)))
                fixed_lapse && (y .+= transpose(KJ.Lw) * xw)
                y[free_w]
            end
            # GMRES's apply, `_Jfw` in buffers (as `_Jf!`)
            wbuf1 = zeros(Float64, nw); wbuf2 = zeros(Float64, nw); wbuf3 = Vector{Float64}(undef, nw)
            fbuf1 = zeros(Float64, n); fbuf2 = Vector{Float64}(undef, n)
            _Jfw!(y, KJ, x) = begin
                xw = fill!(wbuf1, 0.0)
                @inbounds for (i, g) in enumerate(free_w)
                    xw[g] = x[i]
                end
                _lift_fields!(fbuf1, xw, Cmat, ndofs, nind)
                KJ.fwd!(fbuf2, fbuf1)
                yw = fill!(wbuf2, 0.0)
                _project_fields!(yw, fbuf2, Ct, ndofs, nind)
                if fixed_lapse
                    @inbounds for k in lapse_kw
                        yw[4 * nind + k] = 0.0
                    end
                    mul!(wbuf3, KJ.Lw, xw); yw .+= wbuf3
                end
                @inbounds for (i, g) in enumerate(free_w)
                    y[i] = yw[g]
                end
                y
            end
            _mkprecw(Uf) = build_loworder_preconditioner(Uf, dof, mesh, refel, freedata;
                               bc_modify = M -> _bc_modify(M, Uf), Ccpl = Ccpl, free = free_w, τ = ilu_tau,
                               scale = ilu_scale, full = lor_full, verbose = verbose, amg_opts...)
            lagw = _LaggedPrec()
            _solvefw(KJ, rhs) = _lagged_solve(lagw, precond_every, _mkprecw, KJ.U, (y, x) -> _Jfw!(y, KJ, x),
                                              rhs, length(free_w); rtol = gmres_rtol, verbose = verbose, eta = gmres_eta)
            linsolve_w = (KJ, b) -> _embw(_solvefw(KJ, b[free_w]))
            linop_w = uw -> (KJ = jacobian_w(uw); (; applyJ = x -> _Jfw(KJ, x), applyJt = x -> _Jtfw(KJ, x),
                                                   newton_solve = rhs -> _solvefw(KJ, rhs)))
        else
            jacobian_w = Uw -> begin
                Jw = sparse(transpose(Ccpl) * jacobian(_liftw(Uw)) * Ccpl)
                fixed_lapse ? Jw - Lmask_w * Jw + _lapse_jac(Uw, nind, lapse_kw, lapse_aw, nw) : Jw
            end
            linsolve_w = (KJ, b) -> _full_lin(KJ, b, zerodir_w, nw)
            linop_w = nothing
        end
        res_w = _newton_core(nw, dir_w, residual_w, jacobian_w, U0_w;
                             tol = tol, maxit = maxit, posfloor = nothing, αmin = 1 // 1024,
                             verbose = verbose, linsolve = linsolve_w, admissible = admissible_w,
                             dogleg = use_dogleg, precond_solve = precond_solve, linop = linop_w,
                             stall_steps, stall_factor)
        Uf = zeros(Float64, n)
        _lift_fields!(Uf, res_w.u, Cmat, ndofs, nind)
        res = NewtonResult(Uf, res_w.converged, res_w.iters, res_w.rnorm, res_w.history)
    end

    # Per-field relative L² versus the background (finite DOFs; i⁰ carries Dirichlet).
    exψ = ones(ndofs); exβ1 = zeros(ndofs); exβ2 = zeros(ndofs); exβ3 = zeros(ndofs); exQ = ones(ndofs)
    for g in 1:ndofs
        if finite[g]
            f = _exact_fields(m, coords[g])
            exψ[g], exβ1[g], exβ2[g], exβ3[g], exQ[g] = f
        end
    end
    U = res.u
    mn2(e) = _mnorm2(e, dof, mesh, tq, w)
    relψ = sqrt(mn2(U[1:ndofs] - exψ) / mn2(exψ))
    relQ = sqrt(mn2(U[(4 * ndofs + 1):(5 * ndofs)] - exQ) / mn2(exQ))
    βnum = mn2(U[(ndofs + 1):(2 * ndofs)] - exβ1) + mn2(U[(2 * ndofs + 1):(3 * ndofs)] - exβ2) +
           mn2(U[(3 * ndofs + 1):(4 * ndofs)] - exβ3)
    βden = mn2(exβ1) + mn2(exβ2) + mn2(exβ3)
    relβ = sqrt(βnum / βden)

    return (; U, result = res, relψ, relβ, relQ, dof, tq)
end
