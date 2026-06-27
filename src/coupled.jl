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
#   rL = ∫ ∇r·(γ̃ᵘ∇Q) + (Q[⅞ψ⁻⁸W̃ + 5/12 ψ⁴K² + ⅛R̃] + ψ⁵(β·∇K)) r
# with the conformal longitudinal operator and traceless extrinsic curvature
#   M[i,j] = ∇̃_j β^i = ∂_j β^i + Σ_l Γ̃^i_{jl} β^l ,
#   (L̃β)^{ij} = (Mγ̃ᵘ)^{ij} + (Mγ̃ᵘ)^{ji} − ⅔ tr(M) γ̃^{ij} ,
#   Ã^{ij} = (ψ⁷/2Q)(L̃β)^{ij} ,   lower(A)_{ij} = γ̃_{ik}A^{kl}γ̃_{lj} ,   W̃ = Ã^{ij} lower(Ã)_{ij} .
#
# The ψ/β/Q-INDEPENDENT free data (γ̃ᵘ, γ̃ᵈ, Γ̃, R̃, K, ∇K — Γ̃ and R̃ are expensive
# nested-AD) is precomputed once at every Gauss point. The Jacobian is built by
# element-level ForwardDiff of the element residual (the coupled Jacobian is
# NON-symmetric ⇒ solved with `solve_dirichlet_lu`, not Cholesky). The line search
# keeps ψ>0 and Q>0 (per-block positivity; β may be negative).

using HexMeshes: Mesh, is_conforming
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                boundary_dofs, assemble_mass, gauss_weights, gauss_jacobian_inv, precompute_gauss,
                solve_dirichlet_lu, build_constraints, assemble_robin
using StaticArrays: SVector, SMatrix, SArray
using LinearAlgebra: LinearAlgebra, dot, transpose, mul!, ldiv!, BLAS, Diagonal
using SparseArrays: sparse, SparseMatrixCSC, blockdiag, findnz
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

"Precomputed, iterate-independent free data at one Gauss point."
struct CoupledFreeData{T}
    γu :: SMatrix{3, 3, T, 9}             # γ̃^{ij}
    γd :: SMatrix{3, 3, T, 9}             # γ̃_{ij}
    Γ  :: SArray{Tuple{3, 3, 3}, T, 3, 27}  # Γ̃^k_{ij}  (Γ[k,i,j])
    R  :: T                               # R̃
    K  :: T                               # mean curvature
    gK :: SVector{3, T}                   # ∇K
end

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
                     R̃, K, ∇K::SVector{3}) where {T}
    ψ = s[1]
    ∇ψ = SVector(s[2], s[3], s[4])
    b1 = s[5]; b2 = s[6]; b3 = s[7]
    dβ = SMatrix{3, 3, T}(s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16])  # dβ[i,k]=∂_{x_k}β^i
    Q = s[17]
    ∇Q = SVector(s[18], s[19], s[20])
    M = _Mcov(dβ, Γ, b1, b2, b3)
    Ãup = (ψ^7 / (2 * Q)) * _Lf(M, γu)
    lowÃ = _lower(Ãup, γd)
    W̃ = Ãup[1, 1] * lowÃ[1, 1] + Ãup[2, 2] * lowÃ[2, 2] + Ãup[3, 3] * lowÃ[3, 3] +
         2 * (Ãup[1, 2] * lowÃ[1, 2] + Ãup[1, 3] * lowÃ[1, 3] + Ãup[2, 3] * lowÃ[2, 3])
    Ãmix = Ãup * γd                             # Ã^m_l
    Fψ = γu * ∇ψ
    Sψ = R̃ * ψ / 8 + K^2 * ψ^5 / 12 - W̃ * ψ^(-7) / 8
    FQ = γu * ∇Q
    βgK = b1 * ∇K[1] + b2 * ∇K[2] + b3 * ∇K[3]
    SQ = Q * (7 * ψ^(-8) * W̃ / 8 + 5 * ψ^4 * K^2 / 12 + R̃ / 8) + ψ^5 * βgK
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
        Ãup = (ψ^7 / (2 * Q)) * _Lf(M, γu)
        lowÃ = _lower(Ãup, γd)
        W̃ = Ãup[1, 1] * lowÃ[1, 1] + Ãup[2, 2] * lowÃ[2, 2] + Ãup[3, 3] * lowÃ[3, 3] +
             2 * (Ãup[1, 2] * lowÃ[1, 2] + Ãup[1, 3] * lowÃ[1, 3] + Ãup[2, 3] * lowÃ[2, 3])
        βgK = b1 * ∇K[1] + b2 * ∇K[2] + b3 * ∇K[3]
        γu∇ψ = γu * ∇ψ
        γu∇Q = γu * ∇Q
        sH = R̃ * ψ / 8 + K^2 * ψ^5 / 12 - W̃ * ψ^(-7) / 8
        sL = Q * (7 * ψ^(-8) * W̃ / 8 + 5 * ψ^4 * K^2 / 12 + R̃ / 8) + ψ^5 * βgK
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
    # unchanged — and therefore independent of the thread count. This residual also
    # backs the matrix-free JVP (`_coupled_jvp`), so the JVP is parallelized too.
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

"""
    assemble_coupled_jacobian(U, dof, mesh, tq, w, Ji, P) → SparseMatrixCSC

Coupled Jacobian at `U`, assembled by element-level ForwardDiff of the element
residual (dense `(NF·nl)²` block per element, scattered through the block DOF map).
Non-symmetric in general ⇒ solve with `solve_dirichlet_lu`.
"""
function assemble_coupled_jacobian(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                   tq::TensorQuadrature{3}, w, Ji, P)
    nl = tq.nl
    ndofs = dof.ndofs
    l2g = dof.local2global
    nblk = NF * nl
    cap = nblk * nblk * mesh.Ne
    Ii = Vector{Int}(undef, cap)
    Jj = Vector{Int}(undef, cap)
    Vv = Vector{Float64}(undef, cap)
    # Threaded like `assemble_coupled_jacobian_tangent`: disjoint per-element COO block
    # at base offset (e-1)·nblk² ⇒ bit-identical regardless of thread count.
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{Float64}(undef, nblk)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                    end
                end
                wcol = view(w, :, e); Jicol = view(Ji, :, e); fdcol = view(P, :, e)
                fres(u) = _coupled_element_residual!(zeros(eltype(u), nblk), u, tq, wcol, Jicol, fdcol)
                Je = ForwardDiff.jacobian(fres, uloc)
                pos = (e - 1) * nblk * nblk
                for fj in 1:NF, b in 1:nl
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
        end
    end
    return sparse(Ii, Jj, Vv, NF * ndofs, NF * ndofs)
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

# --- BLAS-gemm tangent backend (the per-element block as Je = Σ_qf wq·E(qf)ᵀ·dG(qf)·I(qf)) ---
# Flux/source map index ↔ (field, basis-channel). Channel 0 = value (basis V), 1/2/3 =
# physical ∂₁/∂₂/∂₃ (bases G1/G2/G3). The INPUT (state) and OUTPUT sides share the same
# four bases because the residual is ∫∇φ·Flux + φ·Source (flux ↔ gradient, source ↔ value).
const _IN_FIELD  = (1, 1, 1, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 5, 5, 5)
const _IN_CHAN   = (0, 1, 2, 3, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 1, 2, 3)
const _OUT_FIELD = (1, 1, 1, 1, 5, 5, 5, 5, 2, 2, 2, 3, 3, 3, 4, 4, 4, 2, 3, 4)
const _OUT_CHAN  = (1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0, 0, 0)
# nl above which the fat-gemm assembly overtakes the scalar contraction. In 3D
# nl=(p+1)³, so nl≥343 ⇔ p≥6. Benchmarked 2026-06-22 (laptop 6-core + Symmetry 64-core):
# p≤5 scalar wins, p=6 gemm ≈1.9× and the margin grows with p ⇒ `:auto` switches here.
const _TANGENT_GEMM_NLMIN = 343

# Physical gradient bases G1,G2,G3 (nq×nl) of element e (V = tq.V is element-independent).
@inline function _grad_bases!(G1, G2, G3, e, tq, Ji)
    B = tq.B
    @inbounds for qf in 1:tq.nq
        Jiq = Ji[qf, e]
        for a in 1:tq.nl
            g = transpose(Jiq) * SVector(B[1][qf, a], B[2][qf, a], B[3][qf, a])
            G1[qf, a] = g[1]; G2[qf, a] = g[2]; G3[qf, a] = g[3]
        end
    end
end

# Trial injection I(qf) (20×nblk): state input k (field f, channel c) at trial node b.
@inline function _fill_Iqf!(Iqf, qf, nl, Bs)
    fill!(Iqf, 0.0)
    @inbounds for k in 1:20
        Bk = Bs[_IN_CHAN[k] + 1]; base = (_IN_FIELD[k] - 1) * nl
        for b in 1:nl
            Iqf[k, base + b] = Bk[qf, b]
        end
    end
end

# Test extraction E(qf)ᵀ (nblk×20) written into columns off+1..off+20 of `ET`.
@inline function _fill_ETqf!(ET, qf, nl, Bs, off)
    @inbounds for o in 1:20
        Bo = Bs[_OUT_CHAN[o] + 1]; base = (_OUT_FIELD[o] - 1) * nl
        col = off + o
        for a in 1:nl
            ET[base + a, col] = Bo[qf, a]
        end
    end
end

"""
    assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P; backend = :auto) → SparseMatrixCSC

Coupled Jacobian by the POINTWISE TANGENT: at each Gauss point, ForwardDiff the
small flux/source map `_fluxsource` (20→20) w.r.t. the state, then assemble the
element block via basis contractions (the state depends linearly on the local DOFs
through `V` and the physical basis gradients). Equivalent to
[`assemble_coupled_jacobian`](@ref) but the AD is tiny (20 inputs, not 5nl) so it
compiles in seconds and avoids re-evaluating the operators per directional
derivative.

`backend` selects the per-element contraction:
* `:scalar` — the hand-written contraction loop (best for low/moderate `p`);
* `:gemm` — recast the element block as one large BLAS matrix product per element
  (`Je = Σ_qf wₖ·E(qf)ᵀ·dG(qf)·I(qf)`, stacked over quadrature so the gemm is fat),
  which overtakes the scalar loop at high `p` (benchmarked ≈1.9× at p=6, growing —
  the scalar loop's strided accumulation thrashes cache once the element block spills).
  Trades memory: `O(nblk·nq)` scratch per thread.
* `:auto` (default) — `:gemm` when `nl ≥ $(_TANGENT_GEMM_NLMIN)` (p≥6 in 3D), else
  `:scalar`. No regression at low `p`.

Both backends are element-parallel with a fixed per-element COO base offset, so the
result is BIT-IDENTICAL regardless of thread count (and the two agree to roundoff).
"""
function assemble_coupled_jacobian_tangent(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                           tq::TensorQuadrature{3}, w, Ji, P; backend::Symbol = :auto)
    backend in (:auto, :scalar, :gemm) ||
        throw(ArgumentError("backend must be :auto, :scalar or :gemm, got :$backend"))
    use_gemm = backend === :gemm || (backend === :auto && tq.nl >= _TANGENT_GEMM_NLMIN)
    return use_gemm ? _assemble_tangent_gemm(U, dof, mesh, tq, w, Ji, P) :
           _assemble_tangent_scalar(U, dof, mesh, tq, w, Ji, P)
end

# Scalar contraction backend (per-element O(nq·nl²·NF) basis contraction). Threaded
# over disjoint element chunks; per-chunk scratch (uloc/Je/ga/δO); no BLAS ⇒ no pinning.
function _assemble_tangent_scalar(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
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
                    dG = ForwardDiff.jacobian(z -> _fluxsource(z, fd.γu, fd.γd, fd.Γ, fd.R, fd.K, fd.gK), s)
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

# BLAS-gemm backend: per element form the trial injection I(qf) and test extraction
# E(qf)ᵀ from the {V,G1,G2,G3} bases, stack δ(qf)=wₖ·dG(qf)·I(qf) over quadrature into
# `Dbig` and the extractions into `ETbig`, then one fat gemm Je = ETbig·Dbig (contraction
# dim 20·nq). Element-parallel with BLAS pinned to 1 (parallelism is over elements — far
# better than BLAS-internal threads for these per-element gemms, benchmarked 2026-06-22).
function _assemble_tangent_gemm(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                tq::TensorQuadrature{3}, w, Ji, P)
    nl = tq.nl
    ndofs = dof.ndofs
    l2g = dof.local2global
    nblk = NF * nl
    V = tq.V
    B = tq.B
    nq = tq.nq
    Kdim = 20 * nq
    cap = nblk * nblk * mesh.Ne
    Ii = Vector{Int}(undef, cap)
    Jj = Vector{Int}(undef, cap)
    Vv = Vector{Float64}(undef, cap)
    blas0 = BLAS.get_num_threads()
    nchunks = max(1, min(mesh.Ne, Threads.nthreads()))
    nchunks > 1 && BLAS.set_num_threads(1)
    try
        @sync for (lo, hi) in _elem_chunks(mesh.Ne)
            Threads.@spawn begin
                uloc = Vector{Float64}(undef, nblk)
                Je = Matrix{Float64}(undef, nblk, nblk)
                G1 = Matrix{Float64}(undef, nq, nl); G2 = similar(G1); G3 = similar(G1)
                Iqf = Matrix{Float64}(undef, 20, nblk)
                ETbig = Matrix{Float64}(undef, nblk, Kdim)
                Dbig = Matrix{Float64}(undef, Kdim, nblk)
                @inbounds for e in lo:hi
                    for a in 1:nl
                        g = l2g[a, e]
                        for f in 1:NF
                            uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                        end
                    end
                    _grad_bases!(G1, G2, G3, e, tq, Ji)
                    Bs = (V, G1, G2, G3)
                    fill!(ETbig, 0.0)
                    for qf in 1:nq
                        fd = P[qf, e]; Jiq = Ji[qf, e]
                        s = _state_at(uloc, qf, nl, V, B, Jiq)
                        dG = ForwardDiff.jacobian(z -> _fluxsource(z, fd.γu, fd.γd, fd.Γ, fd.R, fd.K, fd.gK), s)
                        _fill_Iqf!(Iqf, qf, nl, Bs)
                        off = (qf - 1) * 20
                        δview = view(Dbig, (off + 1):(off + 20), :)
                        mul!(δview, dG, Iqf)
                        δview .*= w[qf, e]
                        _fill_ETqf!(ETbig, qf, nl, Bs, off)
                    end
                    mul!(Je, ETbig, Dbig)
                    _scatter_tangent!(Ii, Jj, Vv, Je, e, nl, nblk, ndofs, l2g)
                end
            end
        end
    finally
        nchunks > 1 && BLAS.set_num_threads(blas0)
    end
    return sparse(Ii, Jj, Vv, NF * ndofs, NF * ndofs)
end

# Matrix-free Jacobian–vector product J(U)·V by a single forward-AD directional
# derivative of the residual: J·V = d/dε R(U + εV)|_{ε=0}, ONE Dual residual pass.
# No Jacobian is assembled (avoids the O(nq·nl²) element-AD cost and its compile).
function _coupled_jvp(U::AbstractVector{Float64}, V::AbstractVector{Float64},
                      dof::DofHandler{3}, mesh::Mesh{3}, tq::TensorQuadrature{3}, w, Ji, P)
    return ForwardDiff.derivative(ε -> assemble_coupled_residual(U .+ ε .* V, dof, mesh, tq, w, Ji, P), 0.0)
end

"""
    CoupledJacOp

Matrix-free coupled Jacobian restricted to the free DOFs, for a Krylov (GMRES)
Newton step. `mul!(y, op, x)` embeds `x` into the full space (zero on Dirichlet
DOFs), applies the matrix-free JVP at the frozen iterate `op.U`, and restricts back
to the free DOFs. Construct one per Newton iterate (cheap — just captures `U`).
"""
struct CoupledJacOp{M, T, W, J, PP}
    U     :: Vector{Float64}
    dof   :: DofHandler{3}
    mesh  :: M
    tq    :: T
    w     :: W
    Ji    :: J
    P     :: PP
    free  :: Vector{Int}
    n     :: Int
    vfull :: Vector{Float64}
end

Base.size(op::CoupledJacOp) = (length(op.free), length(op.free))
Base.size(op::CoupledJacOp, d::Integer) = d <= 2 ? length(op.free) : 1
Base.eltype(::CoupledJacOp) = Float64

function LinearAlgebra.mul!(y_free::AbstractVector, op::CoupledJacOp, x_free::AbstractVector)
    fill!(op.vfull, 0.0)
    @inbounds for (i, g) in enumerate(op.free)
        op.vfull[g] = x_free[i]
    end
    jv = _coupled_jvp(op.U, op.vfull, op.dof, op.mesh, op.tq, op.w, op.Ji, op.P)
    @inbounds for (i, g) in enumerate(op.free)
        y_free[i] = jv[g]
    end
    return y_free
end

# Exact background fields (ψ, βⁱ, Q=αψ) at a physical point, as a 5-tuple.
@inline function _exact_fields(m, x)
    ψ = conformal_factor(m, x)
    β = shift(m, x)
    return (ψ, β[1], β[2], β[3], lapse(m, x) * ψ)
end

_mnorm2(e, M) = dot(e, M * e)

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
apparent-horizon Robin condition on ψ instead of Dirichlet (β and Q stay Dirichlet
to the background); the excision sphere should be horizon-fitted. The boundary
geometry/`K` is the background's (consistent here: β,Q are pinned to it at the face),
so the ψ-block boundary reaction adds cleanly to the assembled `:tangent`/`:lu`
Jacobian. `horizon_centers` overrides the excision-sphere centres. Not supported
with the matrix-free `method = :gmres`.

With `shift_bc = true` the excision β instead carries the Killing-horizon condition
β^i = (Q/ψ³) s̃^i + Ω_r ξ^i, imposed by replacing the β rows of the residual/Jacobian
with that (ψ,Q)-coupled constraint. The normal part (β⊥ = α) the Kerr-Schild horizon
satisfies exactly, so a horizon-fitted non-spinning solve recovers the background.
`spin_omega` (Ω_r) and `spin_axis` (â) set the tangential rigid rotation β∥ = Ω_r ξ,
ξ^i = â × (x−c) — `spin_omega = 0` is non-spinning; `spin_omega ≠ 0` injects rotation.

With `lapse_bc = :robin` the excision Q = αψ carries a linear Robin gauge condition
γ̃^{ij}∂_iQ n̂_j + a Q = 0 (assembled once on the Q-block via `assemble_robin`) instead
of Dirichlet. `lapse_robin_a = :background` (default) uses the coefficient the
Kerr-Schild background satisfies, so a horizon-fitted solve recovers it; pass a `Real`
or `a(x)` for a physical gauge (`a = 0` ⇒ the natural Neumann condition γ̃∇Q·n̂ = 0).
"""
function solve_xcts(m::SpacetimeMetrics.AbstractMetric, mesh::Mesh{3}, p::Integer;
                    q::Integer = p + 2, inner_tags = (Int8(2),), outer_tags = (Int8(1),),
                    horizon_bc::Bool = false, shift_bc::Bool = false, horizon_centers = nothing,
                    spin_omega::Real = 0.0, spin_axis = SVector(0.0, 0.0, 1.0),
                    lapse_bc::Symbol = :dirichlet, lapse_robin_a = :background,
                    compactified::Bool = true, tol::Real = 1.0e-10, maxit::Integer = 50,
                    verbose::Bool = false, method::Symbol = :tangent, init::Symbol = :flat,
                    u0::Union{Nothing, AbstractVector} = nothing, tangent_backend::Symbol = :auto,
                    globalization::Symbol = :linesearch, ptc_dt0::Real = 1.0, ptc_dtmax::Real = 1.0e12,
                    gmres_rtol::Real = 1.0e-8, gmres_itmax::Integer = 2000, gmres_memory::Integer = 50,
                    linear::Symbol = :lu, ilu_tau::Real = 0.01,
                    mortar::Bool = false,
                    C::Union{Nothing, SparseMatrixCSC{Float64, Int}} = nothing,
                    indep::Union{Nothing, Vector{Int}} = nothing)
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
                               ForwardDiff.gradient(y -> mean_curvature(m, y), SVector{3, Float64}(x)))
    end
    P = precompute_gauss(mesh, tq, freedata)

    coords = dof_coords(dof, mesh, refel)
    finite = [all(isfinite, x) for x in coords]

    # Apparent-horizon (Cook–Pfeiffer θ=0) Robin BC on the ψ-block at the excision
    # faces (background-K geometry; β,Q remain Dirichlet to that background). The
    # boundary load is added to the ψ rows of the residual; the reaction (ψ-only,
    # since K is background) is embedded into the (ψ,ψ) Jacobian block below.
    (horizon_bc || shift_bc) && method === :gmres &&
        throw(ArgumentError("horizon_bc/shift_bc need an assembled Jacobian; use method=:tangent or :lu"))
    hcache = horizon_bc ?
        (horizon_centers === nothing ?
            horizon_bc_cache(m, dof, mesh, refel, qr; tags = inner_tags) :
            horizon_bc_cache(m, dof, mesh, refel, qr; centers = horizon_centers, tags = inner_tags)) :
        nothing

    # Killing-horizon shift BC (M3): replace the inner β Dirichlet with the full
    # Cook–Pfeiffer condition β^i = (Q/ψ³) s̃^i + Ω_r ξ^i — normal part β⊥ = α = Q/ψ
    # (s̃ = background conformal unit normal), tangential part β∥ = Ω_r ξ a rigid
    # rotation about `spin_axis` (ξ^i = â × (x−c), the azimuthal Killing vector of the
    # excision sphere). `spin_omega = 0` ⇒ non-spinning. The Kerr-Schild horizon
    # satisfies the normal part exactly (β⊥ = α at r=2M), so a horizon-fitted
    # non-spinning solve recovers the background; Ω_r ≠ 0 injects physical rotation.
    # Imposed by replacing the β residual/Jacobian rows with the (ψ,Q-coupled)
    # constraint; the Ω_r ξ term is field-independent so it enters only the residual.
    shift_g = Int[]
    shift_s = SVector{3, Float64}[]
    shift_xi = SVector{3, Float64}[]
    if shift_bc
        cs = horizon_centers === nothing ? _default_centers(m) :
             [SVector{3, Float64}(c) for c in horizon_centers]
        â = SVector{3, Float64}(spin_axis)
        â = â / sqrt(dot(â, â))                  # unit spin axis
        for g in boundary_dofs(dof, mesh; tags = inner_tags)
            c = _nearest_center(coords[g], cs)
            r = SVector{3, Float64}(coords[g][1] - c[1], coords[g][2] - c[2], coords[g][3] - c[3])
            push!(shift_g, g)
            push!(shift_s, _conformal_unit_normal(m, coords[g], c))
            push!(shift_xi, SVector(â[2] * r[3] - â[3] * r[2],   # ξ = â × (x−c)
                                    â[3] * r[1] - â[1] * r[3],
                                    â[1] * r[2] - â[2] * r[1]))
        end
    end
    Ωr = Float64(spin_omega)

    # Lapse (Q=αψ) gauge BC (M4): replace the inner Q Dirichlet with a linear Robin
    # γ̃^{ij}∂_iQ n̂_j + a Q = 0 on the excision (a free gauge choice). Assembled once on
    # the Q-block via assemble_robin (it is LINEAR — `a`,`g` are field-independent).
    # `lapse_robin_a = :background` uses the coefficient the Kerr-Schild background
    # satisfies (⇒ recovers it, validating the machinery); pass a `Real`/`a(x)` for a
    # physical gauge (e.g. `a = 0` ⇒ the natural Neumann condition γ̃∇Q·n̂ = 0).
    lapse_bc in (:dirichlet, :robin) ||
        throw(ArgumentError("lapse_bc must be :dirichlet or :robin, got :$lapse_bc"))
    lapse_bc === :robin && method === :gmres &&
        throw(ArgumentError("lapse_bc=:robin needs an assembled Jacobian; use method=:tangent or :lu"))
    Klap = if lapse_bc === :robin
        csL = horizon_centers === nothing ? _default_centers(m) :
              [SVector{3, Float64}(c) for c in horizon_centers]
        af = lapse_robin_a === :background ? (x -> lapse_robin_background_a(m, x, _nearest_center(x, csL))) :
             lapse_robin_a isa Real ? (x -> Float64(lapse_robin_a)) : lapse_robin_a
        first(assemble_robin(dof, mesh, refel, qr; tags = inner_tags, a = af, g = x -> 0.0))
    else
        nothing
    end

    function residual(U)
        R = assemble_coupled_residual(U, dof, mesh, tq, w, Ji, P)
        horizon_bc && (@views R[1:ndofs] .+= horizon_bc_load(hcache, U[1:ndofs]))
        if shift_bc
            @inbounds for (k, g) in enumerate(shift_g)
                c = U[4 * ndofs + g] / U[g]^3        # Q/ψ³
                s = shift_s[k]; ξ = shift_xi[k]
                for i in 1:3
                    R[i * ndofs + g] = U[i * ndofs + g] - c * s[i] - Ωr * ξ[i]
                end
            end
        end
        lapse_bc === :robin &&
            (@views R[(4 * ndofs + 1):(5 * ndofs)] .+= Klap * U[(4 * ndofs + 1):(5 * ndofs)])
        return R
    end

    dir = Dict{Int, Float64}()
    # ψ (field 1) is free under the Robin BC; β (2,3,4) under the shift BC; Q (5) under
    # the lapse Robin; the rest keep their Dirichlet-to-background at the excision.
    innerfields = Tuple(f for f in 1:NF if !(horizon_bc && f == 1) &&
                        !(shift_bc && 2 <= f <= 4) && !(lapse_bc === :robin && f == 5))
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
    isdir = falses(n)
    for d in keys(dir)
        isdir[d] = true
    end
    free = findall(!, isdir)
    zerodir = Dict{Int, Float64}(d => 0.0 for d in keys(dir))

    # Linear solver for the assembled-Jacobian methods: `:lu` (direct UMFPACK, the
    # original) or `:ilu_gmres` (ILU-preconditioned GMRES — ~10 resolution-independent
    # iterations, avoids the O(N²) LU fill-in; the production-code approach). The latter
    # also supplies dogleg's Newton step via `precond_solve` (operates on the free
    # submatrix). `:gmres` (matrix-free JVP) is the legacy unpreconditioned path.
    linear === :ilu_gmres && method === :gmres &&
        throw(ArgumentError("linear=:ilu_gmres needs an assembled Jacobian; use method=:tangent or :lu"))
    precond_solve = (linear === :ilu_gmres) ?
        ((Aff, rhs) -> _ilu_gmres_free(Aff, rhs; rtol = gmres_rtol, τ = ilu_tau, verbose = verbose)) : nothing
    _full_lin(KJ, b, zd, nn) = linear === :ilu_gmres ?
        _solve_dirichlet_ilu_gmres(KJ, b, zd, nn; rtol = gmres_rtol, τ = ilu_tau, verbose = verbose) :
        solve_dirichlet_lu(KJ, b, zd, nn)

    if method === :gmres                        # matrix-free JVP + GMRES (legacy; unpreconditioned)
        jacobian = U -> CoupledJacOp(U, dof, mesh, tq, w, Ji, P, free, n, zeros(Float64, n))
        linsolve = function (op, b)
            xf, gstats = gmres(op, b[op.free]; rtol = gmres_rtol, itmax = gmres_itmax, memory = gmres_memory)
            verbose && @info "gmres" niter = gstats.niter solved = gstats.solved
            δ = zeros(Float64, n)
            @inbounds for (i, g) in enumerate(op.free)
                δ[g] = xf[i]
            end
            return δ
        end
    elseif method === :tangent                  # pointwise-tangent assembled Jacobian
        jacobian = U -> assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P; backend = tangent_backend)
        linsolve = (KJ, b) -> _full_lin(KJ, b, zerodir, n)
    elseif method === :lu                       # element-AD assembled Jacobian (reference)
        jacobian = U -> assemble_coupled_jacobian(U, dof, mesh, tq, w, Ji, P)
        linsolve = (KJ, b) -> _full_lin(KJ, b, zerodir, n)
    else
        throw(ArgumentError("method must be :tangent, :lu or :gmres, got :$method"))
    end

    # Add the ψ-block apparent-horizon boundary reaction to the assembled Jacobian,
    # consistent with the residual's boundary load (ψ-only — K is background geometry).
    if horizon_bc
        base_jac = jacobian
        jacobian = U -> base_jac(U) + _embed_block(horizon_bc_reaction(hcache, U[1:ndofs]), n, 0)
    end

    # Replace the excision β rows of the assembled Jacobian with the Killing-horizon
    # shift constraint (zero the PDE rows via the row mask, add the (ψ,Q)-coupled
    # constraint Jacobian) — matching the residual's β-row replacement.
    if shift_bc
        shift_rowmask = zeros(Float64, n)
        for g in shift_g, i in 1:3
            shift_rowmask[i * ndofs + g] = 1.0
        end
        Dmask = Diagonal(shift_rowmask)
        shift_jac = jacobian
        jacobian = U -> (J = shift_jac(U); J - Dmask * J + _shift_constraint_jac(U, shift_g, shift_s, ndofs, n))
    end

    # Add the Q-block lapse Robin matrix to the assembled Jacobian (constant — the BC
    # is linear, so it is built once and reused, matching the residual's Q-block term).
    if lapse_bc === :robin
        Klap_emb = _embed_block(Klap, n, 4 * ndofs)
        lap_jac = jacobian
        jacobian = U -> lap_jac(U) + Klap_emb
    end

    # Keep ψ (block 1) and Q (block 5) positive; β may be negative.
    function admissible(U)
        @inbounds for g in 1:ndofs
            (U[g] > 0 && U[4 * ndofs + g] > 0) || return false
        end
        return true
    end

    # Globalization. `:linesearch` (default) = backtracking line search. `:ptc` =
    # pseudo-transient continuation (block-mass-regularized step). `:dogleg` =
    # trust-region Powell dogleg on ½‖R‖² — the robust method for the stalling
    # strong-field binary (M8): when the full Newton step would increase the residual
    # (where the line search collapses) it rotates toward steepest descent instead.
    # `:ptc`/`:dogleg` need an ASSEMBLED Jacobian (not the matrix-free :gmres op).
    Mmat = assemble_mass(dof, mesh, tq)
    local ptc_mass, use_dogleg
    if globalization === :ptc
        method === :gmres &&
            throw(ArgumentError("globalization=:ptc needs an assembled Jacobian; use method=:tangent or :lu"))
        ptc_mass = blockdiag(Mmat, Mmat, Mmat, Mmat, Mmat)
        use_dogleg = false
    elseif globalization === :dogleg
        method === :gmres &&
            throw(ArgumentError("globalization=:dogleg needs an assembled Jacobian; use method=:tangent or :lu"))
        ptc_mass = nothing
        use_dogleg = true
    elseif globalization === :linesearch
        ptc_mass = nothing
        use_dogleg = false
    else
        throw(ArgumentError("globalization must be :linesearch, :ptc or :dogleg, got :$globalization"))
    end

    if Cmat === nothing
        res = _newton_core(n, dir, residual, jacobian, U0;
                           tol = tol, maxit = maxit, posfloor = nothing, αmin = 1 // 1024,
                           verbose = verbose, linsolve = linsolve, admissible = admissible,
                           ptc_mass = ptc_mass, ptc_dt0 = ptc_dt0, ptc_dtmax = ptc_dtmax,
                           dogleg = use_dogleg, precond_solve = precond_solve)
    else
        # Mortar reduction: run Newton in the INDEPENDENT coupled space (NF·n_indep),
        # reusing the full-space `residual`/`jacobian` assemblers wrapped by the
        # per-field constraint. Reduced residual = Ccplᵀ·R(Ccpl·Uw); reduced Jacobian
        # = Ccplᵀ·J·Ccpl (still non-symmetric ⇒ UMFPACK LU). Direct (assembled) only;
        # matrix-free :gmres mortar is Phase 5.
        method === :gmres &&
            throw(ArgumentError("mortar + matrix-free :gmres is not yet supported; use method=:tangent or :lu"))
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
        residual_w = function (Uw)
            Uf = zeros(Float64, n)
            _lift_fields!(Uf, Uw, Cmat, ndofs, nind)
            Rw = zeros(Float64, nw)
            return _project_fields!(Rw, residual(Uf), Ct, ndofs, nind)
        end
        jacobian_w = function (Uw)
            Uf = zeros(Float64, n)
            _lift_fields!(Uf, Uw, Cmat, ndofs, nind)
            return sparse(transpose(Ccpl) * jacobian(Uf) * Ccpl)
        end
        linsolve_w = (KJ, b) -> _full_lin(KJ, b, zerodir_w, nw)
        admissible_w = function (Uw)
            @inbounds for k in 1:nind
                (Uw[k] > 0 && Uw[4 * nind + k] > 0) || return false
            end
            return true
        end
        Mred = sparse(Ct * Mmat * Cmat)
        ptc_mass_w = ptc_mass === nothing ? nothing : blockdiag(Mred, Mred, Mred, Mred, Mred)
        res_w = _newton_core(nw, dir_w, residual_w, jacobian_w, U0_w;
                             tol = tol, maxit = maxit, posfloor = nothing, αmin = 1 // 1024,
                             verbose = verbose, linsolve = linsolve_w, admissible = admissible_w,
                             ptc_mass = ptc_mass_w, ptc_dt0 = ptc_dt0, ptc_dtmax = ptc_dtmax,
                             dogleg = use_dogleg, precond_solve = precond_solve)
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
    relψ = sqrt(_mnorm2(U[1:ndofs] - exψ, Mmat) / _mnorm2(exψ, Mmat))
    relQ = sqrt(_mnorm2(U[(4 * ndofs + 1):(5 * ndofs)] - exQ, Mmat) / _mnorm2(exQ, Mmat))
    βnum = _mnorm2(U[(ndofs + 1):(2 * ndofs)] - exβ1, Mmat) + _mnorm2(U[(2 * ndofs + 1):(3 * ndofs)] - exβ2, Mmat) +
           _mnorm2(U[(3 * ndofs + 1):(4 * ndofs)] - exβ3, Mmat)
    βden = _mnorm2(exβ1, Mmat) + _mnorm2(exβ2, Mmat) + _mnorm2(exβ3, Mmat)
    relβ = sqrt(βnum / βden)

    return (; U, result = res, relψ, relβ, relQ, dof, tq)
end
