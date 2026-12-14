# Low-order-refined (LOR) preconditioner: a sparse trilinear-Q1 finite-element discretization of the
# XCTS operator's 2nd-order PRINCIPAL PART, on the mesh whose vertices are the GLL collocation nodes
# (each degree-p spectral element → p³ Q1 sub-cells). It shares J's global DOF numbering (the GLL
# nodes ARE the DOFs), has O(DOFs) nonzeros (linear memory — never (p+1)⁶), and is spectrally
# equivalent to the spectral operator (Orszag / Deville–Mund; the classic FEM-preconditions-spectral
# result). ILU-factorized, it preconditions the matrix-free GMRES.
#
# "Principal part" = the flux-row × gradient-column sub-block of the pointwise tangent
# `dG = ∂_fluxsource/∂state` (reusing the exact XCTS physics kernel): it yields a γ̃u-Laplacian for ψ
# and for Q, and a (ψ⁷/2Q) conformal vector-Laplacian for β (with its β-component coupling), and
# drops the lower-order / indefinite value-reaction terms (which would only make the ILU harder).

using ForwardDiff: ForwardDiff
using StaticArrays: SVector, MVector, MMatrix
using LinearAlgebra: det, transpose, ldiv!, diag, Diagonal
using SparseArrays: sparse, SparseMatrixCSC, nnz
using HexCGSEM: node_coords
using HexMeshes: trilinear_shape, trilinear_dshape, trilinear_map, trilinear_jacobian
using IncompleteLU: ilu

# Flux output slots (physical components 1,2,3) contracted with the TEST gradient, per field
# (ψ, β¹, β², β³, Q) — the rows of the principal block. (Gradient INPUT slots are `_SGRADCOL`.)
const _FLUXROW = ((1, 2, 3), (9, 10, 11), (12, 13, 14), (15, 16, 17), (5, 6, 7))
# Gmsh trilinear corner offsets in [0,1]³ (matches `trilinear_shape`'s node order).
const _Q1OFF = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
# 2×2×2 Gauss on [0,1] (fully integrates the Q1 stiffness — avoids 1-point hourglass rank deficiency).
const _G2N = (0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0))
const _G2W = (0.5, 0.5)

"""
    assemble_loworder_jacobian(U, dof, mesh, refel, freedata) → SparseMatrixCSC

Sparse Q1 principal-part LOR operator (size `(NF·ndofs)²`) at the iterate `U`. `freedata(x)` returns
the `CoupledFreeData` (γ̃, Γ̃, R̃, K, ∇K) at a physical point (same closure `solve_xcts` builds).
"""
function assemble_loworder_jacobian(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                    refel, freedata; full::Bool = false)
    p = dof.p; n = p + 1; ndofs = dof.ndofs; l2g = dof.local2global
    Xn = node_coords(mesh, refel)                 # (nlocal, Ne) physical GLL positions
    nblk = 8 * NF
    Ii = Int[]; Jj = Int[]; Vv = Float64[]
    sizehint!(Ii, nblk * nblk * p^3 * mesh.Ne); sizehint!(Jj, nblk * nblk * p^3 * mesh.Ne)
    sizehint!(Vv, nblk * nblk * p^3 * mesh.Ne)
    Ke = MMatrix{8 * NF, 8 * NF, Float64}(undef)
    @inbounds for e in 1:mesh.Ne
        for kk in 1:p, jj in 1:p, ii in 1:p
            # 8 corner local indices (column-major), global DOFs, physical positions
            locs = ntuple(8) do c
                di, dj, dk = _Q1OFF[c]
                (ii + di) + (jj + dj - 1) * n + (kk + dk - 1) * n * n
            end
            corners = ntuple(c -> Xn[locs[c], e], 8)
            all(c -> all(isfinite, c), corners) || continue   # skip i⁰ (compactified) sub-cells
            gd = ntuple(c -> l2g[locs[c], e], 8)
            cst = ntuple(c -> ntuple(f -> U[(f - 1) * ndofs + gd[c]], NF), 8)  # corner nodal states
            fill!(Ke, 0.0)
            for gk in 1:2, gj in 1:2, gi in 1:2
                ξ = _G2N[gi]; η = _G2N[gj]; ζ = _G2N[gk]
                wg = _G2W[gi] * _G2W[gj] * _G2W[gk]
                N = trilinear_shape(ξ, η, ζ)
                dξ, dη, dζ = trilinear_dshape(ξ, η, ζ)
                Jt = trilinear_jacobian(corners, ξ, η, ζ)
                dJ = abs(det(Jt)); JiT = transpose(inv(Jt))
                gN = ntuple(c -> JiT * SVector(dξ[c], dη[c], dζ[c]), 8)   # physical Q1 grads
                # full 20-state at this Gauss point (Q1 value + Q1 gradient of each field)
                ψ = 0.0; b1 = 0.0; b2 = 0.0; b3 = 0.0; Q = 0.0
                gψ = zero(SVector{3, Float64}); gb1 = zero(SVector{3, Float64})
                gb2 = zero(SVector{3, Float64}); gb3 = zero(SVector{3, Float64}); gQ = zero(SVector{3, Float64})
                for c in 1:8
                    Nc = N[c]; gc = gN[c]; s = cst[c]
                    ψ += Nc * s[1]; b1 += Nc * s[2]; b2 += Nc * s[3]; b3 += Nc * s[4]; Q += Nc * s[5]
                    gψ += gc * s[1]; gb1 += gc * s[2]; gb2 += gc * s[3]; gb3 += gc * s[4]; gQ += gc * s[5]
                end
                svec = SVector{20, Float64}(ψ, gψ[1], gψ[2], gψ[3], b1, b2, b3,
                                            gb1[1], gb2[1], gb3[1], gb1[2], gb2[2], gb3[2],
                                            gb1[3], gb2[3], gb3[3], Q, gQ[1], gQ[2], gQ[3])
                x = trilinear_map(corners, ξ, η, ζ)
                fd = freedata(SVector{3, Float64}(x[1], x[2], x[3]))
                dG = ForwardDiff.jacobian(z -> _fluxsource(z, fd.γu, fd.γd, fd.Γ, fd.R, fd.K, fd.gK, fd.u, fd.dtK), svec)
                fac = wg * dJ
                if full
                    # full E·dG·I contraction (all reaction + inter-field coupling), Q1 bases
                    for fs in 1:NF
                        vc = _SVALCOL[fs]; gc = _SGRADCOL[fs]
                        for b in 1:8
                            vb = N[b]; gb = gN[b]
                            sinj = zero(MVector{20, Float64})
                            sinj[vc] += vb; sinj[gc[1]] += gb[1]; sinj[gc[2]] += gb[2]; sinj[gc[3]] += gb[3]
                            o = dG * sinj
                            col = (fs - 1) * 8 + b
                            for a in 1:8
                                va = N[a]; ga = gN[a]
                                Ke[a, col]        += fac * (ga[1]*o[1] + ga[2]*o[2] + ga[3]*o[3] + va*o[4])
                                Ke[8 + a, col]    += fac * (ga[1]*o[9] + ga[2]*o[10] + ga[3]*o[11] + va*o[18])
                                Ke[16 + a, col]   += fac * (ga[1]*o[12] + ga[2]*o[13] + ga[3]*o[14] + va*o[19])
                                Ke[24 + a, col]   += fac * (ga[1]*o[15] + ga[2]*o[16] + ga[3]*o[17] + va*o[20])
                                Ke[32 + a, col]   += fac * (ga[1]*o[5] + ga[2]*o[6] + ga[3]*o[7] + va*o[8])
                            end
                        end
                    end
                else
                    # principal-part contraction: ∫ ∇φ_a · dG[flux(ft), grad(fs)] · ∇φ_b
                    for ft in 1:NF
                        fr = _FLUXROW[ft]
                        for fs in 1:NF
                            gcs = _SGRADCOL[fs]
                            for a in 1:8
                                ga = gN[a]
                                row = (ft - 1) * 8 + a
                                for b in 1:8
                                    gb = gN[b]
                                    acc = 0.0
                                    for u in 1:3, wv in 1:3
                                        acc += ga[u] * dG[fr[u], gcs[wv]] * gb[wv]
                                    end
                                    Ke[row, (fs - 1) * 8 + b] += fac * acc
                                end
                            end
                        end
                    end
                end
            end
            # scatter Ke (field-major 8-corner block) into global COO (field-major NF·ndofs)
            for ft in 1:NF, a in 1:8
                grow = (ft - 1) * ndofs + gd[a]
                for fs in 1:NF, b in 1:8
                    val = Ke[(ft - 1) * 8 + a, (fs - 1) * 8 + b]
                    val == 0.0 && continue
                    push!(Ii, grow); push!(Jj, (fs - 1) * ndofs + gd[b]); push!(Vv, val)
                end
            end
        end
    end
    return sparse(Ii, Jj, Vv, NF * ndofs, NF * ndofs)
end

"""
    build_loworder_preconditioner(U, dof, mesh, refel, freedata; bc_jac = nothing,
                                  Ccpl = nothing, free, τ = 0.01, scale = false) → _PrecOp

Assemble the LOR operator (+ optional sparse BC Jacobian `bc_jac`, e.g. horizon-Robin / shift),
optionally reduce it to the mortar-independent space (`Ccpl` = `blockdiag(Cmat×NF)`), restrict to the
`free` DOFs, ILU-factorize, and return a `_PrecOp` applying `M_lo_ff⁻¹` (approx) via `ldiv!`.

With `scale = true` the matrix is first scaled symmetrically to unit diagonal,
`S M S` with `S = |diag M|^{-1/2}`, and the preconditioner applies `S (ILU(S M S))⁻¹ S`.
IncompleteLU's drop rule is ABSOLUTE (`|value| ≥ τ` is kept), and the LOR entries scale with
the cell size: unscaled, the compactified far field (huge cells) dropped nothing — there the
"incomplete" factorization was a near-complete LU, hours on a pair mesh at p ≥ 4 — while the
fine shells near the holes dropped nearly everything. Scaled, `τ` is a relative threshold.
"""
function build_loworder_preconditioner(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                       refel, freedata; bc_modify = identity, Ccpl = nothing,
                                       free::AbstractVector{Int}, τ::Real = 1.0e-3, full::Bool = false,
                                       scale::Bool = false, verbose::Bool = false)
    ta = @elapsed begin
        M = assemble_loworder_jacobian(U, dof, mesh, refel, freedata; full = full)
        M = bc_modify(M)                                       # add horizon-Robin / shift BC rows
        Ccpl === nothing || (M = transpose(Ccpl) * M * Ccpl)   # mortar reduce (sparse ⇒ cheap)
        Mff = M[free, free]
    end
    n = length(free)
    local op, F
    tf = @elapsed if scale
        d = abs.(diag(Mff))
        s = [di > 0 ? 1 / sqrt(di) : 1.0 for di in d]
        S = Diagonal(s)
        F = ilu(S * Mff * S; τ = Float64(τ))
        tmp = Vector{Float64}(undef, n)
        op = _PrecOp((y, x) -> (tmp .= s .* x; ldiv!(y, F, tmp); y .*= s; y), n)
    else
        F = ilu(Mff; τ = Float64(τ))
        op = _PrecOp((y, x) -> ldiv!(y, F, x), n)
    end
    verbose && @info "LOR preconditioner" n nnz_M = nnz(Mff) nnz_LU = nnz(F.L) + nnz(F.U) scale τ assemble_s = ta ilu_s = tf
    verbose && flush(stderr)
    return op
end
