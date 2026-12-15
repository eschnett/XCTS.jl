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
using SparseArrays: sparse, spzeros, SparseMatrixCSC, nnz, nonzeros, nzrange, rowvals, dropzeros!
using HexCGSEM: node_coords
using HexMeshes: trilinear_shape, trilinear_dshape, trilinear_map, trilinear_jacobian
using IncompleteLU: ilu
using AlgebraicMultigrid: AlgebraicMultigrid, smoothed_aggregation, SymmetricStrength, GaussSeidel,
                          SymmetricSweep
using LinearAlgebra: I, lu, mul!
using Base.Threads: @spawn

# Flux output slots (physical components 1,2,3) contracted with the TEST gradient, per field
# (ψ, β¹, β², β³, Q) — the rows of the principal block. (Gradient INPUT slots are `_SGRADCOL`.)
const _FLUXROW = ((1, 2, 3), (9, 10, 11), (12, 13, 14), (15, 16, 17), (5, 6, 7))
# Gmsh trilinear corner offsets in [0,1]³ (matches `trilinear_shape`'s node order).
const _Q1OFF = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
# 2×2×2 Gauss on [0,1] (fully integrates the Q1 stiffness — avoids 1-point hourglass rank deficiency).
const _G2N = (0.5 - 0.5 / sqrt(3.0), 0.5 + 0.5 / sqrt(3.0))
const _G2W = (0.5, 0.5)

"""
    assemble_loworder_jacobian(U, dof, mesh, refel, freedata; full = false) → SparseMatrixCSC

Sparse Q1 principal-part LOR operator (size `(NF·ndofs)²`) at the iterate `U`. `freedata(x)` returns
the `CoupledFreeData` (γ̃, Γ̃, R̃, K, ∇K) at a physical point (same closure `solve_xcts` builds).

The matrix is built in place, never from triplets: first its pattern (`_lor_pattern`: the
sub-cells' node adjacency, once per field pair the operator couples), then the values,
element batch by element batch — the sub-cells' 40×40 matrices computed side by side on the
threads, then added into the matrix by the threads side by side, each owning a range of its
columns. Every entry takes its contributions in the order of the sub-cells, whatever the
thread count, the order the triplets once had. The triplets of the whole mesh were about
2.4 per nonzero, 24 bytes each, and `sparse` copied them again: about seven times the
matrix at its peak, which is now about the matrix itself.
"""
function assemble_loworder_jacobian(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                    refel, freedata; full::Bool = false)
    p = dof.p; ndofs = dof.ndofs; l2g = dof.local2global; nsub = p^3
    Xn = node_coords(mesh, refel)                 # (nlocal, Ne) physical GLL positions
    # The field pairs the operator couples: the principal part couples ψ to ψ, Q to Q and the
    # shift's components among themselves; `full` couples every pair.
    F = full ? trues(NF, NF) : [ft == fs || (2 <= ft <= 4 && 2 <= fs <= 4) for ft in 1:NF, fs in 1:NF]
    M = _lor_pattern(Xn, l2g, p, mesh.Ne, ndofs, F)
    colptr = M.colptr; rowval = M.rowval; nzval = M.nzval
    ntasks = Threads.nthreads()
    # elements a batch: ≈ 2^15 sub-cells (a 420 MB buffer), or the whole mesh if smaller — a
    # buffer the size of the batch is allocated on every call, and a small mesh must not pay
    # for a large one (the quick tier on GitHub ran 2–4 times slower with it).
    nbe = min(mesh.Ne, max(1, 2^15 ÷ nsub))
    Kb = Array{Float64, 3}(undef, 8 * NF, 8 * NF, nbe * nsub)
    Gb = Vector{NTuple{8, Int}}(undef, nbe * nsub)    # corner DOFs; (0, …) for an i⁰ sub-cell
    ncol = NF * ndofs
    cb = round.(Int, range(0, ncol; length = ntasks + 1))
    for e0 in 1:nbe:mesh.Ne
        es = e0:min(mesh.Ne, e0 + nbe - 1)
        # the sub-cells' matrices, element by element on the threads
        eb = round.(Int, range(0, length(es); length = min(ntasks, length(es)) + 1))
        @sync for t in 1:(length(eb) - 1)
            @spawn begin
                for k in (eb[t] + 1):eb[t + 1]
                    _lor_element!(Kb, Gb, (k - 1) * nsub, es[k], U, dof, Xn, freedata, full)
                end
            end
        end
        # added into the columns each thread owns, in the sub-cells' order
        nsb = length(es) * nsub
        @sync for t in 1:ntasks
            @spawn begin
                clo = cb[t] + 1; chi = cb[t + 1]
                @inbounds for sc in 1:nsb
                    gd = Gb[sc]
                    gd[1] == 0 && continue
                    for fs in 1:NF, b in 1:8
                        col = (fs - 1) * ndofs + gd[b]
                        clo <= col <= chi || continue
                        r0 = colptr[col]; r1 = colptr[col + 1] - 1
                        for ft in 1:NF
                            F[ft, fs] || continue
                            for a in 1:8
                                val = Kb[(ft - 1) * 8 + a, (fs - 1) * 8 + b, sc]
                                val == 0.0 && continue
                                pos = searchsortedfirst(rowval, (ft - 1) * ndofs + gd[a], r0, r1, Base.Order.Forward)
                                nzval[pos] += val
                            end
                        end
                    end
                end
            end
        end
    end
    return dropzeros!(M)
end

# The pattern of the LOR operator, values zero: field pair `(ft, fs)` with `F[ft, fs]` couples
# the nodes `i` and `j` when they are corners of one finite sub-cell. Rows sorted in each column.
function _lor_pattern(Xn, l2g, p::Int, Ne::Int, ndofs::Int, F::AbstractMatrix{Bool})
    n = p + 1
    # the node adjacency, from the corner pairs of every finite sub-cell (Int32: 9 bytes a pair)
    Ii = Int32[]; Jj = Int32[]
    sizehint!(Ii, 64 * p^3 * Ne); sizehint!(Jj, 64 * p^3 * Ne)
    @inbounds for e in 1:Ne, kk in 1:p, jj in 1:p, ii in 1:p
        locs = _q1_locs(ii, jj, kk, n)
        all(c -> all(isfinite, Xn[locs[c], e]), 1:8) || continue
        for a in 1:8, b in 1:8
            push!(Ii, l2g[locs[a], e]); push!(Jj, l2g[locs[b], e])
        end
    end
    A = sparse(Ii, Jj, trues(length(Ii)), ndofs, ndofs, |)
    Ii = Jj = nothing
    Ac = A.colptr; Ar = A.rowval
    nF = [count(view(F, :, fs)) for fs in 1:NF]
    colptr = Vector{Int}(undef, NF * ndofs + 1)
    colptr[1] = 1
    for fs in 1:NF, j in 1:ndofs
        col = (fs - 1) * ndofs + j
        colptr[col + 1] = colptr[col] + nF[fs] * (Ac[j + 1] - Ac[j])
    end
    rowval = Vector{Int}(undef, colptr[end] - 1)
    Threads.@threads for col in 1:(NF * ndofs)
        fs = (col - 1) ÷ ndofs + 1; j = col - (fs - 1) * ndofs
        q = colptr[col]
        @inbounds for ft in 1:NF
            F[ft, fs] || continue
            for k in Ac[j]:(Ac[j + 1] - 1)
                rowval[q] = (ft - 1) * ndofs + Ar[k]; q += 1
            end
        end
    end
    return SparseMatrixCSC(NF * ndofs, NF * ndofs, colptr, rowval, zeros(length(rowval)))
end

# The 8 corners' local indices (column-major) of sub-cell (ii, jj, kk) of an element of `n`³ nodes.
@inline _q1_locs(ii, jj, kk, n) = ntuple(8) do c
    di, dj, dk = _Q1OFF[c]
    (ii + di) + (jj + dj - 1) * n + (kk + dk - 1) * n * n
end

# The 40×40 matrices of element `e`'s sub-cells, into `Kb[:, :, off + s]`, and their corner DOFs
# into `Gb[off + s]` (`(0, …)` for a sub-cell at i⁰, which has none).
function _lor_element!(Kb::Array{Float64, 3}, Gb::Vector{NTuple{8, Int}}, off::Int,
                       e::Int, U::AbstractVector{Float64}, dof::DofHandler{3}, Xn, freedata, full::Bool)
    p = dof.p; n = p + 1; ndofs = dof.ndofs; l2g = dof.local2global
    sc = off
    @inbounds for kk in 1:p, jj in 1:p, ii in 1:p
        sc += 1
        begin
            locs = _q1_locs(ii, jj, kk, n)
            corners = ntuple(c -> Xn[locs[c], e], 8)
            if !all(c -> all(isfinite, c), corners)      # skip i⁰ (compactified) sub-cells
                Gb[sc] = ntuple(_ -> 0, 8)
                continue
            end
            gd = ntuple(c -> l2g[locs[c], e], 8)
            Gb[sc] = gd
            cst = ntuple(c -> ntuple(f -> U[(f - 1) * ndofs + gd[c]], NF), 8)  # corner nodal states
            # accumulated in place in its batch slot, which only this element writes: a 40×40
            # static matrix copied in (`copyto!` from an `MMatrix`) took Julia 1.11 a minute
            # to compile, against 14 s for the whole assembly without it
            Ke = view(Kb, :, :, sc)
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
        end
    end
    return nothing
end

# Each stage of the operator's construction replaces the box's content inside a function of its
# own, `_stage!`, and the collection after it frees the stage's input. In one function body the
# intermediates stayed alive to its end, whatever was assigned over them (the GC roots of a
# frame are not cleared when a value dies): at p = 4 the operator's live memory grew by each
# stage's copy, about 85 GB at p = 10.
@noinline function _stage!(box::Base.RefValue{Any}, f)
    box[] = f(box[])
    return nothing
end

# The LOR operator with its BC rows, mortar-reduced and restricted to the free DOFs: `Mff`.
@noinline function _lor_free_operator(U, dof, mesh, refel, freedata, bc_modify, Ccpl, free, full, mem)
    box = Ref{Any}(nothing)
    _stage!(box, _ -> assemble_loworder_jacobian(U, dof, mesh, refel, freedata; full = full))
    push!(mem, :assembled => _memgb())
    _stage!(box, bc_modify)                                    # add horizon-Robin / shift BC rows
    _reclaim!()                                                # (each copy is 16 GB at p = 10)
    push!(mem, :bc => _memgb())
    if Ccpl === nothing
        _stage!(box, M -> M[free, free])
    else
        # Mortar reduction and restriction at once: `Cfᵀ M Cf` with `Cf = Ccpl[:, free]` is
        # `(Ccplᵀ M Ccpl)[free, free]` bit for bit (the product's columns and rows are
        # independent of the others), without the copy of the whole reduced operator.
        Cf = Ccpl[:, free]
        _stage!(box, M -> transpose(Cf) * M)
        _reclaim!()
        push!(mem, :reduced => _memgb())
        _stage!(box, M -> M * Cf)
    end
    _reclaim!()
    push!(mem, :free => _memgb())
    Mff = box[]::SparseMatrixCSC{Float64, Int}
    box[] = nothing
    return Mff
end

"""
    build_loworder_preconditioner(U, dof, mesh, refel, freedata; bc_modify = identity,
                                  Ccpl = nothing, free, precond = :ilu, τ = 1e-3, scale = false,
                                  full = false, amg_theta = 0.0, amg_cycles = 3) → _PrecOp

Assemble the LOR operator (+ the BC rows `bc_modify` adds, e.g. horizon-Robin / shift / the
fixed lapse's nodal rows), optionally reduce it to the mortar-independent space (`Ccpl` =
`blockdiag(Cmat×NF)`), restrict to the `free` DOFs, and return a `_PrecOp` applying an
approximate inverse of `M_lo_ff`, by `precond`:

* `:ilu` — an incomplete LU, `ilu(M; τ)`. With `scale = true` the matrix is first scaled
  symmetrically to unit diagonal, `S M S` with `S = |diag M|^{-1/2}`, and the preconditioner
  applies `S (ILU(S M S))⁻¹ S`. IncompleteLU's drop rule is ABSOLUTE (`|value| ≥ τ` is
  kept), and the LOR entries scale with the cell size: unscaled, the compactified far field
  (huge cells) dropped nothing — there the "incomplete" factorization was a near-complete
  LU, hours on a pair mesh at p ≥ 4 — while the fine shells near the holes dropped nearly
  everything. Scaled, `τ` is a relative threshold. Its fill is what bounds the solve's
  memory at high p (`nnz(LU) ≈ 4.7 nnz(M)` on the p = 10 pair).
* `:amg` — algebraic multigrid (AlgebraicMultigrid.jl), `amg_cycles` V-cycles per
  application, with memory of order `nnz(M)` (`_amg_preconditioner`). `scale` does not
  apply: aggregation, its strength of connection and Gauss–Seidel are invariant under a
  symmetric diagonal scaling once the near-null vectors are scaled with it, so the
  hierarchy is built on `M` itself, with the constants as near-null space.
"""
function build_loworder_preconditioner(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                                       refel, freedata; bc_modify = identity, Ccpl = nothing,
                                       free::AbstractVector{Int}, precond::Symbol = :ilu, τ::Real = 1.0e-3,
                                       full::Bool = false, scale::Bool = false, amg_theta::Real = 0.0,
                                       amg_cycles::Integer = 3,
                                       verbose::Bool = false)
    precond in (:ilu, :amg) || throw(ArgumentError("precond must be :ilu or :amg, got :$precond"))
    issorted(free) || throw(ArgumentError("build_loworder_preconditioner: `free` must be sorted, " *
                                          "so that each field's free DOFs are one contiguous block"))
    mem = Pair{Symbol, Any}[:start => _memgb()]               # the verbose log's memory probes
    nper = (Ccpl === nothing ? NF * dof.ndofs : size(Ccpl, 2)) ÷ NF   # DOFs per field (field-major)
    ta = @elapsed Mff = _lor_free_operator(U, dof, mesh, refel, freedata, bc_modify, Ccpl, free, full, mem)
    n = length(free)
    nnz_M = nnz(Mff)
    local op
    if precond === :ilu
        local F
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
        verbose && @info "LOR preconditioner (ILU)" n nnz_M nnz_LU = nnz(F.L) + nnz(F.U) scale τ assemble_s = ta ilu_s = tf mem = (; mem..., built = _memgb())
    else
        # Field of each free DOF: `free` is sorted and the coupled vector field-major, so each
        # field's free DOFs are one contiguous range.
        fieldof = [(g - 1) ÷ nper + 1 for g in free]
        ranges = [searchsortedfirst(fieldof, f):searchsortedlast(fieldof, f) for f in 1:NF]
        tf = @elapsed P = _amg_preconditioner(Mff, ranges; theta = amg_theta, cycles = amg_cycles)
        Mff = nothing
        op = _PrecOp((y, x) -> _amg_apply!(y, P, x), n)
        verbose && @info "LOR preconditioner (AMG)" n nnz_M nnz_AMG = _amg_nnz(P) levels = _amg_levels(P) amg_theta amg_cycles assemble_s = ta amg_s = tf mem = (; mem..., built = _memgb())
    end
    verbose && flush(stderr)
    return op
end

# ---- Algebraic multigrid on the LOR operator -----------------------------------------------
# The LOR operator's principal part couples the fields only through the conformal vector
# Laplacian (β¹, β², β³ among themselves); the fixed lapse's nodal rows couple Q to ψ, the
# horizon BC rows ψ to β and Q, and `lor_full`'s reaction terms everything. Its diagonal field
# blocks are symmetric to roundoff, the couplings between fields are not. Each field's diagonal
# block gets its own smoothed-aggregation hierarchy ("unknown-based" AMG: aggregates never mix
# fields, and each fits its own field's constants), and an application is one forward block
# Gauss–Seidel sweep over the fields in the order ψ, β¹, β², β³, Q: field f solves with its
# hierarchy against its right-hand side minus the couplings to the fields before it. That is
# exact for the block-lower-triangular part — the fixed lapse's Q = α̃ψ⁷ rows, which follow ψ —
# and drops only the couplings to later fields. One hierarchy on the whole system, with one
# near-null vector per field, did not precondition at all on the fixed-lapse hole (GMRES at its
# 400 iterations in every Newton step), and Ruge–Stüben took 40 % more iterations than smoothed
# aggregation (HISTORY.md, "AMG preconditioner").

# Coarsest-level solver: a sparse LU (the package's default is a sparse QR) of the coarsest
# operator shifted by 1e-6 of its mean |diagonal|. The LOR operator skips the sub-cells at i⁰,
# so nothing ties a field to the i⁰ Dirichlet values there; with the horizon BCs the excision
# is not Dirichlet either, and a field block is a pure Neumann problem whose constants are
# its null space. Unshifted, the LU of that singular coarse operator returns garbage; a
# rank-revealing QR returns the least-squares solution, whose range lacks the constants, so
# GMRES cannot build the solution's constant part (the shell solve with the Robin and shift
# BCs stalled at ‖R‖ = 0.58 either way). Shifted, the constants are amplified by 1e6, an
# outlier GMRES removes in a step; on a nonsingular coarse operator (a Dirichlet excision) the
# shift is a perturbation of 1e-6 of an approximate coarse correction.
struct _LUCoarse{F}
    F::F
end
function _LUCoarse(A::SparseMatrixCSC)
    n = size(A, 1)
    δ = 1.0e-6 * sum(abs, diag(A)) / max(n, 1)
    return _LUCoarse(lu(A + δ * I))
end
(c::_LUCoarse)(x, b) = (x .= c.F \ b; x)

# One field's block. Rows with no off-diagonal entry in the block — the fixed lapse's nodal Q
# rows, and any row a BC replaced by a nodal constraint — are solved exactly (`x_D = b_D / d_D`),
# and the hierarchy is built on the rest (`A_II`), their columns moved to the right-hand side
# (`b_I − A_ID x_D`). A whole nodal block (the fixed lapse's Q on a conforming mesh) then needs
# no hierarchy, and a replaced row inside a block, which its neighbours' rows still reach, does
# not make the block unsymmetric for the library's Gauss–Seidel (which smooths with `Aᵀ`).
struct _AMGField
    ml::Any                                 # the hierarchy on A_II, or `nothing` if I is empty
    iset::Vector{Int}                       # the block's rows that AMG solves
    dset::Vector{Int}                       # the block's rows solved exactly
    dval::Vector{Float64}                   # their diagonal
    AID::SparseMatrixCSC{Float64, Int}      # A[I, D]
    bI::Vector{Float64}
    xI::Vector{Float64}
end

struct _AMGPrec
    ranges::Vector{UnitRange{Int}}          # the fields' ranges in the free vector
    fields::Vector{_AMGField}
    lower::Vector{SparseMatrixCSC{Float64, Int}}   # M[r_f, 1:first(r_f)-1]: couplings to earlier fields
    cycles::Int
    bbuf::Vector{Vector{Float64}}
    xbuf::Vector{Vector{Float64}}
end

# Smoothed aggregation with symmetric Gauss–Seidel on both sides. The library's Gauss–Seidel
# walks a CSC matrix's columns as rows, so it smooths with Aᵀ: right for a field's interior
# block, which is symmetric to roundoff.
function _amg_hierarchy(A::SparseMatrixCSC{Float64, Int}, theta::Real)
    return smoothed_aggregation(A; strength = SymmetricStrength(Float64(theta)),
                                presmoother = GaussSeidel(SymmetricSweep()),
                                postsmoother = GaussSeidel(SymmetricSweep()),
                                max_levels = 20, max_coarse = 500, coarse_solver = _LUCoarse)
end

function _amg_field(B::SparseMatrixCSC{Float64, Int}, theta::Real)
    n = size(B, 1)
    offdiag = falses(n)
    rows = rowvals(B); vals = nonzeros(B)
    @inbounds for j in 1:n, k in nzrange(B, j)
        (rows[k] != j && vals[k] != 0) && (offdiag[rows[k]] = true)
    end
    d = diag(B)
    dset = [i for i in 1:n if !offdiag[i] && d[i] != 0]
    iset = isempty(dset) ? collect(1:n) : [i for i in 1:n if offdiag[i] || d[i] == 0]
    if isempty(dset)
        AII = B; AID = spzeros(n, 0)
    else
        AII = B[iset, iset]; AID = B[iset, dset]
    end
    ml = isempty(iset) ? nothing : _amg_hierarchy(AII, theta)
    return _AMGField(ml, iset, dset, d[dset], AID, zeros(length(iset)), zeros(length(iset)))
end

function _amg_preconditioner(Mff::SparseMatrixCSC{Float64, Int}, franges::Vector{UnitRange{Int}};
                             theta::Real = 0.0, cycles::Integer = 3)
    cycles >= 1 || throw(ArgumentError("amg_cycles must be at least 1, got $cycles"))
    ranges = [r for r in franges if !isempty(r)]
    # The fields' hierarchies are independent: build them side by side.
    tasks = [@spawn _amg_field(Mff[r, r], theta) for r in ranges]
    fields = [fetch(t) for t in tasks]
    lower = [Mff[r, 1:(first(r) - 1)] for r in ranges]
    return _AMGPrec(ranges, fields, lower, Int(cycles), [zeros(length(r)) for r in ranges],
                    [zeros(length(r)) for r in ranges])
end

# y = P⁻¹x: a forward block Gauss–Seidel sweep, each field `cycles` V-cycles from zero.
function _amg_apply!(y::AbstractVector, P::_AMGPrec, x::AbstractVector)
    for (k, r) in enumerate(P.ranges)
        bk = P.bbuf[k]; xk = P.xbuf[k]; F = P.fields[k]
        copyto!(bk, view(x, r))
        L = P.lower[k]
        nnz(L) > 0 && mul!(bk, L, view(y, 1:(first(r) - 1)), -1.0, 1.0)
        @inbounds for (q, i) in enumerate(F.dset)
            xk[i] = bk[i] / F.dval[q]
        end
        if F.ml !== nothing
            @inbounds for (q, i) in enumerate(F.iset)
                F.bI[q] = bk[i]
            end
            isempty(F.dset) || mul!(F.bI, F.AID, view(xk, F.dset), -1.0, 1.0)
            fill!(F.xI, 0.0)
            AlgebraicMultigrid._solve!(F.xI, F.ml, F.bI; maxiter = P.cycles, calculate_residual = false)
            @inbounds for (q, i) in enumerate(F.iset)
                xk[i] = F.xI[q]
            end
        end
        copyto!(view(y, r), xk)
    end
    return y
end

# Nonzeros held by the preconditioner: every level's operator and prolongator (R = Pᵀ is a
# lazy adjoint), the coarsest operator, the eliminated rows' columns, and the couplings
# between fields.
function _amg_nnz(P::_AMGPrec)
    s = sum(nnz, P.lower; init = 0)
    for F in P.fields
        s += nnz(F.AID) + length(F.dval)
        F.ml === nothing && continue
        s += nnz(F.ml.final_A)
        for l in F.ml.levels
            s += nnz(l.A) + nnz(l.P)
        end
    end
    return s
end
_amg_levels(P::_AMGPrec) = [F.ml === nothing ? 0 : length(F.ml.levels) + 1 for F in P.fields]
