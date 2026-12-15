# Matrix-free coupled XCTS Jacobian — forward (J·v) and adjoint (Jᵀ·w) applies that never
# assemble the O((p+1)⁶) matrix. Both reuse the SAME pointwise tangent `dG = ∂_fluxsource/∂state`
# (20×20 ForwardDiff, [coupled.jl]) that the assembled Jacobian uses, so:
#   * forward `_bulk_jvp!`  = E·dG·I applied to v  ≡ (assembled J_bulk)·v to machine precision,
#   * adjoint `_bulk_vjp!`  = Iᵀ·dGᵀ·Eᵀ applied to w ≡ (assembled J_bulk)ᵀ·w exactly,
# where I is the trial injection (local DOFs → 20-state via value/grad bases, `_SVALCOL`/`_SGRADCOL`)
# and E is the test contraction (20-flux/source → local DOFs via test value/grad bases, the map in
# `_accum_test!`). Being literal transposes, they satisfy ⟨w, Jv⟩ = ⟨Jᵀw, v⟩ to round-off.
#
# `matfree_jvp_ad` (ForwardDiff.derivative through the residual) is kept as an independent oracle for
# the consistency test. The BC (horizon-Robin / shift) tangents are cheap sparse boundary/algebraic
# matrices — the operator (below) adds them (and their transpose) around these bulk applies; only the
# expensive bulk term is matrix-free.

using ForwardDiff: ForwardDiff
using StaticArrays: SVector, MVector, SMatrix
using LinearAlgebra: mul!, I
using Krylov: gmres

# Pointwise tangent dG (20×20) at Gauss point qf of an element, from its local state `uloc`.
@inline function _dg_at(uloc, qf, tq, Ji_qf, fd)
    s = _state_at(uloc, qf, tq.nl, tq.V, tq.B, Ji_qf)
    return ForwardDiff.jacobian(z -> _fluxsource(z, fd.γu, fd.γd, fd.Γ, fd.R, fd.K, fd.gK, fd.u, fd.dtK), s)
end

"""
    precompute_dg(U, dof, mesh, tq, Ji, P) → Matrix{SMatrix{20,20,Float64,400}}
    precompute_dg!(dg, U, dof, mesh, tq, Ji, P) → dg

The pointwise tangent `dG` at every Gauss point `(qf, e)` of the frozen iterate `U`. `dG` is
constant across all Krylov matvecs at a given Newton iterate, so caching it (memory ≈
`nq·Ne·400` floats — O(DOFs), far below the `(p+1)⁶` matrix; 26 GB for the p = 10 pair) makes
each matvec a cheap dense apply instead of re-AD-ing `_fluxsource` at every point. Passed to
`_bulk_jvp!`/`_bulk_vjp!`. `precompute_dg!` refills a cache of size `(nq, Ne)` in place, which
is how `solve_xcts` holds one cache, not one an iterate.
"""
function precompute_dg(U::AbstractVector{Float64}, dof::DofHandler{3}, mesh::Mesh{3},
                       tq::TensorQuadrature{3}, Ji, P)
    dg = Matrix{SMatrix{20, 20, Float64, 400}}(undef, tq.nq, mesh.Ne)
    return precompute_dg!(dg, U, dof, mesh, tq, Ji, P)
end

function precompute_dg!(dg::Matrix{SMatrix{20, 20, Float64, 400}}, U::AbstractVector{Float64},
                        dof::DofHandler{3}, mesh::Mesh{3}, tq::TensorQuadrature{3}, Ji, P)
    size(dg) == (tq.nq, mesh.Ne) ||
        throw(DimensionMismatch("precompute_dg!: the cache is $(size(dg)), the mesh needs $((tq.nq, mesh.Ne))"))
    nl = tq.nl; ndofs = dof.ndofs; l2g = dof.local2global
    # Each element writes only its own `dg[:, e]` columns — no scatter — so the element loop
    # parallelizes directly over disjoint chunks (thread-local `uloc` scratch); result unchanged.
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{Float64}(undef, NF * nl)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                    end
                end
                Jicol = view(Ji, :, e); fdcol = view(P, :, e)
                for qf in 1:tq.nq
                    dg[qf, e] = SMatrix{20, 20, Float64}(_dg_at(uloc, qf, tq, Jicol[qf], fdcol[qf]))
                end
            end
        end
    end
    return dg
end

# Forward bulk apply: y = J_bulk · v (full space, field-major). Threaded like the residual assembly:
# Pass 1 (parallel, disjoint element chunks) computes each element's local J·v into its own column of
# `Yall`; Pass 2 (serial, fixed element order) scatters into `y`. Splitting compute (parallel) from
# scatter (serial) keeps the per-DOF add order — hence the result — BIT-IDENTICAL to the serial code
# and independent of the thread count (so the `test_matfree.jl` machine-precision assertions hold).
function _bulk_jvp!(y::Vector{Float64}, U::AbstractVector{Float64}, v::AbstractVector{Float64},
                    dof::DofHandler{3}, mesh::Mesh{3}, tq::TensorQuadrature{3}, w, Ji, P;
                    dg = nothing, scratch = nothing)
    nl = tq.nl; ndofs = dof.ndofs; l2g = dof.local2global; V = tq.V; B = tq.B
    # Pass-1 per-element output buffer. Reused across matvecs when the caller supplies a `scratch` of
    # the right shape (as `solve_xcts` does), avoiding an O(n) allocation on every GMRES iteration.
    Yall = (scratch !== nothing && size(scratch) == (NF * nl, mesh.Ne)) ? scratch :
           Matrix{Float64}(undef, NF * nl, mesh.Ne)
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{Float64}(undef, NF * nl)
            vloc = Vector{Float64}(undef, NF * nl)
            sinj = MVector{20, Float64}(undef)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                        vloc[(f - 1) * nl + a] = v[(f - 1) * ndofs + g]
                    end
                end
                yloc = view(Yall, :, e)
                fill!(yloc, 0.0)
                Jicol = view(Ji, :, e); wcol = view(w, :, e); fdcol = view(P, :, e)
                for qf in 1:tq.nq
                    Jiq = Jicol[qf]
                    dG = dg === nothing ? _dg_at(uloc, qf, tq, Jiq, fdcol[qf]) : dg[qf, e]
                    # I·vloc → 20-state directional perturbation
                    fill!(sinj, 0.0)
                    for b in 1:nl
                        vb = V[qf, b]; gb = _basis_grad(qf, b, B, Jiq)
                        for gfld in 1:NF
                            c = vloc[(gfld - 1) * nl + b]
                            vc = _SVALCOL[gfld]; gc = _SGRADCOL[gfld]
                            sinj[vc] += vb * c
                            sinj[gc[1]] += gb[1] * c; sinj[gc[2]] += gb[2] * c; sinj[gc[3]] += gb[3] * c
                        end
                    end
                    o = dG * sinj                          # 20-flux/source directional derivative
                    wq = wcol[qf]
                    for a in 1:nl
                        va = V[qf, a]; ga = _basis_grad(qf, a, B, Jiq)
                        yloc[a]        += wq * (ga[1] * o[1] + ga[2] * o[2] + ga[3] * o[3] + va * o[4])
                        yloc[nl + a]   += wq * (ga[1] * o[9] + ga[2] * o[10] + ga[3] * o[11] + va * o[18])
                        yloc[2nl + a]  += wq * (ga[1] * o[12] + ga[2] * o[13] + ga[3] * o[14] + va * o[19])
                        yloc[3nl + a]  += wq * (ga[1] * o[15] + ga[2] * o[16] + ga[3] * o[17] + va * o[20])
                        yloc[4nl + a]  += wq * (ga[1] * o[5] + ga[2] * o[6] + ga[3] * o[7] + va * o[8])
                    end
                end
            end
        end
    end
    fill!(y, 0.0)
    @inbounds for e in 1:mesh.Ne
        for a in 1:nl
            g = l2g[a, e]
            for f in 1:NF
                y[(f - 1) * ndofs + g] += Yall[(f - 1) * nl + a, e]
            end
        end
    end
    return y
end

# Adjoint bulk apply: y = J_bulkᵀ · x  (Iᵀ·dGᵀ·Eᵀ). Exact transpose of `_bulk_jvp!`; same threaded
# two-pass (parallel per-element compute into `Yall`, serial bit-identical scatter into `y`).
function _bulk_vjp!(y::Vector{Float64}, U::AbstractVector{Float64}, x::AbstractVector{Float64},
                    dof::DofHandler{3}, mesh::Mesh{3}, tq::TensorQuadrature{3}, w, Ji, P;
                    dg = nothing, scratch = nothing)
    nl = tq.nl; ndofs = dof.ndofs; l2g = dof.local2global; V = tq.V; B = tq.B
    Yall = (scratch !== nothing && size(scratch) == (NF * nl, mesh.Ne)) ? scratch :
           Matrix{Float64}(undef, NF * nl, mesh.Ne)
    @sync for (lo, hi) in _elem_chunks(mesh.Ne)
        Threads.@spawn begin
            uloc = Vector{Float64}(undef, NF * nl)
            xloc = Vector{Float64}(undef, NF * nl)
            etest = MVector{20, Float64}(undef)
            @inbounds for e in lo:hi
                for a in 1:nl
                    g = l2g[a, e]
                    for f in 1:NF
                        uloc[(f - 1) * nl + a] = U[(f - 1) * ndofs + g]
                        xloc[(f - 1) * nl + a] = x[(f - 1) * ndofs + g]
                    end
                end
                yloc = view(Yall, :, e)
                fill!(yloc, 0.0)
                Jicol = view(Ji, :, e); wcol = view(w, :, e); fdcol = view(P, :, e)
                for qf in 1:tq.nq
                    Jiq = Jicol[qf]
                    dG = dg === nothing ? _dg_at(uloc, qf, tq, Jiq, fdcol[qf]) : dg[qf, e]
                    wq = wcol[qf]
                    # Eᵀ·xloc → 20-vector `etest` (transpose of the `_accum_test!` contraction)
                    fill!(etest, 0.0)
                    for a in 1:nl
                        va = V[qf, a]; ga = _basis_grad(qf, a, B, Jiq)
                        xψ = xloc[a]; xβ1 = xloc[nl + a]; xβ2 = xloc[2nl + a]; xβ3 = xloc[3nl + a]; xQ = xloc[4nl + a]
                        etest[1] += ga[1] * xψ; etest[2] += ga[2] * xψ; etest[3] += ga[3] * xψ; etest[4] += va * xψ
                        etest[5] += ga[1] * xQ; etest[6] += ga[2] * xQ; etest[7] += ga[3] * xQ; etest[8] += va * xQ
                        etest[9] += ga[1] * xβ1; etest[10] += ga[2] * xβ1; etest[11] += ga[3] * xβ1; etest[18] += va * xβ1
                        etest[12] += ga[1] * xβ2; etest[13] += ga[2] * xβ2; etest[14] += ga[3] * xβ2; etest[19] += va * xβ2
                        etest[15] += ga[1] * xβ3; etest[16] += ga[2] * xβ3; etest[17] += ga[3] * xβ3; etest[20] += va * xβ3
                    end
                    for k in 1:20
                        etest[k] *= wq
                    end
                    dvec = transpose(dG) * etest           # dGᵀ · Eᵀ x
                    # Iᵀ·dvec → yloc (trial injection transpose)
                    for b in 1:nl
                        vb = V[qf, b]; gb = _basis_grad(qf, b, B, Jiq)
                        for gfld in 1:NF
                            vc = _SVALCOL[gfld]; gc = _SGRADCOL[gfld]
                            yloc[(gfld - 1) * nl + b] += vb * dvec[vc] +
                                gb[1] * dvec[gc[1]] + gb[2] * dvec[gc[2]] + gb[3] * dvec[gc[3]]
                        end
                    end
                end
            end
        end
    end
    fill!(y, 0.0)
    @inbounds for e in 1:mesh.Ne
        for a in 1:nl
            g = l2g[a, e]
            for f in 1:NF
                y[(f - 1) * ndofs + g] += Yall[(f - 1) * nl + a, e]
            end
        end
    end
    return y
end

"""
    matfree_jvp_ad(residual, U, v) → Vector

Independent oracle for the forward JVP: the directional derivative of the (full) residual closure
via ForwardDiff. Consistent with the residual's tangent by construction; used to cross-check the
hand-written `_bulk_jvp!` (+ BC terms).
"""
matfree_jvp_ad(residual, U::AbstractVector{Float64}, v::AbstractVector{Float64}) =
    ForwardDiff.derivative(ε -> residual(U .+ ε .* v), 0.0)

# ---------------------------------------------------------------------------------------------
# Krylov-compatible wrapper around a matrix-free apply `ap!(y, x) = A·x`, and a GMRES solve with
# an (optional) preconditioner `N` (a `_PrecOp` doing `ldiv!(y, F, x)` with the LOR ILU factor).
struct _FreeOp
    n  :: Int
    ap :: Function            # ap(y, x): y .= A·x
end
Base.size(op::_FreeOp) = (op.n, op.n)
Base.size(op::_FreeOp, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::_FreeOp) = Float64
LinearAlgebra.mul!(y::AbstractVector, op::_FreeOp, x::AbstractVector) = (op.ap(y, x); y)

"""
    matfree_gmres(applyJ!, b, n; N = I, rtol, itmax, memory, verbose) → (x, stats)

Solve `A·x = b` for a matrix-free operator whose action is `applyJ!(y, x)` (y .= A·x), with
right-preconditioner `N` (default identity). Thin wrapper over `Krylov.gmres`.
"""
function matfree_gmres(applyJ!, b::AbstractVector{Float64}, n::Integer; N = I,
                       rtol::Real = 1.0e-8, itmax::Integer = 400, memory::Integer = 100,
                       verbose::Bool = false)
    op = _FreeOp(Int(n), applyJ!)
    x, st = gmres(op, b; N = N, ldiv = false, rtol = Float64(rtol), itmax = Int(itmax), memory = Int(memory))
    verbose && @info "matfree-gmres" niter = st.niter solved = st.solved
    return x, st
end
