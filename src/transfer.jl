# Mesh-to-mesh transfer of a solved coupled XCTS field vector, for warm-starting a
# continuation step when the mesh TOPOLOGY changed (so the previous solution can no
# longer be reused verbatim — a cold start does not converge for a close binary).
#
# We do NOT evaluate `U_old` at the same physical point as each new DOF: a new point
# near a moved/shrunk hole would land in the OLD mesh's excised region, and filling it
# from the analytic background there would inject a discontinuity into the seed and break
# Newton. Instead we transfer through a coordinate transformation that maps the new domain
# onto the old domain RESPECTING the holes — the meshes' shared patch structure provides
# it. Both meshes (same masses, same regime) carry the same patch table (the same
# hole-inflation / fill / shell patches in the same order; only cell counts and node
# coordinates differ). A point at fractional position ξ inside patch P of the new mesh is
# mapped to the point at the SAME fractional ξ inside patch P of the old mesh
# (`Φ = patch_to_global(old) ∘ global_to_patch(new)`). So the new excision sphere (a patch
# face) maps to the old excision sphere, the new outer boundary to the old outer boundary,
# and Φ is continuous across shared patch faces — no point ever maps into an excised region
# and the seed is globally smooth. We never materialise x_old = Φ(x_new); we go straight
# from the new mesh's (patch, ξ_patch) to the old mesh's (element, ξ_ref) and interpolate.

using SpacetimeMetrics: AbstractMetric
using HexMeshes: Mesh, locate_patch, global_to_patch, locate_element_in_patch, tensor_interp
using HexCGSEM: DofHandler, ReferenceElement, dof_coords
using StaticArrays: SVector

"""
    transfer_solution(U_old, dof_old, mesh_old, dof_new, mesh_new, refel, m_new) -> Vector

Transfer a solved coupled XCTS field vector `U_old` (field-major `[ψ; β¹; β²; β³; Q]` on
`mesh_old`/`dof_old`) onto `mesh_new`/`dof_new` at the same polynomial degree `refel.p`, for
use as a continuation warm start (`u0`) when the mesh topology changed. The transfer is the
structural patch-fraction coordinate map described at the top of this file: for each new DOF
it finds the new mesh's structural patch and patch-local coordinate, then evaluates `U_old`
at the SAME patch-local coordinate of the old mesh's corresponding patch via tensor-product
Lagrange interpolation. This follows the moving holes (new excision → old excision), so the
seed is globally smooth with no excised-region discontinuity.

When the meshes have identical topology this reproduces `U_old` exactly (every new GLL node
maps to its old twin), so it is a strict generalisation of the verbatim `u0 = U_prev` reuse —
prefer the verbatim copy there, as it is cheaper. The analytic-`m_new` background fallback is
a safety net for the rare case of a genuine patch-SET mismatch (a touching↔gap regime
crossing, which the continuation avoids by staying in the touching regime); it should not fire
in normal use.

The positional `refel` is the NEW mesh's reference element (degree `p_new`). For an adaptive
`p`-refinement step (the old solution is degree `p_old ≠ p_new`), pass the old degree's
reference element as the `refel_old` keyword: the old element field is then gathered and
interpolated at its own degree while the new DOF coordinates use `refel`. `refel_old` defaults
to `refel` (equal degree), so existing equal-`p` callers are unaffected. Combined with the
patch-fraction map this covers all adaptive moves: `h`-refinement (mesh knobs change, same `p`),
`p`-refinement (same mesh, degree changes), or both at once.
"""
function transfer_solution(U_old::AbstractVector, dof_old::DofHandler{3}, mesh_old::Mesh{3},
                           dof_new::DofHandler{3}, mesh_new::Mesh{3}, refel::ReferenceElement,
                           m_new::AbstractMetric; refel_old::ReferenceElement = refel)
    nd_new = dof_new.ndofs
    nd_old = dof_old.ndofs
    nl_old = dof_old.nlocal
    N_old = refel_old.p + 1
    npatch_old = length(mesh_old.patch_desc)
    coords = dof_coords(dof_new, mesh_new, refel)         # NEW DOF coords at degree p_new
    U_new = zeros(Float64, NF * nd_new)
    ue = Array{Float64, 3}(undef, N_old, N_old, N_old)    # OLD element field buffer (degree p_old)
    @inbounds for g in 1:nd_new
        x = coords[g]
        if !all(isfinite, x)                        # i⁰ node → compactified flat seed (ψ=1, Q=1, β=0)
            U_new[g] = 1.0
            U_new[4 * nd_new + g] = 1.0
            continue
        end
        xv = SVector{3, Float64}(x[1], x[2], x[3])
        pidx = locate_patch(mesh_new, xv)           # structural patch of the NEW point
        if pidx == 0 || pidx > npatch_old           # not in any patch / patch-set mismatch → background
            fv = _exact_fields(m_new, xv)
            for f in 1:NF
                U_new[(f - 1) * nd_new + g] = fv[f]
            end
            continue
        end
        ξp = global_to_patch(mesh_new.patch_desc[pidx], xv)   # patch-fractional coords in NEW patch
        e, ξ = locate_element_in_patch(mesh_old, pidx, ξp)    # SAME fractional coords, OLD mesh
        for f in 1:NF
            for nd in 1:nl_old
                ue[nd] = U_old[(f - 1) * nd_old + dof_old.local2global[nd, e]]
            end
            U_new[(f - 1) * nd_new + g] = tensor_interp(ue, ξ[1], ξ[2], ξ[3], refel_old.nodes)
        end
    end
    return U_new
end
