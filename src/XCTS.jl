"""
    XCTS

Solve the Einstein constraint equations in the Extended Conformal Thin-Sandwich
(XCTS) formulation for binary (or single, for testing) superposed-Kerr-Schild black
holes, discretized with the continuous-Galerkin spectral-element operators of
`HexCGSEM` on the non-conforming **mortar** meshes of `HexMeshes`, compactified to
spatial infinity i⁰. See `CODE.md` for the supported configuration.

# Layers

* `freedata.jl`    — `SuperposedKerrSchild` (3+1-ADM superposition) and
                     `SuperposedKerrSchildSpEC` (direct-K) free data, and the XCTS
                     conformal fields (`inverse_conformal_metric` γ̃⁻¹,
                     `conformal_factor` ψ, `conformal_ricci_scalar` R̃,
                     `mean_curvature` K, `conformal_AA` W̃), SpacetimeMetrics-only.
* `horizon_bc.jl`  — the Cook–Pfeiffer θ = 0 apparent-horizon Robin condition on ψ
                     (`horizon_bc_*`) for the excision boundary.
* `newton.jl`      — `_newton_core`, the damped/dogleg Newton engine (closures for
                     residual & Jacobian; non-symmetric linear solve injected).
* `coupled.jl`     — `solve_xcts`, the full 5-field coupled solve (ψ, βⁱ, Q) with the
                     pointwise-tangent Jacobian, ILU-GMRES / LU, isolated-horizon
                     excision BCs (ψ Robin + no-shear shift), and mortar coupling.
* `diagnostics.jl` — `apparent_horizon` / `horizon_quantities`: horizon area,
                     irreducible / Christodoulou mass, Korzyński spin (background or
                     solved data) via the `ApparentHorizonFinder` / `KorzynskiSpin`
                     adapters.
* `constraints.jl` — independent ADM Hamiltonian/momentum constraint evaluation.
* `adm.jl`         — `adm_quantities`: ADM mass, linear & angular momentum by an i⁰ surface integral.
* `transfer.jl`    — `transfer_solution`: mesh-to-mesh warm-start transfer of a solved field
                     vector via the shared patch structure (continuation across topology change).
* `adaptive.jl`    — `solve_xcts_adaptive`: convergence-driven mesh adaptation (spectral-decay +
                     constraint indicators, per-region h / global-p refinement, quality guard,
                     transfer warm-start) that automates the choice of mesh parameters.
* `io.jl`          — `save_solution` / `load_solution`: a solution as an HDF5 file that
                     depends on neither Julia's version nor XCTS's types.
"""
module XCTS

include("newton.jl")
include("freedata.jl")
include("horizon_bc.jl")
include("diagnostics.jl")
include("coupled.jl")
include("matfree.jl")
include("loworder.jl")
include("constraints.jl")
include("adm.jl")
include("transfer.jl")
include("adaptive.jl")
include("io.jl")

export NewtonResult
export SuperposedKerrSchild, SuperposedKerrSchildSpEC, ConformalSlice
export spatial_metric, extrinsic_curvature, mean_curvature, lapse, shift, adm_fields
export conformal_factor, inverse_conformal_metric, conformal_metric, conformal_christoffel
export conformal_ricci_scalar, conformal_AA, conformal_hamiltonian_residual, conformal_time_derivative, mean_curvature_time_derivative
export horizon_bc_cache, horizon_bc_load, horizon_bc_reaction, horizon_bc_residual, kerr_horizon_omega
export apparent_horizon, horizon_quantities, solved_spacetime
export solve_xcts, assemble_coupled_residual, assemble_coupled_jacobian_tangent
export christoffel_from_fields, ricci_from_fields, hamiltonian_from_fields, momentum_from_fields
export hamiltonian_constraint, momentum_constraint, constraint_norms, constraint_norms_exact
export adm_quantities
export transfer_solution
export solve_xcts_adaptive
export save_solution, load_solution, harmonic_holes_free_data

end # module XCTS
