"""
    XCTS

Solve the Einstein constraint equations in the Extended Conformal Thin-Sandwich
(XCTS) formulation, discretized with the continuous-Galerkin spectral-element
operators of `HexCGSEM` on the conforming, compactifiable, excisable hexahedral
meshes of `HexMeshes`. The target is high-accuracy (≤ 1e-10) initial data for
binary superposed-Kerr-Schild black holes in a domain compactified to spatial
infinity i⁰.

# Layers (built per the milestone plan)

* `newton.jl`      — `newton_solve`, the Newton iteration for a scalar
                     variable-coefficient nonlinear elliptic problem (the engine
                     for the Hamiltonian constraint), using the
                     conditioning-insensitive sparse Cholesky of
                     `HexCGSEM.solve_dirichlet` per step.
* `freedata.jl`    — `SuperposedKerrSchild` free data and the XCTS conformal
                     fields (`inverse_conformal_metric` γ̃⁻¹, `conformal_factor`
                     ψ_exact, `conformal_ricci_scalar` R̃, `mean_curvature` K,
                     `conformal_AA` W), ported from the validated SolveConstraints
                     implementation (SpacetimeMetrics-only).
* `hamiltonian.jl` — `solve_hamiltonian`, the conformal-factor (Hamiltonian
                     constraint) solve on a compactified, excised mesh.
* `diagnostics.jl` — `apparent_horizon` / `horizon_quantities`: horizon area,
                     irreducible / Christodoulou mass, and Korzyński spin via the
                     `ApparentHorizonFinder` / `KorzynskiSpin` adapters.
* `coupled.jl`     — `solve_xcts`, the full 5-field coupled solve (ψ, βⁱ, Q) with
                     an element-AD Jacobian and a non-symmetric LU Newton step.
"""
module XCTS

include("newton.jl")
include("freedata.jl")
include("horizon_bc.jl")
include("hamiltonian.jl")
include("diagnostics.jl")
include("coupled.jl")
include("constraints.jl")
include("adm.jl")

export newton_solve, NewtonResult
export SuperposedKerrSchild, SuperposedKerrSchildSpEC, ConformalSlice
export spatial_metric, extrinsic_curvature, mean_curvature, lapse, shift, adm_fields
export conformal_factor, inverse_conformal_metric, conformal_metric, conformal_christoffel
export conformal_ricci_scalar, conformal_AA, conformal_hamiltonian_residual
export solve_hamiltonian
export horizon_bc_cache, horizon_bc_load, horizon_bc_reaction, horizon_bc_residual, lapse_robin_background_a
export apparent_horizon, horizon_quantities
export solve_xcts, assemble_coupled_residual, assemble_coupled_jacobian, assemble_coupled_jacobian_tangent
export christoffel_from_fields, ricci_from_fields, hamiltonian_from_fields, momentum_from_fields
export hamiltonian_constraint, momentum_constraint, constraint_norms, constraint_norms_exact
export adm_quantities

end # module XCTS
