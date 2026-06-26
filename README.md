# XCTS.jl

High-accuracy initial data for the Einstein equations: solve the constraints in
the **Extended Conformal Thin-Sandwich (XCTS)** formulation, discretized with the
continuous-Galerkin spectral-element operators of
[HexCGSEM](../HexCGSEM) on the conforming, compactifiable, excisable hexahedral
meshes of [HexMeshes](../HexMeshes). Free data is **superposed Kerr-Schild** (SKS)
— arbitrary masses and spins, *no spin ceiling* — from
[SpacetimeMetrics](../SpacetimeMetrics).

The target is binary black holes in a domain **compactified to spatial infinity
i⁰**, to **1e-10 or better**, running threaded on one 64-core node. This is the
structured/spectral, exact-geometry successor to the Gridap-based
[SolveConstraints](../SolveConstraints) prototype, whose physics was validated but
whose unstructured curved-tet meshes capped accuracy at ~2e-4.

## Why this stack

The conformal Laplacian `∇̃²` of the XCTS system is a **variable-coefficient**
elliptic operator with coefficient `γ̃⁻¹(x)` (the inverse conformal metric). On the
spectral-element stack this is a small extension of the constant-coefficient
stiffness — the element Jacobian already carries the curvilinear and compactifying
geometry, so the coefficient is just evaluated at the (strictly interior) Gauss
points. The pointwise nonlinearity (`ψ⁵`, `ψ⁻⁷`) gives an analytic, cheap Newton
Jacobian, and the conditioning-insensitive sparse Cholesky of `solve_dirichlet`
handles the ill-conditioned compactified operator.

## Status / milestones

* **M0 ✅** — Generic variable-coefficient nonlinear elliptic machinery added to
  HexCGSEM (variable-coefficient stiffness, reaction, nonlinear load/Jacobian) and
  a generic `newton_solve` in this package. Validated on a manufactured nonlinear
  anisotropic problem: quadratic Newton convergence, spectral p-convergence to
  machine precision.
* **M1 ✅** — Single-BH scalar Hamiltonian constraint (`solve_hamiltonian`). Spectral
  convergence to **machine precision** (Schwarzschild rel L² 7.6e-7 → 3.4e-14 over
  p=2→8); no BC floor; spinning Kerr to a=0.9 with no spin ceiling.
* **M2 ✅** — Horizon / spin / mass diagnostics (`apparent_horizon`,
  `horizon_quantities`): horizon area, Christodoulou mass, Korzyński spin recovered
  to ~6 digits for Kerr (incl. high spin).
* **M3 ✅** — Full 5-field coupled solve (ψ, βⁱ, Q) (`solve_xcts`). Quadratic Newton;
  spectral convergence of all three fields (p=2→4: relψ 7.5e-5→8.9e-7, relβ
  2.7e-2→1.1e-3, relQ 4.2e-4→4.6e-6). Default **pointwise-tangent** Jacobian (AD the
  per-Gauss flux/source map, verified to match a matrix-free JVP to ~1e-15; ~20×
  faster than element-AD). `method=:lu`/`:gmres` also available.
* **M4 ✅** — Binary superposed-Kerr-Schild on the touching two-ball mesh,
  compactified to i⁰, close centres (±1.5). Coupled solve converges quadratically
  (residual → 1e-12); each hole carries an apparent horizon. Free data superposes
  the **3+1 ADM variables** (α−1, βⁱ, γ−δ), not the 4-metric — the latter breaks
  the lapse signature for close holes. (Full-strength holes have a *common*
  apparent horizon, but that strong regime does not converge with the current
  solver — see notes; would need higher resolution / width-continuation.)
* **M5 ✅** — Runs on the Symmetry HPC system (single 64-core `amddebugq` node).
  Single-BH Hamiltonian solve gives bit-identical accuracy (relL2=1.4e-11) at
  1/8/64 threads. Threaded assembly scales ~6×; the sparse Cholesky is a ~2–3s
  serial floor, so the direct-solver full-solve plateaus ~2× — matrix-free
  Jacobi-CG (threaded, no factorization) is the lever for genuine 64-core
  throughput at large sizes. Launchers: `run_scaling.sh` / `launch_m5.sh`.
* **Next** — matrix-free CG backend (64-core throughput); binary common-horizon
  convergence (higher p / width-continuation); FE point-evaluation for
  solved-data horizons and ADM mass at i⁰.

## Usage

```julia
using XCTS, HexMeshes
m = SuperposedKerrSchild([(mass = 1.0, spin = 0.6)])   # single spinning hole
mesh = make_compactified_shell_mesh(Float64, 1.5, 3; M_r = 5)   # excision R1=1.5, i⁰ outer
sol = solve_hamiltonian(m, mesh, 8)                    # degree-8 spectral elements
@show sol.relL2                                        # rel L² error vs analytic ψ
```

See `examples/solve_single_bh.jl` for a convergence study.
