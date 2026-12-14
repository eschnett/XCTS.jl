# XCTS.jl — design

The current design of the package and the reasons for it. For users, see
[README.md](README.md); for how the package got here, see [HISTORY.md](HISTORY.md).

## Contents

- [Purpose and requirements](#purpose-and-requirements)
  - [What is solved](#what-is-solved)
  - [Accuracy and diagnostics](#accuracy-and-diagnostics)
- [Method](#method)
  - [Discretization](#discretization)
  - [Free data ("background") and ansatz](#free-data-background-and-ansatz)
  - [Initial guess (Newton)](#initial-guess-newton)
  - [Boundary conditions](#boundary-conditions)
- [Code structure](#code-structure)
- [Tests](#tests)
- [Measurements](#measurements)
- [Known limitations](#known-limitations)

## Purpose and requirements

Solve the constraint equations of general relativity in the XCTS (Extended
Conformal Thin-Sandwich) formulation, producing high-accuracy binary-black-hole
initial data.

### What is solved

- The five XCTS fields: conformal factor ψ, shift βⁱ, and Q = αψ.
- Support either a single black hole (for testing) or two black holes, on a
  domain compactified to spatial infinity i⁰.

**Inconsistent:** this section and [Free data](#free-data-background-and-ansatz) describe
solved lapse and superposed Kerr-Schild free data only, while `solve_xcts` also has
`lapse = :fixed` (standard XCTS: the densitized lapse αψ⁻⁶ of the free data, only the
Hamiltonian and momentum constraints solved), and `examples/harmonic_*.jl` use superposed
`SpacetimeMetrics.Harmonic` free data with a Dirichlet inner boundary
(`horizon_bc = false`).

### Accuracy and diagnostics

- For each setup (positions, masses, spins, …), choose a reasonable mesh (vary it
  to confirm it is at least roughly optimal) and solve to an accuracy of about
  10⁻¹⁰.
- Measure the ADM constraints (independently evaluated, `constraints.jl`) to
  ensure correctness.
- Report the ADM mass, linear momentum, and angular momentum (`adm_quantities`,
  surface integral at i⁰) and the masses and spins of the individual black holes
  (`horizon_quantities`). Note that
  M_ADM < M_AH (single or common horizon) or M_ADM < M_AH1 + M_AH2 is physically
  possible because the binding energy is negative.

The diagnostic functions:

* `constraint_norms` / `constraint_norms_exact` — the Hamiltonian and momentum constraints
  evaluated through an **independent** code path (not the XCTS operator).
* `adm_quantities` — ADM mass and spin from a surface integral at i⁰.
* `apparent_horizon` / `horizon_quantities` — horizon area, irreducible / Christodoulou
  mass, and Korzyński spin, on the background or the solved data.

## Method

### Discretization

- **Meshes:** mortar meshes with excised sphere(s) from HexMeshes —
  `make_one_hole_ball_mortar_mesh` / `make_two_hole_ball_mortar_mesh`, with the
  outer radius `R2 = Inf` so the outer boundary is i⁰. The non-conforming mortar
  coupling lets the fine near-hole resolution decouple from a coarse far field.
- **Operators:** HexCGSEM continuous-Galerkin spectral elements.
- **Linear solver:** **matrix-free Newton–Krylov** (`linear = :matrix_free`, the default).
  Each Newton step applies the coupled Jacobian without assembling it — a forward JVP
  (ForwardDiff of the residual's pointwise tangent) and adjoint VJP (its transpose), driving
  GMRES preconditioned by a **sparse low-order-refined (LOR) operator**: a trilinear-`Q1`
  discretization of the operator's principal part on the GLL collocation nodes (O(DOFs) memory,
  ILU-factored). This avoids the O((p+1)⁶) assembled-Jacobian memory wall — e.g. p=6 single-BH
  (~3×10⁵ coupled DOFs) runs in ≈9 GB, on a laptop, where the assembled path needs tens of GB.
  Both `globalization = :linesearch` and `:dogleg` (adjoint-based Cauchy step) work matrix-free.
  The assembled paths — `linear = :ilu_gmres` (ILU-GMRES) and `:lu` (direct UMFPACK) — are kept
  for small single-BH validation (`:lu` reaches machine precision); the full Jacobian is
  assembled only on those paths.

Why this stack: the conformal Laplacian `∇̃²` of the XCTS system is a
**variable-coefficient** elliptic operator with coefficient `γ̃⁻¹(x)` (the inverse
conformal metric). On the spectral-element stack this is a small extension of the
constant-coefficient stiffness — the element Jacobian already carries the curvilinear and
compactifying geometry, so the coefficient is just evaluated at the (strictly interior)
Gauss points. The pointwise nonlinearity (ψ⁵, ψ⁻⁷) gives an analytic, cheap
pointwise-tangent Jacobian. The **mortar** mesh decouples the fine near-hole resolution
from a coarse far field (the quality fix the conforming two-ball frustum O-grid could not
provide), and preconditioned Newton–Krylov is the resolution-scalable solver that
production XCTS codes use in place of a global direct factorization; doing it matrix-free
keeps memory O(DOFs) at high p. The structured, exact-geometry discretization replaces an
earlier unstructured one ([HISTORY.md](HISTORY.md#origin)).

### Free data ("background") and ansatz

- Superpose two Kerr-Schild black holes using the SpEC "direct-K" construction
  (`SuperposedKerrSchildSpEC`): the conformal metric γ̃ from the 3+1-ADM
  reassembly of the superposed holes, and the mean curvature directly as
  K = Σₐ wₐ Kₐ, with a Gaussian attenuation wₐ = exp(−|x − cₐ|² / ℓ²),
  attenuation width ℓ ≈ the separation d.
- Arbitrary per-hole masses and spins; positions are free parameters.
- **Momenta:** each hole may move (`velocity` in `SuperposedKerrSchild`; `v=`/`vr=` in
  `examples/harmonic_holes.jl`), boosted before it is placed. A moving hole's conformal
  metric changes in time, so the free data include `ũ_ij = ∂_t γ̃_ij` at `t = 0`
  (`conformal_time_derivative`), and every use of the conformal traceless extrinsic
  curvature takes `Ã^{ij} = (ψ⁷/2Q)[(L̃β)^{ij} − ũ^{ij}]`: the solver's kernels, the
  independent constraints, `solved_spacetime` and the horizon BC. With it a single
  boosted hole is an exact solution, and the solve returns it
  ([Measurements](#measurements)); with `ũ = 0` it does not, and P_ADM is wrong. `ũ = 0`
  for holes at rest. The free data record each hole's velocity (`velocities`), which the
  excision shift condition uses ([Boundary conditions](#boundary-conditions)).
- **∂_t K.** The extended system (`lapse = :solved`) takes ∂_t K from the free data
  (`mean_curvature_time_derivative`; for `SuperposedKerrSchildSpEC`, of the direct sum
  Σₐ wₐ Kₐ). It is zero at rest and −V·∇K for a moving hole. With ∂_t K = 0, as before, a
  boosted hole's P_ADM came out 12% low at every v and resolution; with it, P_ADM/γMv =
  0.985 at p = 3 and 1.006 at p = 4 (v = 0.2), as good as the standard system.
- **(open)** `ũ` and ∂_t K move each hole's own metric but not its attenuation window
  wₐ(x − cₐ), which stays at cₐ; with finite widths the free data's time derivatives miss the
  window's motion.
- A single hole reduces to bare Kerr-Schild (width = Inf; SpEC ≡ 3+1 for one hole).
- **Mass convention:** the individual (bare) masses sum to 1 — e.g. M₁ = M₂ = ½
  for the equal-mass binary, M = 1 for the single hole.

### Initial guess (Newton)

- The superposed background itself (`init = :seed`). For a separation sweep, walk
  the initial guess from well-separated to close holes (warm-start from the
  previous separation; see `examples/continuation_separation.jl`).

### Boundary conditions

- **Inner (excision) — SpEC isolated-horizon conditions (Cook–Pfeiffer 2004)** placing
  the apparent horizon on the excision sphere:
  - ψ: the θ = 0 apparent-horizon Robin condition (CP Eq. 48), evaluated with the
    **solved** extrinsic curvature (J̃ = h̃ⁱʲKᵢⱼ from Ã = (ψ⁷/2Q)L̃β), so the excision is a
    MOTS of the *solution* — nonlinear and coupled to β,ψ,Q (`horizon_bc`).
  - shift: the no-shear condition βⁱ = α sⁱ + vⁱ with v = −Vₐ − Ω⃗ₐ × (x − cₐ) for hole a
    (`shift_bc`). With v = 0 it is a Killing/isolated horizon at rest, β⊥ = α. Both parts of
    v are conformal Killing fields of the round excision sphere, so the horizon stays
    shear-free:
    - **Velocity** −Vₐ: the hole's velocity (`horizon_velocity`, by default the free data's
      `velocity`). This is SpEC's corotating-frame condition seen from the inertial frame,
      β = β_corot − Ω₀ × x with Ω₀ × cₐ = Vₐ, and every moving hole needs it, also when the
      centre of mass is at rest. On a boosted Kerr-Schild horizon β = αs − V holds exactly.
      A hole at v = 0.2 on a round excision at 2M gives P_ADM/γMv = 0.980 at p = 3 and 0.996
      at p = 4 in the standard system, 0.985 and 1.006 in the extended one; without −V,
      Newton stalls.
    - **Spin** −Ω⃗ₐ × (x − cₐ): the horizon's angular velocity (`horizon_omega`, one 3-vector
      per hole); the sign is Kerr's, and `kerr_horizon_omega(M, a⃗)` gives a Kerr hole's
      Ω⃗_H = a⃗/(r₊² + a²). A spinning hole at rest on a round excision at r₊ with Kerr's Ω⃗_H
      comes several times closer to its background than with Ω⃗ = 0 (relβ 1.8e-3 vs 1.0e-2 at
      p = 3, a = 0.3), not onto it: its Kerr-Schild horizon is a spheroid. Corotating holes add
      the orbital Ω₀ to Ω⃗ₐ (the rest of SpEC's −Ω₀ × x about cₐ). The older `spin_omega` about
      `spin_axis` sets Ω⃗ = −Ω_spin â for all holes.
    - **(open)** The Ω⃗_H of a hole that both moves and spins (Kerr's rest-frame value
      changes under the boost) is not worked out.
    - No global orbital-corotation term (see the outer/frame note below).
  - Each excision node belongs to the nearest hole centre: the free data's hole positions
    (also through the `SuperposedKerrSchildSpEC` and `ConformalSlice` wrappers), or
    `horizon_centers`.
  - lapse: **Neumann ∂_s(αψ) = 0** (CP Eq. 59; `lapse_bc = :neumann`, the default), so the
    lapse responds to the companion; `:dirichlet` (pin to background) is also available.
- **Outer (i⁰):** Dirichlet ψ = 1, βⁱ = 0, Q = 1 — the asymptotically-INERTIAL frame.
  SpEC's corotating outer shift βⁱ → (Ω₀ × r)ⁱ diverges at i⁰ and is not representable
  under compactification; orbital motion is instead carried by per-hole boost velocities.
  (`orbital_omega` is deprecated/ignored.) Asymptotic flatness is placed exactly by the
  compactified mesh.

## Code structure

- `src/XCTS.jl` — module, includes, exports; its docstring lists what each file does.
- `src/freedata.jl` — superposed Kerr-Schild free data and XCTS conformal fields.
- `src/horizon_bc.jl` — Cook–Pfeiffer θ = 0 apparent-horizon Robin condition on ψ.
- `src/newton.jl` — `_newton_core`, line-search / dogleg Newton engine.
- `src/coupled.jl` — `solve_xcts`, the 5-field coupled solve (main entry point).
- `src/matfree.jl`, `src/loworder.jl` — matrix-free JVP/VJP and the sparse low-order
  (Q1-on-GLL) ILU preconditioner.
- `src/constraints.jl` — Hamiltonian/momentum constraints via an **independent** code
  path; never reuse the XCTS operator here, or the check is no longer independent.
- `src/adm.jl` — ADM mass, linear and angular momentum at i⁰.
- `src/diagnostics.jl` — apparent horizons, horizon masses and spins.
- `src/transfer.jl` — mesh-to-mesh warm-start transfer.
- `src/adaptive.jl` — `solve_xcts_adaptive`, automated h/p mesh adaptation.
- `examples/` — driver scripts (single BH, binary, separation continuation, adaptive,
  harmonic free data); options are passed as `key=value` arguments or `XCTS_*` env vars.
- `jobs/` — SimLaunch job specs for cluster and laptop runs of the tests and examples.
- `analysis/` — physics validation report and checks.

Several dependencies are sibling checkouts under `~/src/jl/`, wired via `[sources]` in
`Project.toml`: `HexMeshes`, `HexCGSEM`, `SpacetimeMetrics`, `ApparentHorizonFinder`,
`KorzynskiSpin.jl`, `AbstractSphericalHarmonics.jl`. Changes to meshes, operators or
metrics may belong in those packages rather than here.

## Tests

The suite covers the single-BH machine-precision solves, the isolated-horizon BCs (on
conforming and mortar meshes), the matrix-free path against the assembled one, the
independent constraint / ADM diagnostics, the adaptive driver, `ũ` for a boosted hole,
per-hole horizon spins and velocities, and the binary setup and solve. It follows TreeAMR's
[TESTING.md](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md): three nested
tiers chosen by `XCTS_TEST_TIER`, with TreeAMR's runner (`test/shared/TreeTests.jl`, a copy,
since XCTS does not depend on TreeAMR and keeps Julia 1.11). The test files and their
weights are in `test/test_groups.jl`; every file runs on its own.

- **quick** keeps every claim at its cheapest instantiation: the conforming-shell solves
  and BCs, Kerr's horizon angular velocity, β = αs − V on a boosted horizon, ∂_t K of the
  free data and the per-hole shift-BC data (no solve), one
  mortar solve (matrix-free, fixed lapse), the h-refinement path of the
  adaptive driver, the solved-data diagnostics, the constraints on the conforming single
  hole, and the binary setup.
- **gate** adds the instantiations that cost most: the Neumann-lapse solve, the
  isolated-horizon BCs on a mortar mesh, a spinning hole with Kerr's Ω⃗_H and a boosted
  hole with its horizon velocity in both systems (`horizon_bc_tests`), the adaptive p-refinement to
  `p = 5` (`adaptive_tests`), the mortar domain norms (`constraints_tests`), and the
  matrix-free solves on a mortar mesh without BCs and with the Robin and shift BCs
  (`matfree_tests`).
- **full** adds the binary solve (`binary_tests`), which is cluster-sized.

Measured times (2026-12-13):

| Run | Where | Time |
|---|---|---|
| quick | laptop, 3 processes of 1 thread, no bounds checks | 132 s (groups of 131, 80 and 119 s) |
| quick | GitHub, Julia 1, bounds checks forced, 3 processes | job 7m15s, setup included |
| gate | laptop, each file alone at 1 thread | 617 s in all; the heaviest files `adaptive_tests` 151 s, `horizon_bc_tests` 144 s |
| gate | Symmetry, job 638006 (32 cores a run) | bounds-checked at 1 thread 340 s, at 4 threads 170 s |

**(open)** The quick run's peak resident memory on the laptop is 4.9, 4.1 and 3.7 GB in its
three processes, about 12.7 GB, above TESTING.md's 8 GB for the local run.

## Measurements

Convergence, the comparison to SpEC, the independent constraint evaluation and the
mass/spin diagnostics are in [analysis/REPORT.md](analysis/REPORT.md).

**A boosted hole.** One harmonic hole, `M = 1/2`, moving at `v = 0.2`
(`examples/harmonic_holes.jl d=0 v=0.2 pseq=2,4 lapse=fixed`, default mesh, `R1 = 1/8`):
at `p = 4` the solve changes the free data by `3.7·10⁻⁹` in ψ, `1.3·10⁻⁴` in β and
`2.5·10⁻⁸` in Q (relative `L²`), and reads `M_ADM = 0.510292` (exact `γM = 0.510310`),
`P_ADM = 0.102043` (exact `γMv = 0.102062`), `M_irr = 0.499903`. Newton takes three steps
to the residual floor of `1.5·10⁻⁸` at each degree. Without `ũ` the same run gave
`P_ADM = 0.1095` and `M_ADM = 0.5172`, moving away from the exact values with p
([HISTORY.md](HISTORY.md#momenta)).

**Inconsistent:** `analysis/REPORT.md` describes the supported path as using ILU-GMRES,
while [Discretization](#discretization) gives `linear = :matrix_free` as the default.

## Known limitations

The single black hole reaches machine precision; the close common-horizon binary meets a
compactness ceiling set by the superposed seed. Details are in
[README.md](README.md#status).
