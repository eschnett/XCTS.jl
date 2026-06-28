# Analysis of the XCTS superposed-Kerr-Schild initial data

*Physical validation of the binary-black-hole initial data produced by `XCTS.jl` in its
cleaned, single-supported-path form (mortar mesh + SpEC free data + isolated-horizon
excision BCs + ILU-GMRES; see [`../GOAL.md`](../GOAL.md)): convergence, comparison to the
same-approach SpEC code, independent ADM-constraint evaluation, and horizon/spin
diagnostics.*

> **Re-validated on the cleaned package (2026-06-28, Symmetry, 64-core).** This replaces
> the earlier *mass*-continuation campaign tables; the supported path now reaches the
> close binary by **separation** continuation (`../continuation_separation.jl`). What is
> re-confirmed here: the full unit suite (131 tests) is green on the cluster; single-BH
> data converges spectrally to machine precision; and the binary **solve** converges down
> to a close separation via warm-started separation continuation. What is **not** settled:
> trustworthy ADM-mass / horizon-mass numbers for the close binary (§4) — the quick
> solved-data diagnostics misbehave in the apparent-horizon-BC setup — so the Penrose
> validity of the close binary remains open.

---

## 0. Method in one paragraph

`XCTS.jl` solves the Einstein constraints in the **Extended Conformal Thin-Sandwich**
form for five fields (conformal factor ψ, shift βⁱ, Q = αψ) on **continuous-Galerkin
spectral-element** meshes (`HexCGSEM`/`HexMeshes`) **compactified to spatial infinity i⁰**,
with non-conforming **mortar** coupling that decouples fine near-hole resolution from a
coarse far field. The free data is a **superposition of Kerr-Schild black holes**
(`SuperposedKerrSchildSpEC`, direct mean curvature K = Σₐ wₐ Kₐ, Gaussian attenuation
width ≈ separation d). The excision boundary carries the **SpEC isolated-horizon**
conditions (Cook–Pfeiffer θ = 0 Robin on ψ + no-shear shift). Each Newton step uses a
pointwise-tangent Jacobian solved by **ILU-preconditioned GMRES**. An *independent* code
path (`src/constraints.jl`) re-evaluates the Hamiltonian and momentum constraints, and
`src/adm.jl` / `src/diagnostics.jl` measure the ADM mass/spin and horizon mass/spin.

---

## 1. Convergence — re-validated

**Single black hole (for testing).** Full coupled solve on a one-hole mortar mesh with the
isolated-horizon BCs (direct LU). Spectral p-convergence to the analytic Kerr-Schild
background, far past the ~2e-4 cap of the old unstructured-curved-tet (Gridap)
discretization:

| p | rel ψ | rel β | rel Q |
|---|---|---|---|
| 2 | 4.96e-6 | 2.20e-3 | 2.84e-5 |
| 4 | 2.22e-8 | 9.04e-6 | 6.25e-8 |

Higher p and a finer near-hole `M` reach ~1e-10 (heavier with the direct LU).

**Binary — separation continuation (Symmetry, p=2, M = ½ each, R1 = r₊ = 2M = 1).** Walk
the separation d from well-separated → close, warm-starting each step. With `A = 2d` the
mesh topology is d-independent (identical element count and DofHandler numbering), so the
warm start is the previous solution verbatim (`u0 = U_prev`) — a co-moving continuation.
The solve converges (‖R‖ ≪ the 1e-4 accept) at **every** step down to the close target:

| d | Newton iters | ‖R‖ first → last | ILU-GMRES inner iters |
|---|---|---|---|
| 8.0 (anchor, cold) | 6 | 2.0e+1 → 1.5e-8 | ~12–28 |
| 7.0 | 3 | 5.9e-1 → 1.4e-8 | resolution-independent |
| 5.5 | 3 | 1.3e+0 → 1.1e-8 | |
| 3.5 | 5 | 3.3e+0 → 5.8e-9 | |
| 2.2 | 11 | 5.5e+0 → 5.3e-9 | |

The whole ramp ran in ~5.5 min on one 64-core node. The ILU-GMRES inner solve is
**resolution-independent** (~12–28 iterations, `solved=true`), exactly as the preconditioned
Newton-Krylov literature predicts, and avoids the O(N²) direct-LU fill-in.

**Sharper statement.** This is a real improvement over the earlier campaign: the previous
*3+1, full-strength (width=∞)* binary stalled at a per-hole **compactness ceiling**
(M≈0.30/hole, resolution-robust) — a *seed-quality* limit, not a solver/mesh limit. The
cleaned path combines the two free-data and BC choices that the campaign identified as the
fix — **SpEC direct-K superposition at width ≈ d** and the **isolated-horizon excision**
— and, warm-started in separation, converges the close (d = 2.2, centres ±1.1, horizon
radii 1.0 — excisions nearly touching) at-rest binary to ‖R‖ ~ 5e-9. The convergence is on
the XCTS residual; the *physical* validity of the close endpoint is the open question (§4).

---

## 2. Comparison to the same-approach code (SpEC)

The closest published method is the **superposed-Kerr-Schild quasi-equilibrium XCTS** data
of **Lovelace, Owen, Pfeiffer & Chu (2008)** [PRD 78, 084017;
[arXiv:0805.4192](https://arxiv.org/abs/0805.4192)], in **SpEC**, building on Cook &
Pfeiffer's quasi-equilibrium excision conditions.

| Aspect | `XCTS.jl` | SpEC SKS (Lovelace+2008) |
|---|---|---|
| Formulation | XCTS for (ψ, βⁱ, αψ) | **same** |
| Free data | superposed Kerr-Schild, direct K, Gaussian attenuation (M ≲ w ≲ d) | **same** |
| Excision BCs | Cook–Pfeiffer θ=0 on ψ + no-shear shift (β⊥=α + corotation) | **same idea** (Eqs. 39–40) |
| ⚑ Discretization | CG **spectral elements**, **compactified to i⁰** (exact outer BC), non-conforming **mortar** | pseudo-spectral collocation in nested subdomains, finite outer boundary |
| ⚑ Linear solver | ILU-preconditioned GMRES (Newton-Krylov) | preconditioned Newton-Krylov (Pfeiffer 2003); SpECTRE uses DG + multigrid-Schwarz (Vu+2022) |
| ⚑ Coordinates | bare (ingoing) Kerr-Schild | current best practice: **damped-harmonic** Kerr-Schild (Varma+2018, lower junk) |

The substantive differences are the **compactification to i⁰** (exact asymptotic BC for
global quantities) and the discretization/solver; the physics model is the same SKS
quasi-equilibrium construction. Switching to **damped-harmonic** Kerr-Schild coordinates
is the established next improvement (lower junk radiation), orthogonal to the convergence
work. *Sources:* Lovelace+2008 [arXiv:0805.4192]; Varma+2018
[arXiv:1808.08228](https://arxiv.org/abs/1808.08228); Pfeiffer+2003 CPC 152, 253;
Vu+2022 (SpECTRE elliptic) [arXiv:2111.06767].

---

## 3. Independent ADM constraint evaluation

`src/constraints.jl` computes, *purely from the physical fields (γ_ij, K_ij)* and
independent of the XCTS operator, the vacuum constraints `H = ³R + K² − K_ij K^ij` and
`M^i = D_j(K^ij − γ^ij K)`. Correctness gates (in `Pkg.test()`, green on the cluster): the
hand-rolled 3-Ricci scalar matches `SpacetimeMetrics.SpatialRicciScalar` to ~1e-17 on
Kerr-Schild, the vacuum constraints of analytic Schwarzschild/Kerr are ~1e-16, and on a
single hole the solved data tracks the diagnostic's own truncation floor (the vacuum solve
adds no constraint violation). On the non-conforming mortar mesh the solved-data
Hamiltonian-constraint norm is finite and bounded (test gate `L²(H) < 0.5`), with the i⁰
layer excluded automatically. The exact (floor-free) free-data violation grows ~M²–M³ with
compactness — the quantitative reason close/heavy holes are hard, and why the seed quality
(not the mesh or solver) sets the ceiling.

---

## 4. Masses, spins, and validity — status (open items)

- **Spin: reliable.** Across the whole separation ramp the ADM angular momentum is
  **J_ADM ≈ 0** (|J| ~ 1e-8…1e-9), correctly recovering the non-spinning (a = 0) case.
  `KorzynskiSpin` itself recovers the quasi-local spin J = M a to machine precision with
  **no spin ceiling** (its own suite, 60/60, includes Kerr to a = 0.99 and boosted/tilted
  slicings); it is reused unmodified.

- **ADM mass & horizon mass for the close binary: not yet trustworthy.** The quick
  solved-data diagnostics give physically implausible numbers in the apparent-horizon-BC
  setup — e.g. at d = 2.2 the i⁰ surface integral returns M_ADM ≈ 1.6 and the solved-data
  horizon finder reports a "common horizon" with M_irr ≈ 1.7, both far above the total bare
  mass (1.0). Two causes: (i) with the AH BC the excision sits **on** each individual
  horizon, so the in-domain horizon finder (validated with the excision strictly *inside*
  the horizon) has no interior to sample; (ii) the i⁰ surface integral is taken at a fixed
  coordinate radius while `A = 2d` moves the mesh extent with d, and the width≈d attenuation
  reshapes the asymptotic mass tail. So the **Penrose validity** of the close binary
  (M_ADM ≥ √(A_outer/16π)) is **not established here**.

- **Path to close the gap (next):** measure the ADM mass at i⁰ with a d-independent,
  asymptotically-placed surface (or directly at i⁰), and add a quasi-local horizon-mass
  measurement *on* the excision sphere (rather than a volume finder) for AH-BC data. The
  validity gate itself — `adm_quantities` + `analysis/penrose_check.jl` — is correct
  (it tests areas, not masses, and is validated on analytic Kerr and solved single holes);
  it is the binary solved-data inputs that need the above adaptation.

---

## Reproduce (cleaned package)

- Unit suite — single-BH machine-precision solves, isolated-horizon BCs on conforming and
  mortar meshes, independent constraint/ADM diagnostics, and a binary setup smoke:
  `julia --project=. -e 'using Pkg; Pkg.test()'` (131 tests with `XCTS_RUN_BINARY=1`).
- Single-BH spectral convergence: `julia --project=. examples/solve_single_bh.jl`.
- One binary solve + diagnostics: `julia --project=. examples/solve_binary_bh.jl` (on Symmetry).
- ADM mass/spin at i⁰: `adm_quantities(m[, U, dof, mesh, refel]; R)` (`src/adm.jl`).
- Penrose validity gate on a checkpoint: `julia --project=. analysis/penrose_check.jl <checkpoint.jls>`
  (writing `U` checkpoints from the continuation driver is a small TODO).
- KorzynskiSpin's own suite: `julia --project=../KorzynskiSpin.jl -e 'using Pkg; Pkg.test()'` (60/60).
- Close binary on Symmetry (separation continuation): `bash copy-to-symmetry.sh`, then
  `XCTS_PART=amdq XCTS_TIME=1-00:00:00 setsid bash -lc "bash launch.sh cont 2 > cont.log 2>&1" </dev/null &`.
