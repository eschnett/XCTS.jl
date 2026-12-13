# Analysis of the XCTS superposed-Kerr-Schild initial data

*Physical validation of the binary-black-hole initial data produced by `XCTS.jl` in its
cleaned, single-supported-path form (mortar mesh + SpEC free data + isolated-horizon
excision BCs + ILU-GMRES; see [`../CODE.md`](../CODE.md#purpose-and-requirements)): convergence, comparison to the
same-approach SpEC code, independent ADM-constraint evaluation, and horizon/spin
diagnostics.*

> **Re-validated on the cleaned package (2026-06-28, Symmetry, 64-core).** This replaces
> the earlier *mass*-continuation campaign tables; the supported path now reaches the
> close binary by **separation** continuation (`../examples/continuation_separation.jl`). What is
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

## 4. Masses, spins, and validity — re-investigated (2026-06-28)

Three targeted investigations resolve the Part-G "diagnostics gap": the individual black
holes are confirmed horizons, and the off ADM mass and off "common-horizon" mass both have
definite, non-mysterious causes.

**Individual horizons — confirmed without solving, spins ≈ 0.** With the apparent-horizon
BC the excision sphere *is* the horizon by construction, so this is checked directly on the
analytic free data (defined everywhere — no excision, no solve). The fast-flow finder
locates an individual marginally-trapped surface around each hole to machine precision
(residual |H| ~ 1e-15), and the physical expansion Θ on the excision sphere crosses zero
there:

| d (width = d) | Θ̄·R1 on r = R1 | found-horizon areal r | M_irr | Korzyński spin J |
|---|---|---|---|---|
| 8.0 | −0.01 (≈ 0) | 1.012 | 0.506 | 3e-18 |
| 3.0 | +0.17 | 0.932 | 0.466 | 1e-18 |
| 2.2 | +0.35 | 0.868 | 0.434 | 0 |

Each hole is a genuine, **non-spinning** (a = 0) apparent horizon. Two notes: R1 = 2M is the
horizon only in the isolated limit — for the close, attenuated binary the true horizon sits
slightly *inside* R1 (Θ > 0 on R1) and shrinks (M_irr 0.51 → 0.43) as d decreases; and the
sensible M_irr ~ 0.43–0.51 shows the earlier "common-horizon M_irr = 1.7" was a finder
artifact, not a real surface.

**Why the ADM mass came out off — the attenuation transition, not resolution.** `R` in
`adm_quantities` is the *physical* (uncompactified) coordinate radius of the integration
sphere `x = R n̂`, evaluated at R and 2R with a Richardson estimate `2M(2R) − M(R)`; the
point is located on the compactified mesh, but R is the asymptotically-flat coordinate
radius, not a compactified coordinate. The measurement and the compactified-mesh resolution
are sound: the analytic un-attenuated binary returns M_ADM = 1.0000 at *every* R = 20…160,
and a solved single hole (width = ∞) returns M_ADM = 1.000 at R = 5…25. The difficulty is
the **width = d attenuation**: the Gaussian makes the conformal metric exactly flat in the
far field (free-data ADM mass → 0, verified at R ≥ 40 for every d), so the entire mass must
be rebuilt in the *solved* ψ tail. A single hole *with* attenuation reproduces the symptom
on the same mesh — the solve does rebuild most of the mass (M_ADM ≈ 0.8) but the value is
**reduced** below the bare M = 1 and only **drifts** toward it (0.84 → 0.78 over R = 5 → 20),
because the hole→flat transition over scale ~width contaminates the surface integral until
R ≫ width. The binary stacks two holes, a fixed R = 20 that is not uniformly ≫ width across
the d-ramp, and an inexact ILU-GMRES far field, producing the erratic 0.23…1.64 — *not* a
radial-resolution deficit. The solution is **angle-independent at i⁰** (the Dirichlet
condition forces ψ = 1 there; J_ADM ≈ 0, no spurious multipoles).

**The measurement fix is now implemented (Richardson extrapolation to the i⁰ limit).**
`adm_quantities(m, U, dof, mesh, refel)` no longer integrates at a fixed coordinate radius:
the compactified outer shell maps `[R_inner, ∞)` to a resolved element via `r = R_inner/(1−a)`
(i⁰ at `a = 1`, `1/r` linear in `a`), so it auto-scales the surface radius to `10 ×` the
largest finite DOF radius — deep in that shell and far past the attenuation transition — and
Richardson-extrapolates `2M(2R) − M(R)` to the `1/R → 0` (i⁰) limit. This extrapolates
*toward* i⁰; it is not a read-off at the i⁰ node (the surface-integral integrand is 0×∞
there). But the mesh resolves arbitrarily large `R` (verified to `R = 10⁴`), so `R` can be
pushed out until the O(1/R²) residual is negligible — the value matches the i⁰ limit to high
accuracy. Validation
(solved single hole): width = ∞ → **M_ADM = 1.0000**; width = 8 → a clean, converged
**0.7665** (per-radius 0.768, 0.768), where the old fixed `R = 20` drifted to 0.78. The
reduction below the bare mass is the genuine attenuation physics, now cleanly quantified —
not more resolution. (The complementary lever is a less-aggressive / properly-conformal
superposition with a larger far-field mass.) `adm_quantities` / `penrose_check.jl` are
themselves correct (single-BH-validated).

**Why the "common-horizon mass" came out off — there is no common horizon at d = 2.2.** On
the free data the fast flow from the centre does not converge to a marginally-trapped
surface at d = 2.2 (it stalls at |H| ~ 0.2–0.3; at d = 3 at |H| ~ 13) — a genuine MOTS
converges to |H| ~ 1e-13, as the individual horizons do. With individual horizons of areal
radius ~ 0.87 around centres ± 1.1, d = 2.2 is right at the merger threshold and a clean
common horizon has not robustly formed. The earlier M_irr = 1.70 was the finder's
stall-detection declaring `success` on a non-trapped surface — a **false positive**, not
under-resolution. `examples/continuation_separation.jl` now gates the common-horizon report on |H|.
Reaching a genuine common horizon needs a slightly smaller d (and a higher-lmax, well-seeded
finder for the peanut-shaped MOTS at onset).

**KorzynskiSpin** itself recovers J = M a to machine precision with no spin ceiling (its own
60/60 suite, incl. Kerr to a = 0.99 and boosted/tilted slicings); it is reused unmodified.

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
