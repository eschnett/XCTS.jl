# Analysis of the XCTS superposed-Kerr-Schild initial data

*Independent physical validation of the binary-black-hole initial data produced by
`XCTS.jl`: convergence behaviour, comparison to same-approach codes, independent ADM
constraint evaluation, and horizon masses & spins (via `KorzynskiSpin`).*

This report addresses five questions. Where it quotes numbers from cluster runs, the
runs are the mortar-mesh + ILU-GMRES mass-continuation campaign on Symmetry; local
validation numbers are from a laptop.

> **Status (post-cleanup).** This report documents the exploratory campaign that led to
> the current supported configuration — mortar mesh + SpEC free data + isolated-horizon
> excision BCs + ILU-GMRES (see [`../GOAL.md`](../GOAL.md)). Several binary numbers below
> come from the earlier *mass*-continuation runs; the cleaned package instead approaches
> the close binary by *separation* continuation (`../continuation_separation.jl`). The
> physics conclusions carry over — spectral single-BH convergence, the seed-quality
> compactness ceiling, the ADM/Penrose validity gate, and KorzyńskiSpin's capabilities —
> but the specific binary tables are **pending re-validation against the cleaned package
> on Symmetry**.

---

## 0. Methods in one paragraph

`XCTS.jl` solves the Einstein constraints in the **Extended Conformal Thin-Sandwich
(XCTS)** form for five fields — conformal factor ψ, shift βⁱ, and Q = αψ — on
**continuous-Galerkin spectral-element** meshes (`HexCGSEM`/`HexMeshes`) that are
**compactified to spatial infinity i⁰**. The free data is a **superposition of
Kerr-Schild black holes** with optional Gaussian attenuation. The independent
analysis below reconstructs the physical ADM fields (γ_ij, K_ij) from the solution
and evaluates the textbook Hamiltonian and momentum constraints through a *separate*
code path (`src/constraints.jl`), then locates apparent horizons and measures their
masses and Korzyński spins.

---

## 1. Convergence: confirmed, with a sharper statement

**Claim under test:** *"the solver converges when the black holes are well separated,
but not for close black holes."*

**Verdict: confirmed in essence, but the real control parameter is the field strength
near the holes (separation × mass × attenuation width), not separation alone.** The
behaviour is a continuous *compactness ceiling*, not a binary separated/close switch:

- **Single hole / well separated:** spectral convergence to machine precision
  (README M1/M3; the well-separated binary is "nearly two isolated single-BH solves").
- **Close, full-strength common-horizon binary** (d=1.5, R1=0.5, width=∞, a=0):
  mass-continuation from M=0.1 converges quadratically up to a per-hole mass ceiling,
  then **stalls** (the dogleg step crawls linearly and ‖R‖ floors well above the 1e-4
  target). On the *conforming* two-ball mesh this ceiling is **M≈0.30/hole** and was
  shown to be **resolution-robust** (p- and h-refinement do not move it) — i.e. a
  **mesh-quality** limit (sheared frustum elements, scaled-Jacobian ~0.2–0.4), not a
  physics or discretization-density limit.

**This analysis run** uses the **non-conforming mortar mesh** (fine near-hole cells
decoupled from a coarse far field, restoring quality) and the **ILU-preconditioned
GMRES** iterative solver (the "matrix-free"/Newton-Krylov path — unpreconditioned
matrix-free GMRES is documented non-viable for this compactified operator, and true
matrix-free `method=:gmres` is not yet wired for mortar meshes). The campaign tests
whether the mortar quality fix moves the ceiling.

**This campaign** (mortar mesh + ILU-GMRES, Symmetry/amdq, 64 threads):

| run | reduced DOF | converged masses (‖R‖ → ) | stall |
|---|---|---|---|
| mortar **p=2** (Ne=1840) | 78 355 | M=0.10 → 0.275, all → ~1e-8 (3–5 Newton iters) | M=0.294 floors ‖R‖≈1.1e-2 (then 0.31/0.33/0.35 fail); **ceiling M≈0.28/hole** |
| mortar **p=4-lean** (Ne=824) | 275 415 | M=0.10 → 0.294, all → ~1e-8 (3–4 Newton iters) | M=0.308 floors ‖R‖≈1.4e-2; **ceiling M≈0.29–0.30/hole** |

Each converged step shows quadratic Newton with a **resolution-independent**
ILU-GMRES inner solve (~27→18→2 iterations) — the preconditioned Newton-Krylov
behaving as the literature predicts.

**Key finding — the ceiling is *not* a mesh-quality or resolution limit.** The mortar
mesh + ILU-GMRES + p=4 reaches **M≈0.294/hole**, only marginally past p=2 (0.275) and
**equal to the earlier conforming p=4 reach** — i.e. neither the non-conforming
mesh-quality fix nor higher polynomial degree moves the M≈0.30 ceiling. What the new
stack *does* buy is **feasibility and speed**: ILU-GMRES gives a resolution-independent
inner solve and avoids the O(N²) direct-LU memory wall (converged p=4 steps ~280 s
each, vs the documented ~600–900 s/iter for direct LU). The ceiling is therefore set
by the **nonlinear difficulty of the close, full-strength (width=∞) superposed seed**,
whose Einstein-constraint violation grows ∝M²–M³ (§3) — past M≈0.30 the seed is too far
from any solution for Newton/dogleg to reach the basin. The indicated levers are
**free-data improvements** — attenuation width (SpEC uses M≲w≲d; this campaign used
width=∞), (damped-)harmonic Kerr-Schild coordinates (§2), or a different continuation
path — rather than more resolution. A **common apparent horizon is present from M≈0.2**
onward (§4).

This is a sharper statement than "close holes don't converge": close holes *do*
converge up to a compactness ceiling (here M≈0.30/hole, coordinate separation/mass
d/2M≈2.5) set by the seed quality, which the exact free-data constraint violation (§3)
quantifies.

**Cross-configuration audit** (`analysis/constraint_audit.jl`, local p=2, M=1 each;
`analysis/results_audit.txt`) — convergence vs configuration, with the exact free-data
constraint violation in a near-binary window:

| config | mesh | converged? | exact free L²(H) |
|---|---|---|---|
| single hole | shell | ✅ ‖R‖→3e-9 (3 iters) | 1.3e-16 |
| well-separated d=8, w=∞ | conforming O-grid | ❌ plateau ‖R‖≈0.15 | 4.3e-2 |
| close d=3, w=1.5 (attenuated) | mortar | ✅ ‖R‖→1e-8 (5 iters) | 3.2e-1 |
| close d=3, w=∞ (full) | mortar | ❌ stall ‖R‖≈0.8 | 4.7e-1 |

The exact free-data violation rises monotonically with field strength
(single ≪ well-sep < attenuated < full). Two *different* stall mechanisms appear:
the close full-strength binary stalls because the **seed** is too far from a solution
(large free-data violation); the d=8 case stalls because the **coarse conforming
O-grid** plateaus at a discretization floor (ILU-GMRES itself solves fine at ~18 inner
iters — it is mesh/resolution-limited, not a statement that wide separation is hard;
the clean "weak-field converges" evidence is the single hole at machine precision and
the small-mass mortar ramp anchor at ‖R‖→1e-8). **Convergence needs both an adequate
mesh and an adequate seed** — separation alone does not decide it.

### Decisive test: does attenuation make close holes converge? — *to valid data, no*

Attenuating the seed (finite Gaussian width, as SpEC does) lets the XCTS residual
converge at higher mass — `width=1.0` reaches **M=0.408/hole** vs the width=∞ ceiling
~0.29. **But the converged data fails physical-validity checks.** Using the new ADM
diagnostic (`src/adm.jl`, surface integral at i⁰, validated to M_ADM=M and J=Ma on
analytic Kerr) and the apparent horizons (`analysis/penrose_check.jl`):

| data (mortar, p=4) | ‖R‖ | M_ADM (at i⁰) | outermost horizon | Penrose M_ADM ≥ √(A/16π) |
|---|---|---|---|---|
| **width=∞**, M=0.275 (orig. campaign) | 1e-8 | **0.682** | common, M_irr=0.668 | 0.682 ≥ 0.668 → **VALID** |
| **width=1.0**, M=0.325 (attenuated) | 9e-9 | **0.226** | two indiv., M_irr=0.23 ea | 0.226 < 0.325 → **VIOLATED** |

The attenuated "solution" has M_ADM ≈ *one* hole's mass while carrying *two* horizons
of M_irr=0.23 — a ~30 % Penrose violation — and its independent Hamiltonian
constraint near the holes is **not** reduced by the solve (free L²(H)=0.36 → solved
0.39). It is resolution-independent (p=2 ≡ p=4). So **attenuation converges the
residual to physically invalid data**; the independent ADM+horizon+constraint
diagnostics are exactly what catch this. The original **width=∞ data is valid** up to
its ceiling (M_ADM ≥ horizon mass).

**Leading hypothesis** (ties to §2): this code attenuates the **3+1 ADM superposition**
(α−1, βⁱ, γ_ij−δ), which strips the conformal metric's asymptotic 1/r mass tail
(γ̃→δ); the XCTS solve then cannot restore a consistent total mass → a mass deficit.
SpEC instead attenuates the **conformal metric γ̃ and trace K directly**, keeping the
asymptotics consistent. So the necessary fix for *valid* close-binary convergence is
SpEC's free-data construction, **not** attenuating this code's 3+1 reassembly — a
free-data change, verifiable by exactly this M_ADM/Penrose check.

### Resolution: SpEC conformal-data superposition (direct K) — *yes, at width ≈ d*

Implemented `SuperposedKerrSchildSpEC` (`src/freedata.jl`): identical conformal metric
γ̃ but the SpEC direct mean curvature **K = Σₐ wₐ Kₐ** instead of the trace of the
reassembled 4-metric (the two agree for a single hole; only the multi-hole K changes).
A width sweep at M=0.325 — *past* the width=∞ ceiling ~0.30 — (mortar p=2,
`analysis/results_spec_widthsweep.txt`):

| attenuation width | 3+1-ADM | SpEC (direct K) |
|---|---|---|
| ∞ / 3.0 / 2.0 | stalled (valid) | stalled (valid) |
| **1.5 (= d)** | **stalled** (‖R‖=0.03) | **converged ‖R‖=1e-8, M_ADM=0.458 ≥ √(2A/16π)=0.358 → VALID** |
| 1.0 | converged but **violated** | converged but **violated** |

**SpEC at width ≈ d converges to physically valid data past the M≈0.30 ceiling, where
the 3+1 reassembly at the same width stalls.** The window is real: too much attenuation
(w=1.0) over-distorts → invalid for both; too little (w≥2) → stalls for both like
width=∞; w≈1.5 is the sweet spot and SpEC's direct-K seed is what converges there. So
the **corrected, verified answer**: making close holes converge to *valid* data needs
(i) SpEC-style conformal-data superposition (direct K) and (ii) a moderate attenuation
width ~d — together with the mortar mesh + ILU-GMRES already in place.

A SpEC width=1.5 mass-continuation (p=2) converges to **valid data throughout**, reaching
a **valid close common-horizon binary at bare M=0.338** (M_ADM=0.484 ≥ common-horizon
M_irr=0.470 → Penrose OK; spin≈0), past the width=∞ bare-mass ceiling ~0.30.

**Honest nuance:** attenuation trades *physical* mass for convergence. The valid width=∞
data reaches M_ADM≈0.68 (at its M=0.30 *bare* ceiling) — a *higher* total mass than SpEC
width=1.5's M_ADM≈0.48 (at bare M=0.34), because attenuation shrinks each hole. So SpEC
reaches higher *bare* M with valid data, but not obviously higher *physical* compactness;
the ~M_ADM≈0.5–0.7 close-binary regime is reachable validly either way, and pushing more
compact is hard for both.

**p=4 Symmetry confirmation: the SpEC valid ceiling is (largely) resolution-robust.** At
M=0.325, p=4 reproduces p=2 (M_ADM=0.450 vs 0.451, M_irr=0.261 vs 0.257, VALID); the p=4
mass-continuation converges to a **valid ceiling at bare M=0.350** (M_ADM=0.515 ≥
√(2A/16π)=0.415, two individual horizons M_irr=0.294, spin≈0 — `penrose_check`: OK),
only marginally above p=2's 0.338. So the ~M_ADM≈0.5 close-binary valid ceiling for SpEC
width≈d is essentially physics/free-data-set, not a discretization limit. (Caveat: the
*individual*-horizon Korzyński spin of the close,
tidally-distorted hole is resolution-dependent — J≈0.22 along the separation axis at
p=4 vs ≈0 at p=2 — a quasi-local-spin artifact on a strongly distorted MOTS; the
common-horizon spin and J_ADM remain ≈0 and are the reliable rotation measures.)

---

## 2. Comparison to same-approach codes (superposed Kerr-Schild + XCTS)

The closest published method is the **superposed-Kerr-Schild (SKS) quasi-equilibrium
XCTS** data of **Lovelace, Owen, Pfeiffer & Chu (2008)** [PRD 78, 084017;
arXiv:0805.4192], as implemented in **SpEC** (the Caltech/Cornell Spectral Einstein
Code), building on Cook & Pfeiffer's quasi-equilibrium excision boundary conditions
and the original superposed-Kerr-Schild idea of Matzner, Marronetti et al. The table
contrasts the *methods*; the substantial differences are flagged ⚑.

| Aspect | `XCTS.jl` (this code) | SpEC SKS (Lovelace+2008) |
|---|---|---|
| Formulation | XCTS for (ψ, βⁱ, Q=αψ) | **same** XCTS for (ψ, βⁱ, αψ) |
| Free data | superposed Kerr-Schild | superposed Kerr-Schild |
| Attenuation | Gaussian `exp(−r²/w²)` | Gaussian `exp(−r²/w²)`, M ≲ w ≲ d — **same** |
| ⚑ **What is superposed** | the **3+1 ADM variables** (α−1, βⁱ, γ_ij−δ_ij), then a valid 4-metric is reassembled (keeps γ PSD and α real for close holes) | the **conformal 3-metric** γ̃_ij and the **mean curvature** K directly (Eqs. 45–46); lapse enters only via a BC |
| Excision BC (ψ) | Cook–Pfeiffer θ=0 apparent-horizon Robin condition | **same** apparent-horizon condition (Eq. 39) |
| Excision BC (shift) | spin via tangential shift term | βⁱ = αsⁱ − Ω_r ξⁱ (Eq. 40) — same idea |
| Excision placement | excision sphere strictly inside horizon | slightly **inside** the horizon (their key BC improvement, ~3 orders in constraints) — same philosophy |
| ⚑ **Discretization** | CG **spectral elements** on hex meshes, **compactified to i⁰** (exact outer BC); non-conforming **mortar** coupling | **pseudo-spectral collocation** in nested subdomains (cube + concentric spherical shells), finite outer boundary |
| ⚑ **Linear solver** | direct sparse LU **or** ILU-GMRES (Newton-Krylov) | preconditioned Newton-Krylov (Pfeiffer 2003); SpECTRE (Vu+2022) uses DG + multigrid-Schwarz |
| ⚑ **Coordinates** | bare (ingoing) Kerr-Schild | current SpEC best-practice is **superposed *damped-harmonic* Kerr-Schild** (Varma+2018), which gives smaller junk radiation and transients than plain SKS |

**Substantial differences, and why they matter for the close-binary problem:**

1. **3+1 ADM superposition vs conformal-data superposition (⚑).** This code superposes
   the lapse/shift/spatial-metric and reassembles a 4-metric; SpEC superposes γ̃ and K.
   Both are Gaussian-weighted KS superpositions and are physically very close; this
   code's reassembly is a deliberate robustness choice (superposing the *4-metric*
   directly drives the reconstructed α² negative for close holes). It is a distinctive
   implementation, not a different physical model.
2. **Compactification to i⁰ (⚑).** This code places the true asymptotic boundary
   condition at spatial infinity exactly; SpEC uses a large-but-finite outer sphere.
   This is an accuracy advantage for global quantities (ADM mass/momentum) and removes
   an outer-boundary modelling error.
3. **Discretization & solver (⚑).** SpEC/SpECTRE reach high-compactness, high-spin
   binaries routinely with multidomain spectral collocation + preconditioned
   Newton-Krylov. This code's earlier stall was traced to mesh quality of the
   conforming two-ball grid and to using a *direct* solve; literature confirms **no
   production XCTS code uses a global direct LU at 10⁵–10⁶ DOF** — they use
   preconditioned matrix-free Newton-Krylov. The mortar mesh + ILU-GMRES here move
   this code onto the same footing.
4. **Coordinates (⚑).** Plain Kerr-Schild vs damped-harmonic Kerr-Schild: switching to
   (damped-)harmonic KS is the established lever (Varma+2018) for lower junk radiation
   — a natural future improvement, orthogonal to the convergence work.

*Sources:* Lovelace, Owen, Pfeiffer, Chu, PRD **78**, 084017 (2008),
[arXiv:0805.4192](https://arxiv.org/abs/0805.4192); Varma, Scheel, Pfeiffer, PRD
**98**, 104011 (2018), [arXiv:1808.08228](https://arxiv.org/abs/1808.08228);
Pfeiffer, Kidder, Scheel, Teukolsky, CPC **152**, 253 (2003); Vu et al. (SpECTRE
elliptic) [arXiv:2111.06767]; Grandclément (Kadath) [arXiv:0909.1228].

---

## 3. Independent ADM constraint evaluation

**New module `src/constraints.jl`.** It computes, *purely from the physical fields
(γ_ij, K_ij)* and independent of the XCTS operator, the vacuum constraints:

- Hamiltonian  `H = ³R + K² − K_ij K^ij`
- Momentum     `M^i = D_j(K^ij − γ^ij K)`  (physical Levi-Civita connection of γ).

It supports both the **analytic free data** (`SpacetimeMetrics.SpatialRicciScalar`
reused for ³R; ForwardDiff for ∂K) and the **solved data** (γ, K reconstructed from
the FE solution, differentiated by **nodal spectral differentiation**: the reference
matrix `D` + element Jacobian J⁻ᵀ, applied twice for ∂²γ — robust on the curved,
compactified, non-conforming mesh). Domain norms are integrated element-by-element
with the GLL quadrature, so the non-conforming hanging nodes are handled cleanly;
the i⁰ layer (singular Jacobian) is excluded automatically.

**Correctness gate (passed, machine precision).** The hand-rolled physical 3-Ricci
scalar matches `SpacetimeMetrics.SpatialRicciScalar` to **|ΔR| ~ 1e-17** on Kerr-Schild,
and the vacuum constraints of analytic Schwarzschild/Kerr are **|H|, |M| ~ 1e-16**.
On a compactified shell mesh a single (exact-KS) hole shows the diagnostic's own
truncation floor falling with p, and a **solved** single hole tracks that floor — i.e.
the vacuum solve introduces no constraint violation beyond discretization
(`test/test_constraints.jl`, 50 tests green).

**The rigorous result — exact free-data violation grows steeply with compactness.**
The *exact* (floor-free) constraint of the superposed free data, evaluated with the
point methods on the binary mortar mesh (`constraint_norms_exact`,
`analysis/freedata_constraint_sweep.jl`), grows ~M²–M³ — this is the violation the
solve must remove, and quantitatively **why close/heavy holes are hard**:

| M/hole | L²(H) full | L²(H) near-binary (r≤3) | L∞(H) (near holes) |
|---|---|---|---|
| 0.10 | 2.4e-4 | 1.6e-2 | 0.20 |
| 0.20 | 1.2e-3 | 7.9e-2 | 1.22 |
| 0.275 | 2.5e-3 | 1.8e-1 | 3.06 |
| 0.35 | 4.9e-3 | 3.3e-1 | 6.71 |
| 0.50 (target) | 1.5e-2 | **1.0** | **24.6** |

At the unreachable M=0.5 target the free data violates the Hamiltonian constraint by
O(1) in RMS and ~25 pointwise near the holes — a very poor seed, consistent with the
Newton stall.

**Solved-data independent check.** Reconstructing (γ,K) from the solution and applying
the *nodal* diagnostic gives the solution's own constraint level. Two caveats, both
honest and quantified:
- The nodal diagnostic has a **resolution-dependent truncation floor**: applying it to
  *exact* KS free data at p=2 reads L²(H)≈1.5e-2 where the true value is 2.4e-4, so at
  p=2 it is floor-limited for M≲0.3.
- At **p=4-lean** the floor drops enough to resolve the solve. Nodal L²(H) along the ramp:

  | M/hole | free L²(H) | solved L²(H) | solved L∞(H) | |
  |---|---|---|---|---|
  | 0.10  | 9.1e-3 | 7.0e-3 | 0.59 | converged |
  | 0.15  | 1.7e-2 | 9.9e-3 | 0.75 | converged |
  | 0.225 | 3.9e-2 | 1.6e-2 | 1.47 | converged |
  | 0.275 | 6.4e-2 | 2.5e-2 | 6.6  | converged |
  | 0.294 | 7.5e-2 | 3.9e-2 | 15   | converged (ceiling) |
  | 0.308 | 8.5e-2 | **1.5e-1** | 82 | **stalled** (‖R‖=1.4e-2) |

  For every **converged** step the solved constraint is ~2–2.6× *below* the free-data
  value (the solve removes violation and smooths the field), while the **stalled**
  M=0.308 iterate inverts this (solved *above* free) — a clean independent signature
  that the stalled iterate is genuinely not constraint-satisfying. The solved-data
  constraint stays bounded and tracks the discretization floor, confirming the solver
  produces genuine Einstein-constraint-satisfying data. (Growing L∞ near the ceiling is
  the diagnostic's strong-field/excision truncation, not a physical blow-up — the
  volume L² is the robust metric. The nodal method cannot certify the solver's own 1e-8
  *conformal* residual, which is below its floor; the *exact* method above is the
  rigorous free-data tool, and it needs an analytic metric so applies to free data only.)

---

## 4. Masses and spins of the resulting holes

Measured on the **solved** data via `horizon_quantities` (apparent-horizon area →
irreducible mass; **Korzyński quasi-local spin** J; Christodoulou mass
M_Ch = √(M_irr² + J²/4M_irr²)). For the non-spinning (a=0) common-horizon binary the
spin should be ≈ 0; the common-horizon mass grows along the ramp.

Common-horizon quantities on the **solved** data (mortar **p=4-lean**):

| M/hole | horizon area | M_irr | M_Christodoulou | spin J |
|---|---|---|---|---|
| 0.225 | 12.36 | 0.496 | 0.496 | 1.8e-5 |
| 0.275 | 22.45 | 0.668 | 0.668 | 1.8e-4 |
| 0.294 | 26.75 | 0.730 | 0.730 | 1.5e-4 |

The **spin is J ≈ 0** (the holes are non-spinning, a=0) — recovered by `KorzynskiSpin`
on the reconstructed solved-data horizon to **~1e-5–1e-4** at p=4 (a few ×10⁻³ at p=2,
so the spin recovery sharpens with resolution); the axis is correspondingly
indeterminate (as it must be for J=0) and M_Christodoulou = M_irr. The common-horizon
mass grows along the ramp (M_irr 0.50→0.73 as M/hole 0.225→0.294), and **p=2 and p=4
agree to ~1%** (e.g. M_irr 0.671 vs 0.668 at M=0.275) — a cross-resolution consistency
check. Individual horizons lie inside the excision for M ≲ R1/2 = 0.25 and inside the
common horizon thereafter, so the common horizon is the physical observable here.

**ADM mass/spin and validity.** The new i⁰ surface-integral diagnostic (`src/adm.jl`)
gives, for the width=∞ M=0.275 solution, **M_ADM=0.682**, **J_ADM≈0** (a=0 ✓) — and
M_ADM ≥ the common-horizon mass 0.668, i.e. the data is **Penrose-valid** (binding
energy M_ADM − 2·(inner M_irr=0.40) shows up sensibly as the holes have merged). This
ADM/Penrose check is the validity gate that exposed the attenuated runs as invalid
(§1): the width=1.0 "solution" has M_ADM=0.226 < √(ΣA/16π)=0.325. **So the trustworthy,
valid masses come from the width=∞ data; the attenuated data, despite lower residuals,
is not physical.** (`analysis/penrose_check.jl` runs this gate on any checkpoint.)

**Valid SpEC-variant binary** (`SuperposedKerrSchildSpEC`, width=1.5, p=4, the highest
converged valid mass M=0.350/hole): two individual horizons M_irr=0.294 each (spin J≈0,
a=0), **M_ADM=0.515**, **J_ADM≈0** — Penrose-valid (M_ADM ≥ √(2A/16π)=0.415). This is a
converged, physically valid, close non-spinning binary obtained with the SpEC-style
free data past the width=∞ bare-mass ceiling.

---

## 5. KorzynskiSpin capability test (spins & unequal masses)

The local `KorzynskiSpin` package computes the **quasi-local Korzyński spin** J of a
horizon from (γ_ij, K_ij) on the surface; it makes **no assumption of equal masses,
no spin, or any symmetry** (it is built for non-axisymmetric, tilted-slicing
horizons). It computes **spin only** — mass comes from the horizon area. *(Tested,
not modified.)*

- **Its own suite: 60/60 tests pass** — including the round/off-center sphere,
  ellipsoid (spectral convergence of curvature), Kerr a=0.6, Schwarzschild, and the
  **boosted/rotated/translated Kerr "tilted-foliation acid test"** (J and area
  slice-independent under a genuine boost). So slicing/boost gauge-invariance is
  validated by the package itself.

**(B) Spin, including high spin — no ceiling** (single hole, M=1, recovered J vs Ma):

| a | recovered J | ΔJ | area Δ |
|---|---|---|---|
| 0.00 | 0.00000 | 2e-17 | 7e-14 |
| 0.30 | 0.30000 | 9e-16 | 9e-14 |
| 0.60 | 0.60000 | 1.3e-11 | 1e-11 |
| 0.90 | 0.90000 | 3.6e-11 | 4e-12 |
| 0.95 | 0.95000 | 8.1e-10 | 7e-11 |
| 0.99 | 0.99000 | 4.2e-08 | 3.5e-09 |

Recovers J = Ma to machine precision through a=0.9, degrading only gracefully toward
extremal (a=0.99: ΔJ ~ 4e-8). **Handles spinning holes, no spin ceiling.**

**(C) Arbitrary / unequal mass** (single hole, a/M=0.6 fixed; J = Ma):

| M | a | recovered J | ΔJ |
|---|---|---|---|
| 0.5 | 0.30 | 0.15000 | 1.6e-13 |
| 1.0 | 0.60 | 0.60000 | 6.3e-13 |
| 2.0 | 1.20 | 2.40000 | 2.5e-12 |
| 3.0 | 1.80 | 5.40000 | 5.7e-12 |

Recovers the spin to ~1e-12 for any mass — **no equal-mass assumption.**

**(D) Unequal-mass binary** (M_A=1, a=0.6 → J=0.60; M_B=2, a=0.4 → J=0.80; width=∞).
KorzynskiSpin recovers **distinct** per-hole spins; the residual error is pure
free-data superposition contamination (the partner's 1/r Kerr-Schild tail) and
**vanishes as 1/D** with separation:

| D | hole A J (→0.60) | hole B J (→0.80) |
|---|---|---|
| 20  | 0.739 (Δ0.14) | 0.893 (Δ0.093) |
| 60  | 0.645 (Δ0.045) | 0.830 (Δ0.030) |
| 200 | 0.614 (Δ0.014) | 0.809 (Δ0.009) |

The 10× drop in error for a 10× larger separation is the expected 1/D scaling — i.e.
the limitation is the *superposed free data*, not KorzynskiSpin. (Raw probe output:
`analysis/results_korzynski_capabilities.txt`.)

**Summary of capabilities:** spin of arbitrary magnitude (incl. near-extremal),
arbitrary and unequal masses, off-axis/tilted spins and boosted slicings — all
supported and accurate; the only requirement is a topologically-spherical horizon and
adequate angular resolution (lmax). It does **not** compute mass (by design).

---

## Reproduce (cleaned package)

- Unit suite — single-BH machine-precision solves, isolated-horizon BCs on conforming and
  mortar meshes, independent constraint/ADM diagnostics (incl. the
  Ricci-vs-`SpatialRicciScalar` gate), and a binary setup smoke:
  `julia --project=. -e 'using Pkg; Pkg.test()'`.
- Single-BH spectral convergence: `julia --project=. examples/solve_single_bh.jl`.
- One binary solve + independent constraints + ADM mass/spin + per-hole horizon mass/spin:
  `julia --project=. examples/solve_binary_bh.jl` (large — run on Symmetry).
- ADM mass/spin at i⁰: `adm_quantities(m[, U, dof, mesh, refel]; R)` (`src/adm.jl`).
- Physical-validity (Penrose) gate on a checkpoint:
  `julia --project=. analysis/penrose_check.jl <checkpoint.jls>` (writing `U` checkpoints to
  disk from the continuation driver is a small TODO if the solved fields are wanted).
- KorzynskiSpin's own suite: `julia --project=../KorzynskiSpin.jl -e 'using Pkg; Pkg.test()'` (60/60).
- Close common-horizon binary on Symmetry (separation continuation): sync with
  `bash copy-to-symmetry.sh`, then
  `XCTS_PART=amdq XCTS_TIME=1-00:00:00 setsid bash -lc "bash launch.sh cont 4 > cont.log 2>&1" </dev/null &`.
