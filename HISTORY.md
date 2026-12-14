# XCTS.jl — history

How the package got where it is. The current design is in [CODE.md](CODE.md).

## Contents

- [Origin](#origin)
- [Linear solver](#linear-solver)
- [Documentation](#documentation)
- [Cluster runs](#cluster-runs)
- [Repository](#repository)
- [Momenta](#momenta)
- [Test tiers](#test-tiers)
- [Per-hole horizon spins](#per-hole-horizon-spins)
- [Moving holes](#moving-holes)

## Origin

XCTS.jl is the structured/spectral, exact-geometry successor to a Gridap-based prototype
whose unstructured curved-tet meshes capped accuracy at ~2e-4.

## Linear solver

- 2026-06-28 (commit e85de5d): the package was cleaned up to one supported path — mortar +
  SpEC + isolated-horizon BCs + assembled ILU-GMRES (`linear = :ilu_gmres`).
  `analysis/REPORT.md` was re-validated on that path.
- 2026-07-01 (commit 82520af): matrix-free Newton–Krylov with the low-order preconditioner
  became the default (`linear = :matrix_free`).
- 2026-12-13: `README.md` and the binary examples (`examples/solve_binary_bh.jl`,
  `examples/continuation_separation.jl`) switched from `:ilu_gmres` to `:matrix_free`.

## Documentation

- 2026-12-13: the markdown was reorganized into `README.md`, `CLAUDE.md`, `CODE.md` and
  `HISTORY.md`; the former `GOAL.md` (the package's goal and supported configuration) was
  merged into [CODE.md](CODE.md#purpose-and-requirements).

## Cluster runs

- Until 2026-12-13, cluster runs went through `copy-to-symmetry.sh` (rsync of the checkout
  to a fixed tree on Symmetry), `launch.sh` (`srun` on one exclusive 64-core node,
  `amddebugq` for an hour by default) and `run.sh <task>` (precompile, then the task).
- 2026-12-13: the tasks became SimLaunch specs in `jobs/` (`test`, `single`, `binary`,
  `continuation`, `adaptive`), with the same node, threads, BLAS threads and variables.
  Snapshots must come from the main checkout: SimLaunch places a worktree's project
  apart from its `[sources]` siblings.

## Repository

- 2026-12-13: the repository was published as https://github.com/eschnett/XCTS.jl
  (public; `main` pushed), with GitHub CI for the test suite. The Julia floor was
  raised from 1.10 to 1.11, which `[sources]` and three of the siblings need.

## Momenta

- Until 2026-12-13 the solver took `ũ_ij = 0` (`Ã = (ψ⁷/2Q)L̃β`), which holds for holes at
  rest but not for holes that move in the inertial frame. Measured on one harmonic hole at
  `v = 0.2` (fixed lapse, `R1 = 1/8`): `P_ADM = 0.1077` at `p = 2` and `0.1095` at `p = 4`
  against `γMv = 0.1021`, `M_ADM = 0.5171` and `0.5172` against `γM = 0.5103`, and β
  changed by 6 % from the free data. Boosted Kerr-Schild binaries solved before then
  (`velocity` in `SuperposedKerrSchild`) carry this error; data at rest do not.
- 2026-12-13: `ũ` from the free data (`conformal_time_derivative`) entered every `Ã`, for
  TreeGeneralizedHarmonic's step H5 (the orbit, from data with momenta); `harmonic_holes.jl`
  took per-hole velocities (`v=`, `vr=`) and reports P_ADM, J_ADM and the horizons' spins.

## Test tiers

- Until 2026-12-13 the suite was one list of includes, run whole by `Pkg.test()`, with the
  binary solve behind `XCTS_RUN_BINARY`; the first GitHub CI (one job per Julia version,
  four threads, no forced bounds checks) ran over 14 minutes.
- 2026-12-13: Erik asked for TreeAMR's TESTING.md rules here too, and chose: a copy of
  TreeAMR's `TreeTests.jl` rather than a TreeAMR test dependency, since TreeAMR needs Julia
  1.13 and XCTS keeps 1.11; the cluster gate with branch protection on `main` requiring the
  `gate` status; and XCTS in the weekly full run. The test files were renamed to
  `*_tests.jl`, `XCTS_TEST_TIER` replaced `XCTS_RUN_BINARY` (the binary solve is the full
  tier), seven testsets moved to the gate tier, and `jobs/test.toml` became `jobs/gate.toml`
  and `jobs/full.toml`.

## Per-hole horizon spins

2026-12-13:

- The no-shear shift BC took one `spin_omega` about one `spin_axis` for all holes, set by
  hand, with the sign opposite to Kerr's (a Kerr-Schild hole with spin a⃗ has
  β = αs − Ω⃗_H × (x − c) on its horizon). Added `horizon_omega`, one angular velocity per
  hole in Kerr's sense, and `kerr_horizon_omega(M, a⃗)`. `spin_omega` keeps its old meaning.
  Rejected: flipping the sign of `spin_omega` silently, and reading the spins out of the free
  data (its components are composed boosted, rotated, translated metrics; the masses and
  spins are not kept).
- Fixed: the excision centres defaulted to the origin for `SuperposedKerrSchildSpEC` and
  `ConformalSlice` free data, since `_default_centers` had methods only for
  `SuperposedKerrSchild`. Every binary solve with SpEC free data and the horizon BCs that
  did not pass `horizon_centers` — `examples/solve_binary_bh.jl`,
  `examples/continuation_separation.jl`, the full-tier binary test — used the origin as the
  centre of both excision spheres: the θ = 0 condition and the no-shear shift took the
  normal radial from the origin, not from the hole. `examples/solve_xcts_adaptive.jl` passes
  `horizon_centers` and was not affected. Results of those runs before this fix are suspect.

## Moving holes

2026-12-14:

- The no-shear shift condition assumed every horizon at rest (β⊥ = α), so with boosted free
  data the excision pinned a moving hole. Added −Vₐ, the hole's velocity: β = αs − Vₐ −
  Ω⃗ₐ × (x − cₐ), SpEC's corotating-frame condition seen from the inertial frame. The free data
  now record the velocities (`SuperposedKerrSchild.velocities`), the default for the new
  `horizon_velocity`. The centre of mass being at rest does not help: each hole of a
  quasi-circular binary moves at Ω₀ × cₐ. Checked: β = αs − V holds to round-off on a boosted
  Kerr-Schild horizon; a boosted hole (v = 0.2, standard XCTS) solves to P_ADM/γMv = 0.996 at
  p = 4, and without −V Newton stalls at ‖R‖ ≈ 0.1.
- Found on the way: the extended system (`lapse = :solved`) imposed ∂_t K = 0, which is wrong at
  first order in v for moving holes. A boosted hole's P_ADM came out 12% low at v = 0.05, 0.1
  and 0.2 and at p = 3 and 4, and 2% low with `lapse = :fixed`. The lapse equation now takes
  ∂_t K from the free data (`mean_curvature_time_derivative`, −V·∇K for a moving hole), as ũ is
  taken: P_ADM/γMv = 0.985 at p = 3 and 1.006 at p = 4. Rejected: imposing helical symmetry,
  ∂_t K = −(Ω₀ × x)·∇K, which needs Ω₀; near hole a it differs from −Vₐ·∇K only by the
  rotation about cₐ.
