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
- [AMG preconditioner](#amg-preconditioner)
- [Continuation after the centre fix](#continuation-after-the-centre-fix)
- [Memory of the matrix-free solve](#memory-of-the-matrix-free-solve)
- [Resumable degree sequences](#resumable-degree-sequences)
- [Solution files](#solution-files)
- [Adaptive h-runaway](#adaptive-h-runaway)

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

## AMG preconditioner

2026-12-14, for TreeGeneralizedHarmonic's step H5, whose eccentricity iterations need
several solves of the `d = 10` pair at `p = 10`:

- The production solve of step S1's pair (`p = 10`, 3.78 M DOFs a field,
  `make_two_hole_ball_mortar_mesh` with `M_h = 20 M_f = 2`, fixed lapse, `ilu_tau = 1e-3`)
  peaked at 451 GB in 3601 s on 192 Trillium cores, 7 Newton steps: the LOR operator had
  1.0·10⁹ nonzeros and its ILU factor 4.65·10⁹, each ILU about 400 s, built twice. That
  rules out Symmetry's 256 GB AMD nodes and its 384 GB node. Erik asked about a matrix-free
  preconditioner; the first step taken is algebraic multigrid on the existing LOR operator
  (`precond = :amg`), and the LOR operator assembled in place instead of from triplets.
  A matrix-free p-multigrid with Chebyshev–Jacobi smoothing is the longer-term option.
- Tried and rejected, on the boosted hole (`d = 0 v = 0.2 lapse = fixed`, `p = 2 → 4`):
  one smoothed-aggregation hierarchy on the whole system, with one near-null vector per
  field, did not precondition at all (GMRES at its 400 iterations in every Newton step,
  Newton stuck at `‖R‖ = 0.13`); Ruge–Stüben per field took 304, 267, 128 GMRES iterations
  at `p = 4` against smoothed aggregation's 217, 167, 82; a strength threshold of `0.08`
  instead of `0` gave the pair a larger hierarchy (1.13 against 0.77 of the operator's
  nonzeros) and more iterations.
- The LOR assembly pushed every sub-cell's 40×40 entries as triplets (`Int`, `Int`,
  `Float64`) and called `sparse`: about 2.4 triplets per nonzero, held at once with
  `sparse`'s own copy, serially. It now builds the pattern first and adds the values in
  place on the threads, bit for bit the same operator (checked against the old code on a
  shell and a mortar mesh at `p = 2, 4`, with and without `lor_full`, at 1 and 16 threads).
- `_lagged_solve` held the old preconditioner while it built the new one; it now drops it
  first.
- The first AMG did not converge with the horizon Robin and shift BCs (the gate tier's shell
  solve, 17 % off the `:lu` root): its field blocks there are singular, since the LOR operator
  has no tie to i⁰ and the excision is not Dirichlet, and the exact coarse solve (an unshifted
  sparse LU, the library's default sparse QR too) cannot serve a singular block. Suspected
  first and not the cause, but kept: rows that a BC replaced by a nodal constraint, unsymmetric
  inside their block, are now eliminated before the hierarchy is built. The fix is the
  coarse solve shifted by `10⁻⁶` of the mean diagonal.

## Continuation after the centre fix

2026-12-14:

- Reran the separation continuation (d = 8 → 2.2) on Symmetry after the excision-centre fix:
  p = 2 (job 638722, 14 min) and, for the first time, p = 4 (job 638739, 3 h 33 min, the new
  `jobs/continuation-p4.toml`). Both reach d = 2.2, as the runs with the wrong centres did
  (analysis/REPORT.md §1, June 2026). At d = 8 the starting residual fell from 20 (old, ILU-GMRES)
  to 1.75 (matrix-free), as expected when the superposed background nearly satisfies the
  horizon condition about the right centres; the solver changed too, so this is not a clean
  comparison. Results in [CODE.md](CODE.md#measurements).
- p = 2 is not resolved for the masses (M_ADM 1.30–1.37 against 1.16–1.21 at p = 4).
- Correction: a first reading of the p = 2 run called d = 3.5 Penrose-violating by comparing
  M_ADM with the sum of the irreducible masses. For two horizons the bound is
  √(M₁² + M₂²); it holds.

## Memory of the matrix-free solve

2026-12-14, so that step H5's `p = 10` solves of the `d = 10` pair fit a 256 GB Symmetry AMD
node. The AMG section's estimate of about 240 GB at `p = 10` scaled the `p = 6` peak by the
DOFs, and the brief named three candidates: the `dG` cache, GMRES's basis and the LOR
operator's copies. Probes in the verbose log (`_memgb`) showed where the peak came from:

- **The consistent mass matrix**, assembled in `solve_xcts`'s set-up for the final relative
  norms alone, `(p + 1)⁶` triplets an element: the `p = 6` pair's set-up went from 2.8 to
  25.7 GB on it, before Newton began. It scales with `(p + 1)⁶`, not with the DOFs: about
  340 GB at `p = 10` while `sparse` built it, and 90 GB held through the solve. It was most
  of step S1's 451 GB with ILU, and would have been most of AMG's `p = 10` peak too: the
  DOF scaling of `p = 6` hid it. The norms are now taken by quadrature.
- **Garbage of the phases.** Julia's GC found each phase's garbage only after the next had
  allocated as much again: the old `dG` cache when the next was allocated (the baseline's
  `p = 4` peak, 18.2 GB, was reached with two caches), the last GMRES basis during the next
  build, five to seven vectors of every GMRES apply. Now: one cache refilled in place,
  applies in buffers, and full collections at the phase boundaries.
- **The LOR build's intermediates stayed rooted.** With collections between the stages,
  the live bytes still grew by each stage's copy of the operator at `p = 4`: assigning
  `M = nothing` or a new value over a dead intermediate does not clear the frame's GC root.
  The stages now run in functions of their own (`_stage!`). Fewer copies too: the BC rows
  are zeroed in place, and the mortar reduction is restricted to the free DOFs first.

Measured on one Symmetry AMD node with AMG (CODE.md, "Measurements"): the pair's peak went
from 18.2 to 10.2 GB at `p = 4` and from 49.6 to 27.4 GB at `p = 6`, at the same Newton steps,
GMRES iterations and time; the estimate for `p = 10` was about 110 GB, and a `p = 10` run on a
256 GB AMD node peaked at 110.7 GB (S1's production solve with ILU: 451 GB).

All of it is bit for bit the old solve, the relative norms aside, which change at roundoff:
the saved solution of the `p = 4` pair equals the baseline's, and a test checks each piece
against what it replaced (`matfree_tests`, "memory-lean pieces").

Kept, not cut: GMRES's 200-vector basis (30 GB at `p = 10`; fewer vectors would change the
restarts) and a `Float32` or recomputed `dG` (26 GB; the Jacobian would no longer be exact).

## Resumable degree sequences

2026-12-15, at Erik's request. TreeGeneralizedHarmonic's step H5 ran the orbiting pair
(`d = 10`, `v = 0.1424`, fixed lapse, `pseq=2,4,6,8,10`, ILU) for 15.6 h on a Symmetry node
and lost everything: at `p = 8` Newton spent 24 steps, 7.4 h, at the residual floor under the
default `tol = 1e-10`, the job reached its limit inside `p = 10`, and `save=` was written only
at the end. `harmonic_holes.jl` now saves every finished degree (`<save>.p<p>`, through a
temporary file) and resumes after the saved degree with `u0file=`, and Newton can stop at the
floor (`stall_steps`; the example's `stall=4`). The `p = 10` pair of the memory work had
spent 25 of its 29 steps there too.

## Solution files

2026-12-15. Erik asked for robust output rather than checkpoints: `harmonic_holes.jl save=`
wrote the solution by `Serialization`, whose files only the same Julia and the same XCTS
types read back (the earlier `u0-p4.jls` of the memory runs no longer deserialized after a
struct changed). He chose HDF5 with the mesh stored explicitly over the run's parameters and
a rebuild by the HexMeshes builder, which would tie the file to the builder producing the
same mesh; the mesh costs about 0.7 MiB of the 170 MB of the `p = 10` pair's file. The free
data stay a recipe with its parameters, since they are an analytic metric, and the check
points are what make that safe. `HDF5` became a dependency. `Serialization` stays for any
other file name, so TreeGeneralizedHarmonic's loader (`bench/xcts_metric.jl`) and its scripts
read what they read before.

## Adaptive h-runaway

The fix dates from 2026-07-02 and was ported to `main` on 2026-12-15, at Erik's request,
after it turned up on a local branch that had never been merged (`claude/laughing-bouman-7020eb`).
Until then `main`'s adaptive driver, and with it the binary run of `jobs/adaptive.toml`, gave
a wrong answer. At `p = 2` the spectral-decay σ, fitted over three modes, called the smooth
region about the holes rough, so every level doubled `M` and `M_f` (14k → 74k → 421k DOFs a
field) while M_ADM, whose error came from the degree, stayed at 1.311; the 150k budget stopped
the run, and the two-level QoI test across the last h-move nearly called it converged. The
fix: σ is not trusted below `sigma_trust_p = 4`, an h-move that leaves the QoI unchanged forces
a p-move, QoI agreement counts only across a p-move, and an h-move over the budget becomes a
p-move ([CODE.md](CODE.md#mesh-adaptation)). With it the example's binary at its laptop caps
goes `p = 2 → 3 → 4` (14k, 48k, 112k DOFs) and returns M_ADM = 1.1608, in line with the fixed-mesh
`p = 4` continuation (1.16–1.21, [above](#continuation-after-the-centre-fix)). Tests that build
the binary meshes but solve nothing check the rules.
