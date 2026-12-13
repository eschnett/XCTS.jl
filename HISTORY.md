# XCTS.jl — history

How the package got where it is. The current design is in [CODE.md](CODE.md).

## Contents

- [Origin](#origin)
- [Linear solver](#linear-solver)
- [Documentation](#documentation)
- [Cluster runs](#cluster-runs)
- [Repository](#repository)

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
