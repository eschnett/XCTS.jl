# XCTS.jl — agent guide

## Contents

- [Read first](#read-first)
- [The package](#the-package)
- [Commands](#commands)
- [Conventions and sharp edges](#conventions-and-sharp-edges)
- [Repository](#repository)

## Read first

Read [CODE.md](CODE.md) before changing code; its
[Purpose and requirements](CODE.md#purpose-and-requirements) define what the package is
for. Where new content goes:

- [README.md](README.md): for users — what the package does, installation, a short
  example, the status, a pointer to `CODE.md`.
- `CLAUDE.md` (this file): commands, rules and sharp edges for agents; keep it short.
- [CODE.md](CODE.md): the current design and the reasons for it, interfaces and
  contracts, tests, current measurements, limitations, open questions. Present tense, no
  dates; mark unsettled items **(open)** or **(proposed)**.
- `PLAN.md` (absent): a concrete plan, each step with its deliverable and how one knows
  it is done.
- [HISTORY.md](HISTORY.md): decisions with dates, rejected alternatives, superseded
  measurements, fixed upstream bugs, releases.
- [analysis/REPORT.md](analysis/REPORT.md): the physics validation report.

When the design or the supported configuration changes, fix `CODE.md` to describe the
current state and record in `HISTORY.md` what changed, when and why. Keep the table of
contents of each of these files current.

## The package

XCTS constraint solver for single and binary black holes: mortar spectral-element meshes
compactified to i⁰, superposed Kerr-Schild free data, isolated-horizon excision BCs,
matrix-free Newton–Krylov, targeting ~1e-10. See [CODE.md](CODE.md#method).

## Commands

- Tests follow TreeAMR's
  [TESTING.md](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md): three tiers,
  `quick ⊆ gate ⊆ full`, chosen by `XCTS_TEST_TIER` (`quick` unless set), on a budget of
  `TREE_TEST_CORES` cores (3 unless set) under the machine-wide test lock. Which test is in
  which tier, and the measured times: [CODE.md](CODE.md#tests). The suite starts no
  subprocesses of its own.
  - local (before a pull request): `julia --project=. -e 'using Pkg; Pkg.test()'`, the
    quick tier, ~2.5 min. During development, named files only:
    `julia --project=. test/runtests.jl coupled_tests matfree_tests`.
  - quick: GitHub CI on every push (below).
  - gate (before a merge): `ci/gate.sh submit --post <sha>`, then
    `ci/gate.sh collect --post <sha>`, run in `~/src/jl/XCTS` (not a worktree); it runs
    `jobs/gate.toml` on Symmetry and posts the commit status `gate`, which `main` requires.
    A pull request that changes only Markdown needs no gate; Erik merges it past the
    requirement.
  - full: `jobs/full.toml` (the binary solve included), weekly through the scheduled task
    `tree-weekly-full-run`, and before a milestone or a breaking release.
- Examples: `julia -t 8 --project=. examples/<script>.jl [args]`; each script's header
  gives its arguments (`key=value` or `XCTS_*` env vars). Pass `-t N`: the matrix-free
  JVP/VJP and precompute are threaded.
- Format with JuliaFormatter (`.JuliaFormatter.toml`: blue style, margin 132).
- Cluster jobs are [SimLaunch](https://github.com/eschnett/SimLaunch.jl) specs in `jobs/`
  (`gate`, `full`, `single`, `binary`, `continuation`, `continuation-p4`, `adaptive`), committed; see SimLaunch's
  `CONVERTING.md` and `SPEC.md`. Each names `symmetry` (one 64-core AMD node, see the
  `symmetry-hpc` skill) and most also `local`:

  ```bash
  simlaunch snapshot ~/src/jl/XCTS --study <study> --note "<what it is for>"
  simlaunch prepare <study> --site symmetry --spec jobs/<spec>.toml
  simlaunch submit <study> jobs/<spec>.toml --site symmetry   # prints the simwatch command
  ```

  Snapshot the main checkout, never a `.claude/worktrees/*` worktree: from there the
  `[sources]` paths do not resolve in the snapshot. `--dry-run` on `submit` shows the
  batch script without a connection. A changed source or spec is a new study or spec
  `name`. Cancel with `simlaunch cancel`, never `scancel`. `prepare` and `submit` leave
  this machine: ask first. Each run has a SimWatch file; watch with
  `simwatch symmetry:/mnt/beegfs/eschnetter/claude/studies`.
- `run.sh`, `launch.sh` and `copy-to-symmetry.sh` are the old way to the cluster, kept
  until a SimLaunch job on Symmetry has matched a run of them; then delete them.

## Conventions and sharp edges

- `src/constraints.jl` must never reuse the XCTS operator, or the constraint check is
  no longer independent ([CODE.md](CODE.md#accuracy-and-diagnostics)).
- Keep `linear = :lu` and `:ilu_gmres` working; they are the small-system validation
  paths ([CODE.md](CODE.md#discretization)).
- Keep both preconditioners of the matrix-free path working, `precond = :ilu` (the default)
  and `:amg`; AMG needs one hierarchy per field, and the LOR operator is assembled in place,
  never from triplets ([CODE.md](CODE.md#the-low-order-preconditioner)).
- The matrix-free solve holds one `dG` cache, no assembled mass matrix, and no apply
  temporaries; a large intermediate gets a stage of its own (`_stage!`) and a `_reclaim!`
  after it ([CODE.md](CODE.md#the-matrix-free-solves-memory)).
- A solution file's layout is a format: a change to what `save_solution` writes, or to a
  HexMeshes patch kind or `harmonic_holes_free_data`, raises `SOLUTION_FORMAT_VERSION` or
  keeps old files reading ([CODE.md](CODE.md#solution-files)).
- The single black hole must keep recovering Kerr-Schild to machine precision; a
  regression there is a bug ([README.md](README.md#status)).
- Bare masses sum to 1 ([CODE.md](CODE.md#free-data-background-and-ansatz)).
- The outer frame is inertial; orbital motion goes into per-hole velocities, never a
  corotating shift (`orbital_omega` is ignored) ([CODE.md](CODE.md#boundary-conditions)).
- Confirm a surprising ADM or horizon mass by varying the mesh before reporting it;
  M_ADM below the horizon masses can be physical
  ([CODE.md](CODE.md#accuracy-and-diagnostics)).
- Mesh, operator and metric changes may belong in the sibling packages
  ([CODE.md](CODE.md#code-structure)).

## Repository

- Remote: `origin`, https://github.com/eschnett/XCTS.jl (public). Main branch: `main`.
  Ask before every push.
- CI (`.github/workflows/CI.yml`): the quick run (the quick tier, at the latest Julia with
  bounds checks forced, and at the floor 1.11 without, which is too slow there with them)
  on pull requests and pushes to `main`, and the scheduled run
  (the gate tier at one and four threads, and macOS) daily when `main` changed and weekly.
  The siblings are cloned from their GitHub `main`, so a sibling's unpushed commits can
  make CI fail where the laptop passes. Markdown-only changes run nothing.
- `test/shared/TreeTests.jl` is a copy of TreeAMR's; update it only by copying TreeAMR's
  file again (its header says how).
- `[sources]` dependencies are relative paths (`../HexCGSEM`, …). In a
  `.claude/worktrees/*` worktree they resolve through symlinks in `.claude/worktrees/`; a
  new dependency of this kind needs a symlink there too. Running Pkg there rewrites
  them to `../../../../…` in `Project.toml`; restore that file before committing.
- `Manifest.toml` is git-ignored.
