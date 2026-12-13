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

- Tests: `julia -t 4 --project=. -e 'using Pkg; Pkg.test()'` (~5 min on a laptop at
  4 threads). Add `XCTS_RUN_BINARY=1` for the
  full binary solve, which is too large for a laptop at realistic resolution.
- Examples: `julia -t 8 --project=. examples/<script>.jl [args]`; each script's header
  gives its arguments (`key=value` or `XCTS_*` env vars). Pass `-t N`: the matrix-free
  JVP/VJP and precompute are threaded.
- Format with JuliaFormatter (`.JuliaFormatter.toml`: blue style, margin 132).
- Symmetry (one 64-core node; see the `symmetry-hpc` skill): `copy-to-symmetry.sh`
  rsyncs `~/src/jl/XCTS` (the main checkout, not a worktree), `launch.sh` submits via
  `srun`, `run.sh <test|single|binary|cont|adaptive>` drives the compute node. Syncing
  leaves this machine: ask first.

## Conventions and sharp edges

- `src/constraints.jl` must never reuse the XCTS operator, or the constraint check is
  no longer independent ([CODE.md](CODE.md#accuracy-and-diagnostics)).
- Keep `linear = :lu` and `:ilu_gmres` working; they are the small-system validation
  paths ([CODE.md](CODE.md#discretization)).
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

- No git remote. Main branch: `main`.
- `[sources]` dependencies are relative paths (`../HexCGSEM`, …). In a
  `.claude/worktrees/*` worktree they resolve through symlinks in `.claude/worktrees/`; a
  new dependency of this kind needs a symlink there too. Running Pkg there rewrites
  them to `../../../../…` in `Project.toml`; restore that file before committing.
- `Manifest.toml` is git-ignored.
