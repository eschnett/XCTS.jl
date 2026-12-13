# XCTS.jl — history

How the package got where it is. The current design is in [CODE.md](CODE.md).

## Contents

- [Origin](#origin)
- [Linear solver](#linear-solver)
- [Documentation](#documentation)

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
