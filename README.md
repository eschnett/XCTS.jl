# XCTS.jl

[![CI](https://github.com/eschnett/XCTS.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/eschnett/XCTS.jl/actions/workflows/CI.yml)

High-accuracy initial data for the Einstein equations: solve the constraints in the
**Extended Conformal Thin-Sandwich (XCTS)** formulation for binary (or single, for
testing) black holes, discretized with the continuous-Galerkin spectral-element
operators of [HexCGSEM](../HexCGSEM) on the non-conforming **mortar** meshes of
[HexMeshes](../HexMeshes), compactified to spatial infinity **i⁰**. Free data is
**superposed Kerr-Schild** (the SpEC direct-K variant) from
[SpacetimeMetrics](../SpacetimeMetrics). See **[`CODE.md`](CODE.md)** for the precise
supported configuration, the method and the design.

The five XCTS fields — conformal factor ψ, shift βⁱ, and Q = αψ — are solved by a
**matrix-free Newton–Krylov** iteration (`linear = :matrix_free`, the default) with a
low-order preconditioner. The excision boundary carries the **SpEC isolated-horizon**
conditions (Cook-Pfeiffer θ = 0 Robin on ψ + no-shear shift).

## Contents

- [Installation](#installation)
- [Usage](#usage)
- [Status](#status)

## Installation

Several dependencies are referenced by relative path in the `[sources]` section of
`Project.toml` (`../HexCGSEM`, `../HexMeshes`, `../SpacetimeMetrics`, …); check them out
next to this repository, then run `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.

## Usage

```julia
using XCTS, HexMeshes

# Single black hole (for testing): the full coupled solve on a one-hole mortar mesh with
# the isolated-horizon excision BCs. Recovers the analytic background to high accuracy.
m = SuperposedKerrSchild([(mass = 1.0,)])                      # bare Kerr-Schild (width = Inf)
mesh = make_one_hole_ball_mortar_mesh(Float64, 2.0, Inf, 2; M_f = 2, inner_bc = :dirichlet)
sol = solve_xcts(m, mesh, 4; mortar = true, horizon_bc = true, shift_bc = true,
                 init = :seed, linear = :lu)
@show sol.relψ sol.relβ sol.relQ                               # rel L² vs the background
```

For a binary, use `SuperposedKerrSchildSpEC` (direct-K, attenuation width ≈ separation),
`make_two_hole_ball_mortar_mesh`, and the default `linear = :matrix_free` (optionally
`globalization = :dogleg`). See
[`examples/solve_single_bh.jl`](examples/solve_single_bh.jl) and
[`examples/solve_binary_bh.jl`](examples/solve_binary_bh.jl). Binaries are large — run them
on a 64-core node (the [SimLaunch](https://github.com/eschnett/SimLaunch.jl) job specs in
[`jobs/`](jobs/)); the close
common-horizon binary is approached with the separation continuation
[`examples/continuation_separation.jl`](examples/continuation_separation.jl).

The diagnostics (independent constraints, ADM quantities, horizon masses and spins) are
listed in [CODE.md](CODE.md#accuracy-and-diagnostics).

## Status

* **Single black hole** — the full isolated-horizon BC set recovers the analytic
  Kerr-Schild background with **spectral convergence to machine precision** (`linear = :lu`).
* **Binary** — the supported SpEC + isolated-horizon + mortar + Newton–Krylov path converges
  for well- and moderately-separated holes. The **close common-horizon** binary is hard:
  there is a compactness ceiling set by the quality of the superposed seed, so very compact
  binaries may not reach 1e-10. Realistic binaries run on Symmetry.

What the test suite covers is in [CODE.md](CODE.md#tests).
