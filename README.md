# XCTS.jl

High-accuracy initial data for the Einstein equations: solve the constraints in the
**Extended Conformal Thin-Sandwich (XCTS)** formulation for binary (or single, for
testing) black holes, discretized with the continuous-Galerkin spectral-element
operators of [HexCGSEM](../HexCGSEM) on the non-conforming **mortar** meshes of
[HexMeshes](../HexMeshes), compactified to spatial infinity **i⁰**. Free data is
**superposed Kerr-Schild** (the SpEC direct-K variant) from
[SpacetimeMetrics](../SpacetimeMetrics). See **[`GOAL.md`](GOAL.md)** for the precise
supported configuration.

The five XCTS fields — conformal factor ψ, shift βⁱ, and Q = αψ — are solved by a Newton
iteration with a pointwise-tangent Jacobian and an **ILU-preconditioned GMRES**
(Newton-Krylov) linear solve that avoids the O(N²) direct-LU fill-in memory wall. The
excision boundary carries the **SpEC isolated-horizon** conditions (Cook-Pfeiffer θ = 0
Robin on ψ + no-shear shift). This is the structured/spectral, exact-geometry successor
to a Gridap-based prototype whose unstructured curved-tet meshes capped accuracy at ~2e-4.

## Why this stack

The conformal Laplacian `∇̃²` of the XCTS system is a **variable-coefficient** elliptic
operator with coefficient `γ̃⁻¹(x)` (the inverse conformal metric). On the spectral-element
stack this is a small extension of the constant-coefficient stiffness — the element
Jacobian already carries the curvilinear and compactifying geometry, so the coefficient is
just evaluated at the (strictly interior) Gauss points. The pointwise nonlinearity (ψ⁵,
ψ⁻⁷) gives an analytic, cheap pointwise-tangent Jacobian. The **mortar** mesh decouples the
fine near-hole resolution from a coarse far field (the quality fix the conforming two-ball
frustum O-grid could not provide), and ILU-GMRES is the resolution-independent solver that
production XCTS codes use in place of a global direct factorization.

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
`make_two_hole_ball_mortar_mesh`, and `linear = :ilu_gmres`. See
[`examples/solve_single_bh.jl`](examples/solve_single_bh.jl) and
[`examples/solve_binary_bh.jl`](examples/solve_binary_bh.jl). Binaries are large — run them
on a 64-core node (`bash copy-to-symmetry.sh`, then `launch.sh` / `run.sh`); the close
common-horizon binary is approached with the separation continuation
[`examples/continuation_separation.jl`](examples/continuation_separation.jl).

## Diagnostics

* `constraint_norms` / `constraint_norms_exact` — the Hamiltonian and momentum constraints
  evaluated through an **independent** code path (not the XCTS operator).
* `adm_quantities` — ADM mass and spin from a surface integral at i⁰.
* `apparent_horizon` / `horizon_quantities` — horizon area, irreducible / Christodoulou
  mass, and Korzyński spin, on the background or the solved data.

## Status & limitations

* **Single black hole** — the full isolated-horizon BC set recovers the analytic
  Kerr-Schild background with **spectral convergence to machine precision** (`linear = :lu`).
* **Binary** — the supported SpEC + isolated-horizon + mortar + ILU-GMRES path converges
  for well- and moderately-separated holes. The **close common-horizon** binary is hard:
  there is a compactness ceiling set by the quality of the superposed seed, so very compact
  binaries may not reach 1e-10. Realistic binaries run on Symmetry.

`Pkg.test()` covers the single-BH machine-precision solves, the isolated-horizon BCs (on
conforming and mortar meshes), the independent constraint / ADM diagnostics, and a binary
setup smoke test (the full binary solve is gated behind the `XCTS_RUN_BINARY` env var).
