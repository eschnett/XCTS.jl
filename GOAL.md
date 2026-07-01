# Goal for the package XCTS

Solve the constraint equations of general relativity in the XCTS (Extended
Conformal Thin-Sandwich) formulation, producing high-accuracy binary-black-hole
initial data.

## What is solved

- The five XCTS fields: conformal factor ψ, shift βⁱ, and Q = αψ.
- Support either a single black hole (for testing) or two black holes, on a
  domain compactified to spatial infinity i⁰.

## Discretization

- **Meshes:** mortar meshes with excised sphere(s) from HexMeshes —
  `make_one_hole_ball_mortar_mesh` / `make_two_hole_ball_mortar_mesh`, with the
  outer radius `R2 = Inf` so the outer boundary is i⁰. The non-conforming mortar
  coupling lets the fine near-hole resolution decouple from a coarse far field.
- **Operators:** HexCGSEM continuous-Galerkin spectral elements.
- **Linear solver:** assemble the (pointwise-tangent) Jacobian and solve each
  Newton step with ILU-preconditioned GMRES (`linear = :ilu_gmres`) —
  resolution-independent inner iterations that avoid the O(N²) direct-LU fill-in
  memory wall. (Direct sparse LU, `linear = :lu`, is kept for small single-BH
  validation, where it reaches machine-precision residuals.)

## Free data ("background") and ansatz

- Superpose two Kerr-Schild black holes using the SpEC "direct-K" construction
  (`SuperposedKerrSchildSpEC`): the conformal metric γ̃ from the 3+1-ADM
  reassembly of the superposed holes, and the mean curvature directly as
  K = Σₐ wₐ Kₐ, with a Gaussian attenuation wₐ = exp(−|x − cₐ|² / ℓ²),
  attenuation width ℓ ≈ the separation d.
- Arbitrary per-hole masses and spins; positions are free parameters.
- A single hole reduces to bare Kerr-Schild (width = Inf; SpEC ≡ 3+1 for one hole).
- **Mass convention:** the individual (bare) masses sum to 1 — e.g. M₁ = M₂ = ½
  for the equal-mass binary, M = 1 for the single hole.

## Initial guess (Newton)

- The superposed background itself (`init = :seed`). For a separation sweep, walk
  the initial guess from well-separated to close holes (warm-start from the
  previous separation; see `examples/continuation_separation.jl`).

## Boundary conditions

- **Inner (excision) — SpEC isolated-horizon conditions (Cook–Pfeiffer 2004)** placing
  the apparent horizon on the excision sphere:
  - ψ: the θ = 0 apparent-horizon Robin condition (CP Eq. 48), evaluated with the
    **solved** extrinsic curvature (J̃ = h̃ⁱʲKᵢⱼ from Ã = (ψ⁷/2Q)L̃β), so the excision is a
    MOTS of the *solution* — nonlinear and coupled to β,ψ,Q (`horizon_bc`).
  - shift: the no-shear condition βⁱ = α s̃ⁱ + β∥ⁱ, with normal part β⊥ = α
    (Killing/isolated horizon at rest) and tangential part β∥ = Ω_spin (â × (x − c))
    [intrinsic spin] — a conformal-Killing (shear-free) rotation of the round excision
    sphere (`shift_bc`). No orbital-corotation term (see the outer/frame note below).
  - lapse: **Neumann ∂_s(αψ) = 0** (CP Eq. 59; `lapse_bc = :neumann`, the default), so the
    lapse responds to the companion; `:dirichlet` (pin to background) is also available.
- **Outer (i⁰):** Dirichlet ψ = 1, βⁱ = 0, Q = 1 — the asymptotically-INERTIAL frame.
  SpEC's corotating outer shift βⁱ → (Ω₀ × r)ⁱ diverges at i⁰ and is not representable
  under compactification; orbital motion is instead carried by per-hole boost velocities.
  (`orbital_omega` is deprecated/ignored.) Asymptotic flatness is placed exactly by the
  compactified mesh.

## Accuracy and diagnostics

- For each setup (positions, masses, spins, …), choose a reasonable mesh (vary it
  to confirm it is at least roughly optimal) and solve to an accuracy of about
  10⁻¹⁰.
- Measure the ADM constraints (independently evaluated, `constraints.jl`) to
  ensure correctness.
- Report the ADM mass, linear momentum, and angular momentum (`adm_quantities`,
  surface integral at i⁰) and the masses and spins of the individual black holes
  (`horizon_quantities`). Note that
  M_ADM < M_AH (single or common horizon) or M_ADM < M_AH1 + M_AH2 is physically
  possible because the binding energy is negative.

## Known limitations

- A single black hole reaches machine precision with the full isolated-horizon
  boundary-condition set.
- The close common-horizon binary is hard: there is a compactness ceiling set by
  the quality of the superposed seed, so very compact binaries may not reach
  10⁻¹⁰.
