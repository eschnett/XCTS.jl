# XCTS.jl — design

The current design of the package and the reasons for it. For users, see
[README.md](README.md); for how the package got here, see [HISTORY.md](HISTORY.md).

## Contents

- [Purpose and requirements](#purpose-and-requirements)
  - [What is solved](#what-is-solved)
  - [Accuracy and diagnostics](#accuracy-and-diagnostics)
- [Method](#method)
  - [Discretization](#discretization)
  - [The low-order preconditioner](#the-low-order-preconditioner)
  - [The matrix-free solve's memory](#the-matrix-free-solves-memory)
  - [Free data ("background") and ansatz](#free-data-background-and-ansatz)
  - [Initial guess (Newton)](#initial-guess-newton)
  - [Boundary conditions](#boundary-conditions)
  - [Mesh adaptation](#mesh-adaptation)
- [Solution files](#solution-files)
- [Code structure](#code-structure)
- [Tests](#tests)
- [Measurements](#measurements)
- [Known limitations](#known-limitations)

## Purpose and requirements

Solve the constraint equations of general relativity in the XCTS (Extended
Conformal Thin-Sandwich) formulation, producing high-accuracy binary-black-hole
initial data.

### What is solved

- The five XCTS fields: conformal factor ψ, shift βⁱ, and Q = αψ.
- Support either a single black hole (for testing) or two black holes, on a
  domain compactified to spatial infinity i⁰.

**Inconsistent:** this section and [Free data](#free-data-background-and-ansatz) describe
solved lapse and superposed Kerr-Schild free data only, while `solve_xcts` also has
`lapse = :fixed` (standard XCTS: the densitized lapse αψ⁻⁶ of the free data, only the
Hamiltonian and momentum constraints solved), and `examples/harmonic_*.jl` use superposed
`SpacetimeMetrics.Harmonic` free data with a Dirichlet inner boundary
(`horizon_bc = false`).

### Accuracy and diagnostics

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

The diagnostic functions:

* `constraint_norms` / `constraint_norms_exact` — the Hamiltonian and momentum constraints
  evaluated through an **independent** code path (not the XCTS operator).
* `adm_quantities` — ADM mass and spin from a surface integral at i⁰.
* `apparent_horizon` / `horizon_quantities` — horizon area, irreducible / Christodoulou
  mass, and Korzyński spin, on the background or the solved data.

## Method

### Discretization

- **Meshes:** mortar meshes with excised sphere(s) from HexMeshes —
  `make_one_hole_ball_mortar_mesh` / `make_two_hole_ball_mortar_mesh`, with the
  outer radius `R2 = Inf` so the outer boundary is i⁰. The non-conforming mortar
  coupling lets the fine near-hole resolution decouple from a coarse far field.
- **Operators:** HexCGSEM continuous-Galerkin spectral elements.
- **Linear solver:** **matrix-free Newton–Krylov** (`linear = :matrix_free`, the default).
  Each Newton step applies the coupled Jacobian without assembling it — a forward JVP
  (ForwardDiff of the residual's pointwise tangent) and adjoint VJP (its transpose), driving
  GMRES preconditioned by a **sparse low-order-refined (LOR) operator**: a trilinear-`Q1`
  discretization of the operator's principal part on the GLL collocation nodes (O(DOFs) memory),
  inverted approximately by an incomplete LU or by algebraic multigrid
  ([below](#the-low-order-preconditioner)). This avoids the O((p+1)⁶) assembled-Jacobian memory wall — e.g. p=6 single-BH
  (~3×10⁵ coupled DOFs) runs in ≈9 GB, on a laptop, where the assembled path needs tens of GB.
  Both `globalization = :linesearch` and `:dogleg` (adjoint-based Cauchy step) work matrix-free.
  The assembled paths — `linear = :ilu_gmres` (ILU-GMRES) and `:lu` (direct UMFPACK) — are kept
  for small single-BH validation (`:lu` reaches machine precision); the full Jacobian is
  assembled only on those paths.

Why this stack: the conformal Laplacian `∇̃²` of the XCTS system is a
**variable-coefficient** elliptic operator with coefficient `γ̃⁻¹(x)` (the inverse
conformal metric). On the spectral-element stack this is a small extension of the
constant-coefficient stiffness — the element Jacobian already carries the curvilinear and
compactifying geometry, so the coefficient is just evaluated at the (strictly interior)
Gauss points. The pointwise nonlinearity (ψ⁵, ψ⁻⁷) gives an analytic, cheap
pointwise-tangent Jacobian. The **mortar** mesh decouples the fine near-hole resolution
from a coarse far field (the quality fix the conforming two-ball frustum O-grid could not
provide), and preconditioned Newton–Krylov is the resolution-scalable solver that
production XCTS codes use in place of a global direct factorization; doing it matrix-free
keeps memory O(DOFs) at high p. The structured, exact-geometry discretization replaces an
earlier unstructured one ([HISTORY.md](HISTORY.md#origin)).

### The low-order preconditioner

`build_loworder_preconditioner` (`src/loworder.jl`) assembles the LOR operator at the
iterate, adds the BC rows (`bc_modify`: the horizon Robin rows, the shift constraint, the
fixed lapse's nodal rows), reduces it to the mortar-independent space and restricts it to
the free DOFs. `precond` chooses its approximate inverse:

- **`:ilu`** (the default): `IncompleteLU.ilu` with the drop threshold `ilu_tau`, after
  scaling to unit diagonal with `ilu_scale` (the drop rule is absolute). Its fill is what
  bounds the solve's memory at high p: at `ilu_tau = 1e-3`, which the harmonic pair needs,
  the factor has `4.0` times the operator's nonzeros at `p = 4` and `4.65` times at `p = 10`
  ([Measurements](#measurements)).
- **`:amg`**: smoothed-aggregation algebraic multigrid (AlgebraicMultigrid.jl), with memory
  below the operator's own (`0.77` of its nonzeros). Each field's diagonal block (ψ, β¹, β²,
  β³, Q) gets its own hierarchy, built side by side on the threads, and an application is
  one forward block Gauss–Seidel sweep over the fields in that order, each field `amg_cycles`
  V-cycles (three) against its right-hand side minus its couplings to the fields before it. The
  sweep is exact for the block-lower-triangular part, the fixed lapse's `Q = α̃ψ⁷` rows
  among it, and drops the couplings to later fields (the horizon Robin rows' β and Q
  columns, `lor_full`'s reaction terms). Rows with no off-diagonal entry in their block (the
  fixed lapse's nodal Q rows, a row a BC replaced by a nodal constraint) are solved exactly and
  eliminated before the hierarchy is built. Smoothing is symmetric Gauss–Seidel; the coarsest
  level is a sparse LU of the coarsest operator shifted by `10⁻⁶` of its mean diagonal (below).
  `ilu_tau` and `ilu_scale` do not apply: aggregation and Gauss–Seidel are invariant under a
  symmetric diagonal scaling.

Why per field: the LOR operator's diagonal field blocks are symmetric to roundoff (the
principal part's γ̃-Laplacians and the conformal vector Laplacian's components), which is
what smoothed aggregation and the library's Gauss–Seidel assume (it sweeps a CSC matrix's
columns, i.e. smooths with `Aᵀ`); the couplings between fields are not symmetric, and the
system's near-null space is one constant per field. One hierarchy on the whole system did
not precondition at all on the fixed-lapse hole, and Ruge–Stüben took 40 % more iterations
than smoothed aggregation ([HISTORY.md](HISTORY.md#amg-preconditioner)). A second V-cycle
cuts the GMRES count by 4 % at `p = 2` and by a quarter at `p = 4`, at about the same time per
solve, and three match ILU's count in the pair's hard Newton steps at `p = 6`, where one
cycle's GMRES reaches its 400 twice and Newton needs two more steps; three
(`amg_cycles = 3`) are the default, since the count is what grows with p.

**The shifted coarse solve.** The LOR operator skips the sub-cells at i⁰, so nothing ties a
field to the i⁰ Dirichlet values there. With a Dirichlet excision (the harmonic pair) every
block is anchored there; with the horizon BCs the excision is not Dirichlet either, and a
field block is a pure Neumann problem whose constants are its null space (condition number
`4·10¹⁶` on the shell of the gate tier's test). ILU factors it regardless. An exact coarse
solve does not: the unshifted LU returns garbage, and a rank-revealing QR's least-squares
solution has no constant part, so GMRES cannot build the solution's (Newton stalled at
`‖R‖ = 0.58` with either). Shifted by `10⁻⁶`, the constants are amplified by `10⁶`, an outlier
GMRES removes in a step, and the shell solve takes ILU's 6 Newton steps. Anchoring the LOR
operator at i⁰ (an infinite-element term on the skipped sub-cells' finite faces) would remove
the singularity itself **(open)**.

**The LOR operator is assembled in place**, never from triplets: its pattern first
(`_lor_pattern`, the sub-cells' node adjacency once per field pair the operator couples),
then the values, element batch by element batch, the sub-cells' matrices computed side by
side on the threads and added into the columns each thread owns. Each entry takes its
contributions in the sub-cells' order whatever the thread count, so the operator is the one
the triplets gave, bit for bit. The triplets of the whole mesh (about 2.4 per nonzero, 24
bytes each) and `sparse`'s copy of them were several times the operator; the in-place
assembly holds the operator and a batch buffer of 420 MB.

**The build holds at most two copies of the operator.** The BC rows replace the operator's
rows in place (`_zero_rows!`, then one sum with the small matrix of the replacement rows:
`M − D·M + S` bit for bit, without the copies `D·M` and `M − D·M`), and the mortar reduction
is restricted to the free DOFs before its second product (`Cfᵀ M Cf` with `Cf = Ccpl[:, free]`,
which is `(Ccplᵀ M Ccpl)[free, free]` bit for bit). Each stage runs in a function of its own
(`_stage!`) with a collection after it ([below](#the-matrix-free-solves-memory)).

**(open)** The GMRES count grows with p with either preconditioner (the pair's largest: 109,
189, 347 with ILU and 212, 324, 400 with one-cycle AMG at `p = 2, 4, 6`). Lowering it for good
needs a better low-order operator or a p-multigrid with Chebyshev–Jacobi smoothing on the
spectral operator itself, which would also remove the LOR operator's memory. The V-cycles are
serial, as the ILU's triangular solves are: an iteration at `p = 6` takes 2.5 s with one cycle,
3.7 s with three.

### The matrix-free solve's memory

What a matrix-free solve holds, with its size for the `p = 10` pair (18.9 M DOFs, 8.3 M Gauss
points; [Measurements](#measurements)):

- the free data, Jacobians and weights at the Gauss points (`precompute_gauss`), about 5 GB;
- **one** cache of the pointwise tangent `dG` (a 20×20 matrix a Gauss point, 26 GB), refilled
  in place at every iterate (`precompute_dg!`). An operator of an earlier iterate refuses to
  apply once a later one has refilled the cache;
- the preconditioner: AMG about 0.8 of the LOR operator's nonzeros (13 GB); while it is built,
  the LOR operator and one copy of it (16 GB each), never more;
- during a solve, GMRES's basis, up to 200 vectors (30 GB).

What it does not hold:

- **the consistent mass matrix.** The final relative norms (`relψ`, `relβ`, `relQ`) are
  `∫ e²` by the solve's quadrature (`_mnorm2`), which is `eᵀ M e` to roundoff. The assembled
  `M` had `(p + 1)⁶` triplets an element: 23 GB of the `p = 6` pair's set-up, about 340 GB
  at `p = 10` while `sparse` built it and 90 GB through the solve;
- an apply's temporaries: GMRES's applies (`_Jf!`, `_Jfw!`) and the operator's BC products
  work in buffers of the solve, where each apply left about seven vectors of garbage before
  (1 GB a GMRES iteration at `p = 10`);
- garbage of the last phase: `_reclaim!` (a full collection, and `malloc_trim` on glibc)
  runs before each preconditioner build, after it, before each GMRES solve, and between the
  build's stages. Left to itself, the GC found a phase's garbage (the old preconditioner, the
  build's copies, the last basis) only after the next phase had allocated as much again. A
  collection costs about 0.9 s on a 64-core Symmetry node, five a Newton step: 40 s of the
  pair's `p = 2` stage, nothing measurable from `p = 4` on.

Each stage of the LOR build replaces the content of a box inside a function of its own
(`_stage!`): in one function body every intermediate stayed alive to its end, whatever was
assigned over it, since a frame's GC roots are not cleared when a value dies. That held
every copy the build made of the operator (with the old BC rows and mortar reduction, six)
until it returned.

The verbose log prints the process's peak, its resident set and the GC's live bytes
(`_memgb`) at the set-up, after each `dG` cache, at each stage of the build and after each
GMRES solve.

### Free data ("background") and ansatz

- Superpose two Kerr-Schild black holes using the SpEC "direct-K" construction
  (`SuperposedKerrSchildSpEC`): the conformal metric γ̃ from the 3+1-ADM
  reassembly of the superposed holes, and the mean curvature directly as
  K = Σₐ wₐ Kₐ, with a Gaussian attenuation wₐ = exp(−|x − cₐ|² / ℓ²),
  attenuation width ℓ ≈ the separation d.
- Arbitrary per-hole masses and spins; positions are free parameters.
- **Momenta:** each hole may move (`velocity` in `SuperposedKerrSchild`; `v=`/`vr=` in
  `examples/harmonic_holes.jl`), boosted before it is placed. A moving hole's conformal
  metric changes in time, so the free data include `ũ_ij = ∂_t γ̃_ij` at `t = 0`
  (`conformal_time_derivative`), and every use of the conformal traceless extrinsic
  curvature takes `Ã^{ij} = (ψ⁷/2Q)[(L̃β)^{ij} − ũ^{ij}]`: the solver's kernels, the
  independent constraints, `solved_spacetime` and the horizon BC. With it a single
  boosted hole is an exact solution, and the solve returns it
  ([Measurements](#measurements)); with `ũ = 0` it does not, and P_ADM is wrong. `ũ = 0`
  for holes at rest. The free data record each hole's velocity (`velocities`), which the
  excision shift condition uses ([Boundary conditions](#boundary-conditions)).
- **∂_t K.** The extended system (`lapse = :solved`) takes ∂_t K from the free data
  (`mean_curvature_time_derivative`; for `SuperposedKerrSchildSpEC`, of the direct sum
  Σₐ wₐ Kₐ). It is zero at rest and −V·∇K for a moving hole. With ∂_t K = 0, as before, a
  boosted hole's P_ADM came out 12% low at every v and resolution; with it, P_ADM/γMv =
  0.985 at p = 3 and 1.006 at p = 4 (v = 0.2), as good as the standard system.
- **(open)** `ũ` and ∂_t K move each hole's own metric but not its attenuation window
  wₐ(x − cₐ), which stays at cₐ; with finite widths the free data's time derivatives miss the
  window's motion.
- A single hole reduces to bare Kerr-Schild (width = Inf; SpEC ≡ 3+1 for one hole).
- **Mass convention:** the individual (bare) masses sum to 1 — e.g. M₁ = M₂ = ½
  for the equal-mass binary, M = 1 for the single hole.

### Initial guess (Newton)

- The superposed background itself (`init = :seed`). For a separation sweep, walk
  the initial guess from well-separated to close holes (warm-start from the
  previous separation; see `examples/continuation_separation.jl`).
- A continuation in the degree (`examples/harmonic_holes.jl pseq=2,4,…`): each degree from
  the last one's solution. With `save=<file>` each finished degree but the last is saved to
  `<file>.p<p>`, or `<stem>.p<p>.h5` for `save=<stem>.h5` (through a temporary file), and
  `u0file=` that file resumes the sequence after it, skipping the degrees up to `p`: a job
  killed inside a degree loses that degree only.

**The residual floor.** The fixed-lapse pair's Newton residual stops falling at about
`1.5·10⁻⁸`, above the default `tol = 1e-10`. Newton then takes steps of a few per cent each until `maxit`: 24 steps,
7.4 h, of the `p = 8` H5 solve, and 25 of the `p = 10` pair in
[Measurements](#measurements). `stall_steps > 0` (`solve_xcts`, `_newton_core`) stops it once
each of the last `stall_steps` steps reduced `‖R‖` by less than `stall_factor` (0.9);
`harmonic_holes.jl` passes `stall=4` by default. Off in the library, where the tests'
single holes reach `tol`; `converged` says whether `tol` was reached either way.

### Boundary conditions

- **Inner (excision) — SpEC isolated-horizon conditions (Cook–Pfeiffer 2004)** placing
  the apparent horizon on the excision sphere:
  - ψ: the θ = 0 apparent-horizon Robin condition (CP Eq. 48), evaluated with the
    **solved** extrinsic curvature (J̃ = h̃ⁱʲKᵢⱼ from Ã = (ψ⁷/2Q)L̃β), so the excision is a
    MOTS of the *solution* — nonlinear and coupled to β,ψ,Q (`horizon_bc`).
  - shift: the no-shear condition βⁱ = α sⁱ + vⁱ with v = −Vₐ − Ω⃗ₐ × (x − cₐ) for hole a
    (`shift_bc`). With v = 0 it is a Killing/isolated horizon at rest, β⊥ = α. Both parts of
    v are conformal Killing fields of the round excision sphere, so the horizon stays
    shear-free:
    - **Velocity** −Vₐ: the hole's velocity (`horizon_velocity`, by default the free data's
      `velocity`). This is SpEC's corotating-frame condition seen from the inertial frame,
      β = β_corot − Ω₀ × x with Ω₀ × cₐ = Vₐ, and every moving hole needs it, also when the
      centre of mass is at rest. On a boosted Kerr-Schild horizon β = αs − V holds exactly.
      A hole at v = 0.2 on a round excision at 2M gives P_ADM/γMv = 0.980 at p = 3 and 0.996
      at p = 4 in the standard system, 0.985 and 1.006 in the extended one; without −V,
      Newton stalls.
    - **Spin** −Ω⃗ₐ × (x − cₐ): the horizon's angular velocity (`horizon_omega`, one 3-vector
      per hole); the sign is Kerr's, and `kerr_horizon_omega(M, a⃗)` gives a Kerr hole's
      Ω⃗_H = a⃗/(r₊² + a²). A spinning hole at rest on a round excision at r₊ with Kerr's Ω⃗_H
      comes several times closer to its background than with Ω⃗ = 0 (relβ 1.8e-3 vs 1.0e-2 at
      p = 3, a = 0.3), not onto it: its Kerr-Schild horizon is a spheroid. Corotating holes add
      the orbital Ω₀ to Ω⃗ₐ (the rest of SpEC's −Ω₀ × x about cₐ). The older `spin_omega` about
      `spin_axis` sets Ω⃗ = −Ω_spin â for all holes.
    - **(open)** The Ω⃗_H of a hole that both moves and spins (Kerr's rest-frame value
      changes under the boost) is not worked out.
    - No global orbital-corotation term (see the outer/frame note below).
  - Each excision node belongs to the nearest hole centre: the free data's hole positions
    (also through the `SuperposedKerrSchildSpEC` and `ConformalSlice` wrappers), or
    `horizon_centers`.
  - lapse: **Neumann ∂_s(αψ) = 0** (CP Eq. 59; `lapse_bc = :neumann`, the default), so the
    lapse responds to the companion; `:dirichlet` (pin to background) is also available.
- **Outer (i⁰):** Dirichlet ψ = 1, βⁱ = 0, Q = 1 — the asymptotically-INERTIAL frame.
  SpEC's corotating outer shift βⁱ → (Ω₀ × r)ⁱ diverges at i⁰ and is not representable
  under compactification; orbital motion is instead carried by per-hole boost velocities.
  (`orbital_omega` is deprecated/ignored.) Asymptotic flatness is placed exactly by the
  compactified mesh.

### Mesh adaptation

`solve_xcts_adaptive` (`src/adaptive.jl`, `examples/solve_xcts_adaptive.jl`) starts from a
coarse seed mesh and refines it level by level, each solve warm-started from the last
(`transfer_solution`). After each solve it evaluates the spectral-decay indicator (a truncation
proxy and a smoothness σ per element) and the independent constraint residual (node-weighted),
and optionally a quantity of interest (the example's M_ADM). It stops when the proxy or the QoI
is within tolerance, or at a budget (`max_levels`, `max_p`, `max_ndofs`). Otherwise it takes
the region with the largest proxy and either raises the global degree (smooth, σ above
`sigma_p_threshold`) or refines that region in h (rough). Three rules keep it from refining in
h when the error is set by the degree:

- **σ is trusted only from `sigma_trust_p = 4`.** Below that degree the decay fit has too few
  modes to tell a rough field from an under-resolved smooth one, so the driver raises p while
  it can.
- **An h-move that left the QoI unchanged** (by less than `qoi_stall_factor × qoi_tol`) forces
  a p-move next; and two levels agreeing count as convergence only across a p-move, or once
  `p = max_p`.
- **An h-move over `max_ndofs`** is replaced by the p-move when p has room; the budget is
  checked before a level is built. With no move inside the budget the driver stops and keeps
  the last solved level.

Without these rules the binary of the example doubled its elements at `p = 2` until it hit the
budget and returned its `p = 2` value, M_ADM = 1.311; with them it raises p to 4 and returns
1.161 (see [HISTORY.md](HISTORY.md#adaptive-h-runaway)).

## Solution files

`save_solution` and `load_solution` (`src/io.jl`) write and read a solution as HDF5 that
neither Julia's version nor XCTS's types can make unreadable, unlike `Serialization`, whose
files only the same Julia and the same struct layouts read back. `examples/harmonic_holes.jl
save=<file>.h5` writes one; any other name keeps `Serialization`.

**What is data and what is code.** Everything that is a number of the solution is stored:
the fields, the DOF numbering, and the mesh, every array of the `HexMeshes.Mesh` with each
patch's map as its kind and parameters. The free data are an analytic metric, so they are
stored as the parameters of their recipe, `harmonic_holes_free_data` (masses, spins,
centers, velocities, attenuation widths). The maps' formulas, the interpolation and the
free data's metric stay code. So the reader rebuilds the `Mesh` from its arrays and the
numbering with `DofHandler`, refuses a numbering or GLL nodes other than the file's, and
evaluates `solved_spacetime` (α, β, γ, K) again at the file's 32 check points, which the
writer spread over the elements. It refuses a difference beyond `1e-12` relative there: a
later version that changed a formula would otherwise give other data from the same file.
The two files of a test-sized solve (`test/io_tests.jl`) and of `harmonic_holes.jl` at
`p = 3` read back to the bit, and `solved_spacetime` from them is the writer's.

**The layout** (format version 1; Julia's array shapes, so a row-major reader such as
`h5py` sees each shape reversed):

| Path | Contents |
|---|---|
| `/` attributes | `format = "XCTS solution"`, `format_version`, `xcts_version`, `julia_version`, `created` |
| `solution/U` | `ndofs × 5`, the columns ψ, β^x, β^y, β^z, Q (`solve_xcts`'s field-major vector) |
| `solution/local2global` | `Int32[(p+1)³, Ne]`: element `e`'s nodal values of a field are `U[local2global[:, e], f]`, at the GLL nodes, `ξ` fastest |
| `solution/nodes` | the GLL nodes of degree `p` on `[0, 1]`; attributes `p`, `ndofs` |
| `mesh/…` | `vertex_coords`, `vertex_idx`, `neighbour`, `neighbour_face`, `orientation`, `bdry`, `patch_id`, `patch_idx`, `patch_element_offset`, attribute `Ne`: the `Mesh`'s fields |
| `mesh/patches/…` | `kind` (HexMeshes' `PatchKind`), `dims`, `dir`, `params[24, np]` |
| `mesh/mortar/…` | `rowptr` and each `MortarSegment` field as an array |
| `free_data/…` | `masses`, `spins`, `centers[3, nh]`, `velocities[3, nh]`, `widths`; attribute `kind = "harmonic_holes"` |
| `run/…` | attributes `R1`, `d`; `option_keys`, `option_values` (the run's `key=value` arguments) |
| `checks/…` | `x[3, K]`, `alpha`, `beta[3, K]`, `gamma[3, 3, K]`, `K[3, 3, K]` |

A patch's `params` are its struct's fields in order, padded with zeros: `Cubic` `x_lo, x_hi`;
`Wedge` and `Shell` `a_lo, a_hi, b_lo, b_hi, c_lo, c_hi, R1, R2` (`R2 = Inf` is the
compactified shell, `r = R1/(1 − a)`); `Inflation` the same with `L, R1` and the center;
`WarpedCubic` `x_lo, x_hi, amplitude` and the warp (0 diagonal, 1 coupled); `TrilinearHex`
the eight corners. HexMeshes' docstrings of these structs have the maps.

**Size.** The mesh is small and the fields are the file: for the S1 pair at `p = 10`
(`d = 10`, `M_h = 20`, `M_f = 2`; 3760 elements, 50 patches, 832 mortar segments) the mesh's
arrays are about 0.7 MiB, the numbering 20 MB and the fields 151 MB (3.78 million DOFs a
field). At `p = 3` the file of the single hole is 1.1 MB.

## Code structure

- `src/XCTS.jl` — module, includes, exports; its docstring lists what each file does.
- `src/freedata.jl` — superposed Kerr-Schild free data and XCTS conformal fields.
- `src/horizon_bc.jl` — Cook–Pfeiffer θ = 0 apparent-horizon Robin condition on ψ.
- `src/newton.jl` — `_newton_core`, line-search / dogleg Newton engine.
- `src/coupled.jl` — `solve_xcts`, the 5-field coupled solve (main entry point).
- `src/matfree.jl`, `src/loworder.jl` — matrix-free JVP/VJP and the sparse low-order
  (Q1-on-GLL) preconditioner, ILU or AMG.
- `src/constraints.jl` — Hamiltonian/momentum constraints via an **independent** code
  path; never reuse the XCTS operator here, or the check is no longer independent.
- `src/adm.jl` — ADM mass, linear and angular momentum at i⁰.
- `src/diagnostics.jl` — apparent horizons, horizon masses and spins.
- `src/transfer.jl` — mesh-to-mesh warm-start transfer.
- `src/adaptive.jl` — `solve_xcts_adaptive`, automated h/p mesh adaptation.
- `src/io.jl` — `save_solution` / `load_solution`, [solution files](#solution-files).
- `examples/` — driver scripts (single BH, binary, separation continuation, adaptive,
  harmonic free data); options are passed as `key=value` arguments or `XCTS_*` env vars.
- `jobs/` — SimLaunch job specs for cluster and laptop runs of the tests and examples.
- `analysis/` — physics validation report and checks.

Several dependencies are sibling checkouts under `~/src/jl/`, wired via `[sources]` in
`Project.toml`: `HexMeshes`, `HexCGSEM`, `SpacetimeMetrics`, `ApparentHorizonFinder`,
`KorzynskiSpin.jl`, `AbstractSphericalHarmonics.jl`. Changes to meshes, operators or
metrics may belong in those packages rather than here.

## Tests

The suite covers the single-BH machine-precision solves, the isolated-horizon BCs (on
conforming and mortar meshes), the matrix-free path against the assembled one, the
independent constraint / ADM diagnostics, the adaptive driver, `ũ` for a boosted hole,
per-hole horizon spins and velocities, and the binary setup and solve. It follows TreeAMR's
[TESTING.md](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md): three nested
tiers chosen by `XCTS_TEST_TIER`, with TreeAMR's runner (`test/shared/TreeTests.jl`, a copy,
since XCTS does not depend on TreeAMR and keeps Julia 1.11). The test files and their
weights are in `test/test_groups.jl`; every file runs on its own.

- **quick** keeps every claim at its cheapest instantiation: the conforming-shell solves
  and BCs, Newton's stop at a residual floor, Kerr's horizon angular velocity, β = αs − V on a boosted horizon, ∂_t K of the
  free data and the per-hole shift-BC data (no solve), one
  mortar solve (matrix-free, fixed lapse, with ILU and with AMG), the LOR operator's in-place
  assembly against its triplets and both preconditioners on it, the h-refinement path of the
  adaptive driver and its refinement rules on the binary's meshes (no solve), the solved-data diagnostics, the constraints on the conforming single
  hole, the binary setup, and a solution file read back to the bit with its refusals
  (`io_tests`).
- **gate** adds the instantiations that cost most: the Neumann-lapse solve, the
  isolated-horizon BCs on a mortar mesh, a spinning hole with Kerr's Ω⃗_H and a boosted
  hole with its horizon velocity in both systems (`horizon_bc_tests`), the adaptive p-refinement to
  `p = 5` (`adaptive_tests`), the mortar domain norms (`constraints_tests`), and the
  matrix-free solves on a mortar mesh without BCs and with the Robin and shift BCs, the
  latter with AMG too (`matfree_tests`).
- **full** adds the binary solve (`binary_tests`), which is cluster-sized.

Measured times (2026-12-13):

| Run | Where | Time |
|---|---|---|
| quick | laptop, 3 processes of 1 thread, no bounds checks | 132 s (groups of 131, 80 and 119 s) |
| quick | GitHub, Julia 1, bounds checks forced, 3 processes | job 7m15s, setup included |
| gate | laptop, each file alone at 1 thread | 617 s in all; the heaviest files `adaptive_tests` 151 s, `horizon_bc_tests` 144 s |
| gate | Symmetry, job 638006 (32 cores a run) | bounds-checked at 1 thread 340 s, at 4 threads 170 s |

**(open)** The quick run's peak resident memory on the laptop is 4.9, 4.1 and 3.7 GB in its
three processes, about 12.7 GB, above TESTING.md's 8 GB for the local run.

## Measurements

Convergence, the comparison to SpEC, the independent constraint evaluation and the
mass/spin diagnostics are in [analysis/REPORT.md](analysis/REPORT.md).

**A boosted hole.** One harmonic hole, `M = 1/2`, moving at `v = 0.2`
(`examples/harmonic_holes.jl d=0 v=0.2 pseq=2,4 lapse=fixed`, default mesh, `R1 = 1/8`):
at `p = 4` the solve changes the free data by `3.7·10⁻⁹` in ψ, `1.3·10⁻⁴` in β and
`2.5·10⁻⁸` in Q (relative `L²`), and reads `M_ADM = 0.510292` (exact `γM = 0.510310`),
`P_ADM = 0.102043` (exact `γMv = 0.102062`), `M_irr = 0.499903`. Newton takes three steps
to the residual floor of `1.5·10⁻⁸` at each degree. Without `ũ` the same run gave
`P_ADM = 0.1095` and `M_ADM = 0.5172`, moving away from the exact values with p
([HISTORY.md](HISTORY.md#momenta)).

**The preconditioners on the pair.** Step S1's pair of TreeGeneralizedHarmonic
(`examples/harmonic_holes.jl d=10 M_h=20 M_f=2 lapse=fixed ilu_tau=1e-3 gmres_eta=0.1`, the
settings its production solve needs), one 64-core Symmetry AMD node, December 2026. `p = 4`
continues from `p = 2` (`pseq=2,4`), `p = 6` from that `p = 4` solution (`u0file`). The
preconditioner's nonzeros are given against the LOR operator's; the peak is the process's
`maxrss`, of the code before the memory reductions (the next table).

| p | DOFs | precond | nonzeros | build | Newton | GMRES iterations | solve | peak |
|---|---|---|---|---|---|---|---|---|
| 4 | 1.19 M | ILU | 4.04× | 42 s | 7 | 3, 11, 43, 189, 168, 164, 64 | 759 s | 30.4 GB |
| 4 | 1.19 M | AMG | 0.77× | 1.4 s | 5 | 8, 27, 106, 319, 324 | 523 s | 18.6 GB |
| 6 | 4.03 M | ILU | 4.30× | 150 s | 5 | 2, 17, 347, 224, 1 | 2691 s | 73.0 GB |
| 6 | 4.03 M | AMG | 0.79× | 4.8 s | 6 | 4, 66, 400, 400, 37, 2 | 2712 s | 51.1 GB |

The LOR operator itself is `2.17·10⁸` nonzeros at `p = 6` (`54` a row, as at `p = 10`), its
assembly `26–37 s` (`310 s` from triplets, serially, which also added `11 GB` to the peak). AMG
takes as many or somewhat more GMRES iterations than ILU at `ilu_tau = 1e-3`, both reaching
GMRES's 400 in the hard Newton steps at `p = 6`, at the same `2.5 s` an iteration; each solution
is the other's to the residual floor (ψ `10⁻⁹`, β and Q `10⁻⁸` relative at `p = 4`). On the
boosted hole with the example's defaults (`ilu_tau = 0.01`, whose ILU has no more fill than the
operator, and `gmres_eta = 0`), AMG took fewer iterations than ILU at every degree (`p = 4`:
217, 167, 82 against 367, 329, 146) at the same peak.

The table's AMG rows are one V-cycle. At `p = 6` two take 4, 52, 400, 271, 2 iterations in 5
Newton steps (2457 s, 52.8 GB) and three, the default, 4, 45, 345, 206 in 4 (2442 s,
51.6 GB): ILU's count, at a fifth of its preconditioner's memory. With `--heap-size-hint=24G`
the `p = 6` peaks were 48.5 GB with one-cycle AMG and 55.6 GB with ILU (3052 s): ILU's peak
held a quarter of garbage, its earlier factors, AMG's a twentieth.

**The matrix-free solve's memory** ([above](#the-matrix-free-solves-memory)), on the same pair
with AMG (three cycles), one 64-core Symmetry AMD node, December 2026: `p = 4` from `p = 2`
(`pseq=2,4`), `p = 6` from that `p = 4` solution (`u0file`). Before is the code with the
assembled mass matrix, a cache an iterate, allocating applies and the build's copies; after is
the current code. Each pair of runs takes the same Newton steps and GMRES iterations, and
saves the same solution bit for bit.

| p | DOFs | Newton | GMRES iterations | solve before | solve after | peak before | peak after |
|---|---|---|---|---|---|---|---|
| 4 | 1.19 M | 5 | 8, 16, 64, 189, 199 | 537 s | 536 s | 18.2 GB | 10.2 GB |
| 6 | 4.03 M | 4 | 4, 45, 345, 206 | 1990 s | 1849 s | 49.6 GB | 27.4 GB |

The `p = 6` run's live memory between the phases is 10.8 GB (the `dG` cache, 8.8 GB, and the
free data), and its peak is reached at the end of the 345-iteration GMRES solve: that, the
preconditioner and the full 200-vector basis. Before, its set-up alone went from 2.8 to 25.7 GB
on the mass matrix, and the build's copies of the operator stayed live to its end (34 GB live
after its BC rows against 14 GB now). The `p = 2` stage takes 135 s against 100 s, the
collections' 5 s a Newton step.

**The pair at `p = 10`** (18.9 M DOFs, 4.7 times `p = 6`'s, 3.0 times its Gauss points). Step
S1's production solve with ILU peaked at 451 GB on a Trillium node, most of it the mass
matrix's assembly (`(p + 1)⁶` triplets an element, about 340 GB at `p = 10`). Scaling the
current `p = 6` peak, the 10.8 GB held between the phases by the Gauss points and the rest by
the DOFs, gives about 110 GB with AMG. Measured on one 256 GB AMD node (from the `p = 6` solution,
`/mnt/beegfs/eschnetter/claude/xcts-mem/f10`, December 2026): **110.7 GB**, in 6.2 h. 33 GB are
held between the phases (the `dG` cache 26 GB of it); each preconditioner build peaks at
75–87 GB (the LOR operator is 18 GB); the peak is the third
Newton step's GMRES solve, 400 iterations (GMRES 172, 400, 98 in the three hard steps, about
20 s an iteration), 106 GB at its end. **(open)** That is about 25 GB above the phase's live
data and full basis: garbage of the solve's applies, presumably the AMG V-cycles' temporaries,
which a collection only finds afterwards. Newton reached `2.8·10⁻⁸` in four steps and then
spent 25 more at the residual floor (`1.5·10⁻⁸`), since the run passed the example's
`tol = 1e-10` and `maxit = 30`; `tol = 2e-8` stops it after the fourth. The ILU build, about
400 s a Newton step at `p = 10`, is about 140 s with AMG (115 s of it the LOR operator's
assembly and the collections, 23 s the hierarchies); the iterations do not fall, so the solve
time stays about ILU's.

**The separation continuation.** The equal-mass pair at rest, `M = 1/2` each, excision at
`r₊ = 1`, attenuation width `d`, walked from `d = 8` to `2.2`
(`examples/continuation_separation.jl`, `jobs/continuation.toml` and
`jobs/continuation-p4.toml`), one 64-core Symmetry AMD node, December 2026, after the
excision-centre fix (main `197609d`), matrix-free Newton–Krylov with the ILU preconditioner:

| d | p = 2: Newton | M_ADM | M_irr each | p = 4: Newton | M_ADM | M_irr each | horizons (p = 4) |
|---|---|---|---|---|---|---|---|
| 8.0 | 4 | 1.370 | 0.499 | 4 | 1.158 | 0.577 | both MOTS, \|Θ\| ≲ 1e-14 |
| 7.0 | 3 | 1.339 | 0.502 | 3 | 1.158 | 0.587 | both MOTS |
| 5.5 | 4 | 1.303 | 0.542, 0.536 | 4 | 1.164 | 0.607 | both MOTS |
| 3.5 | 5 | 1.297 | 0.714 | 5 | 1.203 | 0.666 | both MOTS |
| 2.2 | 10 | 1.318 | (artefact) | 25 | 1.210 | (artefact) | (artefact) |

- `p = 2` (job 638722, 16 271 DOFs a field) took 14 min; `p = 4` (job 638739, 124 003 a
  field) took 3 h 33 min, 2 h 21 min of it the step to `d = 2.2`.
- `p = 2` is not resolved: M_ADM is 0.15–0.21 higher than at `p = 4`, the finder calls the
  excisions "not trapped" at `d = 8` and `7`, and M_irr jumps. At `p = 4` every excision is a
  MOTS to round-off, and the binding energy M_ADM − 2 M_irr is −4% at `d = 5.5` (the
  adaptive runs found M_irr ≈ 0.585 and −4% at `d = 6`) and −10% at `d = 3.5`. The Penrose
  bound for two horizons, M_ADM ≥ √(M₁² + M₂²), holds everywhere (0.94 ≤ 1.20 at `d = 3.5`).
- The horizons grow from the bare 0.5 to 0.58–0.67, and M_ADM exceeds the bare mass sum of 1.
- **(open)** At `d = 2.2` the per-hole finder (started at `1.1 r₊`) ends inside the excision,
  where the solved-data evaluator falls back to the free data, and returns the free data's
  horizon (areal radius 0.868, M_irr 0.434, analysis/REPORT.md §4's free-data values) or a
  non-trapped surface. The excision itself is a MOTS by construction; its area could be
  measured directly instead.
- **(open)** Newton stops at ‖R‖ ≈ 1.4·10⁻⁸ at every separation at both degrees, short of
  `tol = 1e-10` (`converged=false`); GMRES's relative tolerance is 10⁻⁸. At `d = 2.2`, `p = 4`,
  GMRES hits its 400 iterations in every Newton step, and 25 steps reach only 5.3·10⁻⁷.

**Inconsistent:** `analysis/REPORT.md` describes the supported path as using ILU-GMRES,
while [Discretization](#discretization) gives `linear = :matrix_free` as the default.
Its binary results (§1, §4) also predate the excision-centre fix: those runs used the
origin as the centre of both excision spheres.

## Known limitations

The single black hole reaches machine precision; the close common-horizon binary meets a
compactness ceiling set by the superposed seed. Details are in
[README.md](README.md#status).
