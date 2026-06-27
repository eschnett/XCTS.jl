# XCTS Hamiltonian-constraint solve for the conformal factor ψ on a (compactified,
# excised) HexMeshes/HexCGSEM mesh.
#
# Vacuum XCTS Hamiltonian constraint (Baumgarte–Shapiro):
#     ∇̃²ψ − ⅛ R̃ ψ − 1/12 K² ψ⁵ + ⅛ W ψ⁻⁷ = 0.
# Weak form (integrate the conformal Laplacian by parts; Dirichlet boundaries):
#     ∫ γ̃^{ij}(x) ∂_i ψ ∂_j v  +  ∫ s(x, ψ) v = 0 ,
#     s(x, ψ) = ⅛ R̃ ψ + 1/12 K² ψ⁵ − ⅛ W ψ⁻⁷ ,   ∂s/∂ψ = ⅛ R̃ + 5/12 K² ψ⁴ + 7/8 W ψ⁻⁸ .
#
# The conformal Laplacian is the variable-coefficient stiffness with coefficient
# `γ̃⁻¹(x)` (cheap; assembled once). COMPACTIFICATION is handled entirely by the
# mesh element map (the physical Gauss points run to large radius and the element
# Jacobian carries the r = R1/(1−a) → ∞ map), so no explicit pullback is needed.
#
# The free-data coefficients (⅛R̃, 1/12 K², −⅛W) are EXPENSIVE (R̃ is a nested-AD
# conformal Ricci scalar) and ψ-INDEPENDENT, so they are PRECOMPUTED once at every
# (strictly interior) Gauss point via `precompute_gauss`; each Newton step then does
# only cheap pointwise arithmetic. The i⁰ face is never sampled.
#
# Boundary conditions: inside-horizon excision faces → Dirichlet ψ = ψ_exact (from
# the analytic background); the i⁰ outer face → Dirichlet ψ = 1.

using HexMeshes: Mesh, is_conforming
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                dof_coords, boundary_dofs, assemble_mass, assemble_stiffness,
                gauss_weights, precompute_gauss, assemble_load_cached, assemble_reaction_cached,
                build_constraints, solve_dirichlet_lu
using StaticArrays: SVector
using LinearAlgebra: dot, transpose
using SparseArrays: sparse

"""
    solve_hamiltonian(m, mesh, p; q = p + 2, inner_tags = (Int8(2),),
                      outer_tags = (Int8(1),), tol = 1e-12, maxit = 50, verbose = false)
        → NamedTuple

Solve the XCTS Hamiltonian constraint for the conformal factor ψ of the background
metric `m` (a `SpacetimeMetrics.AbstractMetric`, e.g. [`SuperposedKerrSchild`]) on
`mesh` at polynomial degree `p` (over-integration degree `q`). Inside-horizon
Dirichlet `ψ = ψ_exact` on `inner_tags`; exact `ψ = 1` at i⁰ on `outer_tags`.

For `make_compactified_shell_mesh` the i⁰ face is tag `1` and the inner excision
face is tag `2` (the defaults). Returns `(; psi, exact, relL2, result, dof, tq,
refel, coords, finite)`, where `relL2` is the mass-weighted relative L² error
versus `ψ_exact` over the finite (non-i⁰) DOFs.

With `horizon_bc = true` the inner excision faces instead carry the Cook–Pfeiffer
θ = 0 apparent-horizon Robin condition on ψ (see [`horizon_bc_cache`](@ref)); the
excision sphere should be horizon-fitted for the background to be a solution.
`horizon_centers` overrides the excision-sphere centres (default: the hole centres).
"""
function solve_hamiltonian(m::SpacetimeMetrics.AbstractMetric, mesh::Mesh{3}, p::Integer;
                           q::Integer = p + 2, inner_tags = (Int8(2),), outer_tags = (Int8(1),),
                           horizon_bc::Bool = false, horizon_centers = nothing,
                           tol::Real = horizon_bc ? 1.0e-9 : 1.0e-12,
                           maxit::Integer = 50, verbose::Bool = false)
    refel = ReferenceElement(Float64, p)
    qr = QuadratureRule(refel, q)
    tq = TensorQuadrature(refel, qr, Val(3))
    dof = DofHandler(mesh, p)

    # Stiffness with the (cheap) inverse-conformal-metric coefficient — assembled once.
    K = assemble_stiffness(dof, mesh, tq; coef = x -> inverse_conformal_metric(m, x))

    # Precompute the EXPENSIVE, ψ-independent free data once at every Gauss point:
    # P[qf,e] = (⅛ R̃, 1/12 K², −⅛ W). Then s and ∂s/∂ψ are cheap pointwise polynomials.
    w = gauss_weights(mesh, tq)
    freedata(x) = SVector(conformal_ricci_scalar(m, x) / 8,
                          mean_curvature(m, x)^2 / 12,
                          -conformal_AA(m, x) / 8)
    P = precompute_gauss(mesh, tq, freedata)
    fsource(c, ψ) = c[1] * ψ + c[2] * ψ^5 + c[3] * ψ^(-7)
    fdsource(c, ψ) = c[1] + 5 * c[2] * ψ^4 - 7 * c[3] * ψ^(-8)

    # Apparent-horizon (Cook–Pfeiffer θ=0) Robin BC on ψ at the excision faces: a
    # nonlinear surface integral added to the residual/Jacobian, replacing the inner
    # Dirichlet. The (A, B) coefficients are background-geometry only and cached once.
    hcache = if horizon_bc
        horizon_centers === nothing ?
            horizon_bc_cache(m, dof, mesh, refel, qr; tags = inner_tags) :
            horizon_bc_cache(m, dof, mesh, refel, qr; centers = horizon_centers, tags = inner_tags)
    else
        nothing
    end

    function residual(u)
        r = K * u + assemble_load_cached(dof, mesh, tq, w, u, P, fsource)
        return horizon_bc ? r + horizon_bc_load(hcache, u) : r
    end
    function jacobian(u)
        j = K + assemble_reaction_cached(dof, mesh, tq, w, u, P, fdsource)
        return horizon_bc ? j + horizon_bc_reaction(hcache, u) : j
    end

    coords = dof_coords(dof, mesh, refel)
    finite = [all(isfinite, x) for x in coords]
    dir = Dict{Int, Float64}()
    if !horizon_bc
        # Dirichlet-to-background excision (default). With `horizon_bc` the inner
        # faces carry the geometric Robin condition instead, so leave them free.
        for d in boundary_dofs(dof, mesh; tags = inner_tags)
            dir[d] = conformal_factor(m, coords[d])
        end
    end
    for d in boundary_dofs(dof, mesh; tags = outer_tags)
        dir[d] = 1.0
    end

    u0 = ones(Float64, dof.ndofs)
    for (d, v) in dir
        u0[d] = v
    end

    # On a NON-CONFORMING (mortar) mesh the discrete space must be restored to the
    # conforming H¹ subspace by the constraint operator `C` (`u_full = C·u_indep`):
    # Newton runs in the independent-DOF space on the reduced residual `Cᵀ R(C·u)`
    # and reduced (SPD) Jacobian `Cᵀ J C`, then lifts back. A conforming mesh takes
    # the original full-space path unchanged (`C === nothing`).
    C, indep = is_conforming(mesh) ? (nothing, collect(1:dof.ndofs)) :
               build_constraints(dof, mesh, refel)
    # The apparent-horizon Robin reaction can make the (symmetric) Jacobian
    # indefinite, so use the LU solve instead of the SPD Cholesky default.
    if C === nothing
        lin = horizon_bc ?
              ((KJ, b) -> solve_dirichlet_lu(KJ, b, Dict{Int, Float64}(d => 0.0 for d in keys(dir)), dof.ndofs)) :
              nothing
        res = _newton_core(dof.ndofs, dir, residual, jacobian, u0;
                           tol = tol, maxit = maxit, posfloor = 0.0, αmin = 1//1024, verbose = verbose,
                           rstag = horizon_bc ? 1.0e-2 : 0.0, linsolve = lin)
    else
        Ct = transpose(C)
        nind = length(indep)
        colof = Dict(g => k for (k, g) in enumerate(indep))
        dir_ind = Dict{Int, Float64}()
        for (g, v) in dir
            haskey(colof, g) ||
                error("solve_hamiltonian: Dirichlet DOF $g is a mortar slave (eliminated); " *
                      "the excision/i⁰ boundaries must not lie on a mortar seam")
            dir_ind[colof[g]] = v
        end
        u0_ind = u0[indep]
        residual_ind(uind) = Ct * residual(C * uind)
        jacobian_ind(uind) = sparse(Ct * jacobian(C * uind) * C)
        lin_ind = horizon_bc ?
                  ((KJ, b) -> solve_dirichlet_lu(KJ, b, Dict{Int, Float64}(d => 0.0 for d in keys(dir_ind)), nind)) :
                  nothing
        res_ind = _newton_core(nind, dir_ind, residual_ind, jacobian_ind, u0_ind;
                               tol = tol, maxit = maxit, posfloor = 0.0, αmin = 1//1024, verbose = verbose,
                               rstag = horizon_bc ? 1.0e-2 : 0.0, linsolve = lin_ind)
        res = NewtonResult(C * res_ind.u, res_ind.converged, res_ind.iters, res_ind.rnorm, res_ind.history)
    end

    # Exact conformal factor at the finite DOFs; i⁰ DOFs carry their Dirichlet 1 so
    # the error there is identically zero and does not enter the norm.
    exact = ones(Float64, dof.ndofs)
    for d in 1:dof.ndofs
        finite[d] && (exact[d] = conformal_factor(m, coords[d]))
    end
    M = assemble_mass(dof, mesh, tq)
    err = res.u - exact
    relL2 = sqrt(dot(err, M * err) / dot(exact, M * exact))

    return (; psi = res.u, exact, relL2, result = res, dof, tq, refel, coords, finite)
end
