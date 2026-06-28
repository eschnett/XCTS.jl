# Independent ADM constraint evaluation (src/constraints.jl).
#
#   * Correctness gate: the hand-rolled physical 3-Ricci scalar (`ricci_from_fields`,
#     fed analytic derivatives from `ddmetric`) must match `SpatialRicciScalar`.
#   * Vacuum: analytic Kerr-Schild satisfies H = 0 and M^i = 0 to machine precision.
#   * Domain norms: on a compactified shell mesh, the diagnostic's truncation floor
#     (analytic exact-KS free data) decreases with p, and a SOLVED single hole tracks
#     that floor (the vacuum solve adds no constraint violation).

using Test
using XCTS
using SpacetimeMetrics: KerrSchild, ddmetric, SpatialRicciScalar
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: ReferenceElement, DofHandler, build_constraints
using StaticArrays: SVector, SArray
using LinearAlgebra: norm

# analytic spatial derivatives of γ on the t=0 slice, from SpacetimeMetrics.ddmetric
function _analytic_metric_derivs(m, xs)
    g, dg, ddg = ddmetric(m, SVector(0.0, xs[1], xs[2], xs[3]))
    ∂γ = SArray{Tuple{3,3,3}}(dg[i + 1, j + 1, k + 1] for i in 1:3, j in 1:3, k in 1:3)
    ∂²γ = SArray{Tuple{3,3,3,3}}(ddg[i + 1, j + 1, k + 1, l + 1] for i in 1:3, j in 1:3, k in 1:3, l in 1:3)
    return ∂γ, ∂²γ
end

@testset "constraints" begin
    pts = (SVector(3.0, 0.0, 0.0), SVector(2.5, 1.2, -0.8), SVector(-2.0, 2.0, 1.5), SVector(0.4, -3.1, 1.0))

    @testset "Ricci scalar matches SpacetimeMetrics ($lbl)" for (lbl, m) in
                                                                (("Schwarzschild", KerrSchild(1.0, 0.0)),
                                                                 ("Kerr a=0.6", KerrSchild(1.0, 0.6)))
        for xs in pts
            γ = XCTS.spatial_metric(m, xs)
            ∂γ, ∂²γ = _analytic_metric_derivs(m, xs)
            _, R = ricci_from_fields(γ, ∂γ, ∂²γ)
            @test R ≈ SpatialRicciScalar(m, SVector(0.0, xs...)) atol = 1e-8
        end
    end

    @testset "vacuum constraints ≈ 0 ($lbl)" for (lbl, m) in
                                                  (("Schwarzschild", KerrSchild(1.0, 0.0)),
                                                   ("Kerr a=0.6", KerrSchild(1.0, 0.6)))
        for xs in pts
            γ = XCTS.spatial_metric(m, xs)
            K = XCTS.extrinsic_curvature(m, xs)
            ∂γ, ∂²γ = _analytic_metric_derivs(m, xs)
            # pure-field forms
            @test abs(hamiltonian_from_fields(γ, K, ∂γ, ∂²γ)) < 1e-8
            # point methods (Ricci via SpatialRicciScalar, ∂K via ForwardDiff)
            @test abs(hamiltonian_constraint(m, xs)) < 1e-8
            _, nM = momentum_constraint(m, xs)
            @test nM < 1e-8
        end
    end

    @testset "domain norms: single hole tracks the diagnostic floor" begin
        m = SuperposedKerrSchild([(mass = 1.0,)])     # exact KS free data (width=Inf)
        prev = Inf
        for p in (2, 3)
            mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet)
            refel = ReferenceElement(Float64, p)
            ca = constraint_norms(m, mesh, refel; source = :analytic)
            # exact (floor-free) free data of an exact-KS hole ≈ 0 to machine precision
            ce = constraint_norms_exact(m, mesh, refel)
            @test ce.L2_H < 1e-8
            @test ce.Linf_H < 1e-6
            @test ce.L2_M < 1e-8
            sol = solve_xcts(m, mesh, p; init = :seed, linear = :lu)
            cs = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = sol.dof)
            @test isfinite(ca.L2_H) && ca.L2_H > 0
            @test isfinite(cs.L2_H) && cs.L2_H > 0
            @test ca.n_elements_skipped ≥ 1            # i⁰ layer excluded
            # solved vacuum data introduces no violation beyond the diagnostic floor
            @test cs.L2_H < 3 * ca.L2_H
            @test cs.L2_M < 5 * ca.L2_M
            # the floor (analytic exact data) decreases with resolution
            @test ca.L2_H < prev
            prev = ca.L2_H
        end
    end

    @testset "domain norms on a NON-CONFORMING mortar mesh (single hole)" begin
        # constraint_norms / constraint_norms_exact must work on a mortar mesh and on
        # SOLVED data from the mortar (C/indep) coupled solve.
        m = SuperposedKerrSchild([(mass = 1.0,)])
        p = 2
        mesh = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                              inner_bc = :dirichlet)
        @test !is_conforming(mesh)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        C, indep = build_constraints(dof, mesh, refel)
        # exact (floor-free) free data of an exact-KS hole ≈ 0 even on the mortar mesh
        ce = constraint_norms_exact(m, mesh, refel)
        @test ce.L2_H < 1e-6
        @test ce.L2_M < 1e-6
        # solved-data constraint on the mortar solution: finite, bounded, i⁰ excluded
        sol = solve_xcts(m, mesh, p; C = C, indep = indep, init = :seed, linear = :ilu_gmres)
        cs = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof)
        @test isfinite(cs.L2_H) && cs.L2_H > 0
        @test isfinite(cs.L2_M) && cs.L2_M ≥ 0
        @test cs.n_elements_skipped ≥ 1
        @test cs.L2_H < 0.5
    end

    @testset "ADM mass & angular momentum (analytic Kerr)" begin
        for (M, a) in ((1.0, 0.0), (1.0, 0.6), (2.0, 0.5))
            q = adm_quantities(SuperposedKerrSchild([(mass = M, spin = a)]); R = 80.0)
            @test isapprox(q.M_ADM, M; atol = 1e-3)              # M_ADM = M
            @test isapprox(q.J_ADM[3], M * a; atol = 1e-3)       # J_z = M a
            @test abs(q.J_ADM[1]) < 1e-3 && abs(q.J_ADM[2]) < 1e-3
        end
    end

    @testset "SpEC conformal-data superposition variant" begin
        x = SVector(2.3, 0.4, -0.7)
        # single hole, width=Inf: SpEC K = Σ wₐ Kₐ reduces to the 3+1 K (machine precision)
        for (M, a) in ((1.0, 0.0), (1.0, 0.6))
            base = SuperposedKerrSchild([(mass = M, spin = a, width = Inf)])
            spec = SuperposedKerrSchildSpEC([(mass = M, spin = a, width = Inf)])
            @test mean_curvature(spec, x) ≈ mean_curvature(base, x) atol = 1e-12
            @test conformal_metric(spec, x) ≈ conformal_metric(base, x) atol = 1e-12   # γ̃ delegated, identical
        end
        # two close attenuated holes: the mean curvature genuinely differs (the SpEC change)
        hs = [(mass = 0.5, position = ( 0.75, 0.0, 0.0), width = 1.0),
              (mass = 0.5, position = (-0.75, 0.0, 0.0), width = 1.0)]
        xn = SVector(0.35, 0.2, 0.1)
        @test abs(mean_curvature(SuperposedKerrSchildSpEC(hs), xn) - mean_curvature(SuperposedKerrSchild(hs), xn)) > 1e-2
        # analytic ADM still sums two well-separated SpEC holes (diagnostics delegate correctly)
        msep = SuperposedKerrSchildSpEC([(mass = 0.5, position = (10.0, 0.0, 0.0)),
                                         (mass = 0.5, position = (-10.0, 0.0, 0.0))])
        @test adm_quantities(msep; R = 100.0).M_ADM ≈ 1.0 atol = 2e-3
    end
end
