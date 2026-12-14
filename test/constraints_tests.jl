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
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh,
                 make_asymmetric_two_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: ReferenceElement, DofHandler, build_constraints, dof_coords
using StaticArrays: SVector, SArray
using LinearAlgebra: normalize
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

    # The quick tier keeps the conforming single hole.
    @tier :gate @testset "domain norms on a NON-CONFORMING mortar mesh (single hole)" begin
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

        # per-element residual field: default return unchanged; finite entries
        # reconstruct the global norms exactly.
        pe = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof, per_element = true)
        @test pe.L2_H == cs.L2_H && pe.Linf_H == cs.Linf_H       # global path bit-identical
        @test length(pe.elem_L2_H) == mesh.Ne
        fin = .!isnan.(pe.elem_L2_H)
        @test count(fin) == mesh.Ne - cs.n_elements_skipped
        recon = sqrt(sum(pe.elem_L2_H[fin] .^ 2 .* pe.elem_volume[fin]) / sum(pe.elem_volume[fin]))
        @test isapprox(recon, cs.L2_H; rtol = 1e-12)
        @test maximum(filter(!isnan, pe.elem_Linf_H)) == cs.Linf_H

        # compactification-robust weightings: :volume is the bit-identical default;
        # :node / :element are equal-per-node / equal-per-element (finite, Linf shared).
        cv = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof, weighting = :volume)
        cn = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof, weighting = :node)
        ck = constraint_norms(m, mesh, refel; source = :solved, U = sol.U, dof = dof, weighting = :element)
        @test cv.L2_H == cs.L2_H                                  # :volume ≡ default
        @test isfinite(cn.L2_H) && cn.L2_H > 0
        @test isfinite(ck.L2_H) && ck.L2_H > 0
        @test cn.Linf_H == cs.Linf_H == ck.Linf_H                 # Linf weighting-independent
        # equal-per-node vs equal-per-element node-count reconstruction
        recon_node = sqrt(sum(pe.elem_L2_H[fin] .^ 2) / count(fin))  # ≈ :element (uniform p)
        @test isapprox(recon_node, ck.L2_H; rtol = 1e-12)
        @test_throws ArgumentError constraint_norms(m, mesh, refel; source = :solved, U = sol.U,
                                                    dof = dof, weighting = :bogus)
    end

    @testset "ADM mass & angular momentum (analytic Kerr)" begin
        for (M, a) in ((1.0, 0.0), (1.0, 0.6), (2.0, 0.5))
            q = adm_quantities(SuperposedKerrSchild([(mass = M, spin = a)]); R = 80.0)
            @test isapprox(q.M_ADM, M; atol = 1e-3)              # M_ADM = M
            @test isapprox(q.J_ADM[3], M * a; atol = 1e-3)       # J_z = M a
            @test abs(q.J_ADM[1]) < 1e-3 && abs(q.J_ADM[2]) < 1e-3
            @test all(abs.(q.P_ADM) .< 1e-3)                     # at rest ⇒ P = 0
        end
    end

    @testset "ADM linear momentum (boosted Kerr-Schild)" begin
        M = 1.0
        # physical velocity v ⇒ P_ADM ≈ M γ v and M_ADM ≈ M γ (the boosted-frame energy).
        for v in (SVector(0.2, 0.0, 0.0), SVector(0.1, -0.15, 0.05))
            γ = 1 / sqrt(1 - sum(abs2, v))
            q = adm_quantities(SuperposedKerrSchild([(mass = M, velocity = v)]); R = 80.0)
            @test isapprox(q.P_ADM, M * γ * v; atol = 2e-3)
            @test isapprox(q.M_ADM, M * γ; atol = 2e-3)
        end
    end

    @testset "ADM angular momentum with tilted spin direction" begin
        M, a = 1.0, 0.6
        # a 3-vector spin aligns J_ADM with the spin axis, |J| = M|a|, leaving P_ADM = 0.
        for ax in (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
                   SVector(0.0, 0.0, 1.0), normalize(SVector(1.0, 1.0, 1.0)))
            q = adm_quantities(SuperposedKerrSchild([(mass = M, spin = a * ax)]); R = 80.0)
            @test isapprox(q.J_ADM, M * a * ax; atol = 2e-3)
            @test all(abs.(q.P_ADM) .< 2e-3)
        end
        # scalar spin (back-compatible) is identical to the +z 3-vector spin.
        qs = adm_quantities(SuperposedKerrSchild([(mass = M, spin = a)]); R = 80.0)
        qv = adm_quantities(SuperposedKerrSchild([(mass = M, spin = SVector(0.0, 0.0, a))]); R = 80.0)
        @test isapprox(qs.J_ADM, qv.J_ADM; atol = 1e-10)
    end

    @testset "mesh-to-mesh solution transfer" begin
        p = 2
        refel = ReferenceElement(Float64, p)
        m = SuperposedKerrSchild([(mass = 0.5, position = (-2.0, 0.0, 0.0)),
                                  (mass = 0.5, position = ( 2.0, 0.0, 0.0))])
        mk(Mf) = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 1.0, 1.0, Inf, -2.0, 2.0, 2;
                     L = 2.0, A_in = 8.0, M_f = Mf, M_h = 1, M_i = 1, M_s = 1,
                     inner_bc = :dirichlet, outer_bc = :dirichlet)
        # a bounded smooth synthetic 5-field vector (ψ, β¹, β², β³, Q), i⁰ at the flat seed.
        function synthU(dof, mesh)
            NF = 5
            coords = dof_coords(dof, mesh, refel)
            U = zeros(NF * dof.ndofs)
            for g in 1:dof.ndofs
                x = coords[g]
                if all(isfinite, x)
                    b = (1.0 + 0.3 * sin(0.2x[1]) * cos(0.1x[2]), 0.05 * sin(0.1x[1]),
                         -0.04 * cos(0.1x[2]), 0.03 * sin(0.1x[3]), 1.0 + 0.1 * cos(0.1x[1]))
                    for f in 1:NF
                        U[(f - 1) * dof.ndofs + g] = b[f]
                    end
                else
                    U[g] = 1.0
                    U[4 * dof.ndofs + g] = 1.0
                end
            end
            return U
        end
        mesh = mk(2); dof = DofHandler(mesh, p)
        U = synthU(dof, mesh)
        # identity: transfer onto the same mesh reproduces U to machine precision.
        Ui = transfer_solution(U, dof, mesh, dof, mesh, refel, m)
        @test maximum(abs.(Ui .- U)) < 1e-10
        # resolution change (different topology): finite and bounded — a smooth seed, no jump.
        mesh2 = mk(4); dof2 = DofHandler(mesh2, p)
        @test dof2.ndofs != dof.ndofs
        U2 = transfer_solution(U, dof, mesh, dof2, mesh2, refel, m)
        @test all(isfinite, U2)
        @test maximum(abs.(U2)) ≤ 1.1 * maximum(abs.(U))      # interpolant of a bounded field stays bounded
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
