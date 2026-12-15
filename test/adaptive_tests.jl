# Automated mesh adaptation (`solve_xcts_adaptive`). Gates the convergence-driven loop on a
# single exact Kerr–Schild hole (width=Inf, M_ADM → 1): from a coarse seed the loop must reduce
# the truncation proxy and drive the ADM-mass QoI toward the analytic value, choosing p-refinement
# for the (smooth) hole field; forcing no p-headroom must instead exercise the h-refinement path
# (a resolution knob is bumped) and still run warm-started. Plus a solve-free decision-level
# regression for the binary p=2 h-runaway (the M_ADM=1.311 failure).

using Test
using XCTS
using XCTS: solve_xcts_adaptive, adm_quantities, _refine_move, _plan_refinement, _qoi_verdict
using HexMeshes: make_one_hole_ball_mortar_mesh, make_asymmetric_two_hole_ball_mortar_mesh,
                 element_region

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

@testset "solve_xcts_adaptive (single hole)" begin
    m = SuperposedKerrSchild([(mass = 1.0,)])       # exact KS free data ⇒ M_ADM → 1
    build_mesh(k) = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, k.M;
                        M_f = k.M_f, M_h = k.M_h, M_i = k.M_i, M_s = k.M_s,
                        inner_bc = :dirichlet, outer_bc = :dirichlet)
    knobs0 = (; M = 2, M_f = 2, M_h = 1, M_i = 1, M_s = 1)
    qoi = (U, mesh, dof, refel) -> adm_quantities(m, U, dof, mesh, refel).M_ADM
    common = (; horizon_bc = false, shift_bc = false, tol = 1e-10, maxit = 40,
              globalization = :linesearch, linear = :ilu_gmres, verbose = false)

    # Up to p = 5 over four levels: the driver's cheapest path is the h-refinement below.
    @tier :gate @testset "p-refinement + QoI self-test" begin
        _progress("adaptive p-refine from coarse seed")
        res = solve_xcts_adaptive(m, build_mesh, knobs0, 2;
                solve_opts = common, proxy_tol = 1e-4, sigma_p_threshold = 1.0,
                max_levels = 4, max_p = 5, weighting = :node,
                qoi = qoi, qoi_tol = 1e-4, verbose = false)
        @test length(res.history) ≥ 2
        @test res.converged
        # smooth hole ⇒ the loop should raise p (not h): final p exceeds the seed p
        @test res.p > 2
        # truncation proxy decreased from the seed to the final level
        @test res.history[end].max_proxy < res.history[1].max_proxy
        # ADM mass converged to the analytic value (single hole width=∞ ⇒ 1.0)
        @test isapprox(res.history[end].qoi, 1.0; atol = 5e-3)
        # node-weighted global norm is finite and positive at every level
        @test all(h -> isfinite(h.L2_H) && h.L2_H > 0, res.history)
    end

    @testset "h-refinement path (no p headroom)" begin
        _progress("adaptive h-refine (max_p = seed p)")
        # max_p == seed p ⇒ the loop cannot raise p, so it must bump a resolution knob.
        res = solve_xcts_adaptive(m, build_mesh, knobs0, 2;
                solve_opts = common, proxy_tol = 1e-6, sigma_p_threshold = 1.0,
                max_levels = 2, max_p = 2, weighting = :node, verbose = false)
        @test res.p == 2                                  # p never rose
        # at least one resolution knob grew beyond the seed (h-refinement happened)
        @test res.knobs != knobs0
        @test any(k -> getproperty(res.knobs, k) > getproperty(knobs0, k),
                  (:M, :M_f, :M_h, :M_i, :M_s))
        @test res.U !== nothing                           # produced a solution
    end
end

# Regression for the demonstrated binary failure (adaptive_binary.log, 2026-07-02): at p=2 the
# spectral-decay σ misclassified the smooth :hole region as rough, so every level h-doubled
# M,M_f (14k → 74k → 421k ndofs/field) while M_ADM sat at the p=2-quality 1.311 (true ≈1.12,
# per the fixed-knob p-sweep) until the 150k budget stopped the run — and the two-level QoI
# agreement across that QoI-irrelevant h-move nearly declared it converged. Decision-level
# tests on the REAL binary example meshes; no solves, so this is cheap enough for CI.
@testset "refinement policy (binary p=2 h-runaway regression)" begin
    knobs0 = (; M = 2, M_f = 2, M_h = 1, M_i = 1, M_s = 1)

    @testset "_refine_move gates" begin
        # rough σ at p=2 is untrusted below sigma_trust_p ⇒ p-move, not the M,M_f ×2 h-move
        k, p, _ = _refine_move(knobs0, 2, :hole, 0.3; sigma_p_threshold = 1.0,
                               max_p = 6, sigma_trust_p = 4)
        @test p == 3 && k == knobs0
        # pure σ control (sigma_trust_p = 0) keeps the legacy rough ⇒ h-doubling behavior
        k, p, _ = _refine_move(knobs0, 2, :hole, 0.3; sigma_p_threshold = 1.0,
                               max_p = 6, sigma_trust_p = 0)
        @test p == 2 && k.M == 4 && k.M_f == 4
        # a QoI stall forces p even where σ is trusted and rough
        k, p, _ = _refine_move(knobs0, 4, :hole, 0.3; sigma_p_threshold = 1.0,
                               max_p = 6, sigma_trust_p = 4, force_p = true)
        @test p == 5 && k == knobs0
        # no p headroom: the h-branch is taken regardless of the gates
        k, p, _ = _refine_move(knobs0, 2, :hole, 0.3; sigma_p_threshold = 1.0,
                               max_p = 2, sigma_trust_p = 4, force_p = true)
        @test p == 2 && k.M == 4 && k.M_f == 4
    end

    @testset "_qoi_verdict: agreement across a QoI-irrelevant h-move is not convergence" begin
        # L0→L1 of the binary run: the h-move left M_ADM at 1.311 (relΔ ≈ 3e-4) while the
        # true value is ≈1.12 — must read as a stall (probe p next), never as convergence.
        v = _qoi_verdict(1.3110, 1.3114, 1e-3, 10.0, :h, 2, 6)
        @test !v.converged && v.stalled
        # the same agreement across a p-move IS convergence evidence …
        v = _qoi_verdict(1.3110, 1.3114, 1e-3, 10.0, :p, 3, 6)
        @test v.converged
        # … as it is across an h-move at the p cap (no better probe available)
        v = _qoi_verdict(1.3110, 1.3114, 1e-3, 10.0, :h, 6, 6)
        @test v.converged
        # a responsive move (p 2→3 moved M_ADM 1.311→1.207): neither converged nor stalled
        v = _qoi_verdict(1.2075, 1.3114, 1e-4, 10.0, :p, 3, 6)
        @test !v.converged && !v.stalled
        # an unassessable pair (failed QoI evaluation) asserts nothing
        v = _qoi_verdict(NaN, 1.3114, 1e-4, 10.0, :h, 2, 6)
        @test !v.converged && !v.stalled
    end

    @testset "binary seed reaches p ≥ 3 within a 150k-ndof budget" begin
        # Walk the driver's refinement decisions on the binary example's mesh family with the
        # failure mode's indicator (worst proxy in :hole, σ < 1 everywhere). The old policy
        # h-doubled M 2→4→(8 = 421k > budget) and never left p=2.
        d = 6.0
        build_mesh(k) = make_asymmetric_two_hole_ball_mortar_mesh(Float64, 1.0, 1.0, Inf,
                            -d / 2, d / 2, k.M; L = d / 2, A_in = 2d,
                            M_f = k.M_f, M_h = k.M_h, M_i = k.M_i, M_s = k.M_s,
                            inner_bc = :dirichlet, outer_bc = :dirichlet)
        rough_ind(mesh) = (; proxy = [r === :hole ? 1.0 : 0.1 for r in element_region(mesh)],
                           sigma = fill(0.3, mesh.Ne))
        knobs, p = knobs0, 2
        mesh = build_mesh(knobs)
        budget = 150_000
        for _ in 1:8
            plan = _plan_refinement(mesh, rough_ind(mesh), knobs, p, build_mesh;
                                    sigma_p_threshold = 1.0, sigma_trust_p = 4,
                                    max_p = 6, max_ndofs = budget, force_p = false)
            plan === nothing && break
            @test plan.dof.ndofs ≤ budget         # never proposes an over-budget mesh
            knobs, p, mesh = plan.knobs, plan.p, plan.mesh
        end
        @test p ≥ 3                                # THE regression: old policy stayed at p=2
        @test p == 4 && knobs == knobs0            # actual path: p 2→3→4 (14k/48k/112k ndofs)
        # budget fallback: with more headroom the trusted-σ h-move (M=4, p=4: 575k ndofs)
        # degrades to the cheaper p-move (p=5: 218k ndofs) instead of stopping the run
        plan = _plan_refinement(mesh, rough_ind(mesh), knobs, 4, build_mesh;
                                sigma_p_threshold = 1.0, sigma_trust_p = 4,
                                max_p = 6, max_ndofs = 250_000, force_p = false)
        @test plan !== nothing && plan.p == 5 && plan.knobs == knobs0
        @test occursin("budget", plan.action)
    end
end
