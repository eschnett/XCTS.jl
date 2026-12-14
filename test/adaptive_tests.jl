# Automated mesh adaptation (`solve_xcts_adaptive`). Gates the convergence-driven loop on a
# single exact Kerr–Schild hole (width=Inf, M_ADM → 1): from a coarse seed the loop must reduce
# the truncation proxy and drive the ADM-mass QoI toward the analytic value, choosing p-refinement
# for the (smooth) hole field; forcing no p-headroom must instead exercise the h-refinement path
# (a resolution knob is bumped) and still run warm-started.

using Test
using XCTS
using XCTS: solve_xcts_adaptive, adm_quantities
using HexMeshes: make_one_hole_ball_mortar_mesh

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
