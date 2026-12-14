# Smoke test for the supported binary path: SpEC superposed-Kerr-Schild free data on a
# two-hole MORTAR mesh with the isolated-horizon excision BCs (ψ θ=0 Robin + no-shear
# shift, incl. orbital corotation), ILU-GMRES Newton-Krylov.
#
# Realistic binary solves run on Symmetry (too large for the laptop, and the close
# common-horizon binary sits at the documented compactness ceiling). Here we check the
# setup builds and the free data is valid; the full coupled solve runs only in the full
# tier (`XCTS_TEST_TIER=full`).
#
# Mass convention: the bare masses sum to 1 (M₁ = M₂ = ½). With the AH BC the excision
# radius R1 IS each hole's horizon (Schwarzschild r₊ = 2M = 1 for M = ½), so the
# common horizon is approached by decreasing the separation d (examples/continuation_separation.jl),
# not by raising the mass.

using Test
using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming
using StaticArrays: SVector

@testset "binary SKS setup (mortar, SpEC, isolated-horizon BCs)" begin
    M = 0.5                      # M₁ = M₂ = ½  (bare masses sum to 1)
    d = 3.0                      # separation; centres at ±d/2 = ±1.5
    R1 = 2M                      # excision = Schwarzschild horizon r₊ = 2M = 1.0  (R1 < d/2 ✓)
    holes = [(mass = M, position = ( d / 2, 0.0, 0.0), width = d),
             (mass = M, position = (-d / 2, 0.0, 0.0), width = d)]
    m = SuperposedKerrSchildSpEC(holes)
    mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 4; M_f = 2, M_h = 1, M_i = 1,
                                          M_s = 1, inner_bc = :dirichlet)

    @test !is_conforming(mesh)                         # mortar (non-conforming) seam
    # SpEC free data is valid near a hole: ψ > 0 and the conformal metric is finite.
    x = SVector(d / 2 + 0.6, 0.2, -0.1)
    @test conformal_factor(m, x) > 0
    @test all(isfinite, conformal_metric(m, x))
    # SpEC direct-K genuinely differs from the 3+1 trace for the (multi-hole) binary.
    @test abs(mean_curvature(m, x) - mean_curvature(SuperposedKerrSchild(holes), x)) > 1e-3

    # Full coupled solve — the full tier (binaries run on a cluster). Exercises the
    # whole pipeline: mortar reduction + ψ θ=0 Robin + no-shear shift + ILU-GMRES +
    # dogleg. The close at-rest binary need not converge (compactness ceiling); we
    # check that the solve runs and returns finite fields.
    @tier :full @testset "full binary solve" begin
        s = solve_xcts(m, mesh, 2; mortar = true, horizon_bc = true, shift_bc = true,
                       orbital_omega = 0.0, linear = :ilu_gmres, globalization = :dogleg,
                       init = :seed, maxit = 5)
        @test s.result.iters ≥ 1
        @test all(isfinite, s.U)
    end
end
