# Verification of the SpEC isolated-horizon excision boundary conditions:
#   (a) BC closure — the Cook–Pfeiffer θ = 0 residual on the analytic Kerr–Schild
#       background crosses zero exactly at the apparent horizon (r = 2M);
#   (b) the coupled horizon-fitted solve recovers the background spectrally for the
#       ψ Robin BC and the no-shear shift BC (β⊥ = α + v∥), including the
#       orbital-corotation regression (Ω₀ = 0 is inert);
#   (c) the full BC set composes with the non-conforming mortar reduction.
# Single-BH validation uses the direct LU (`linear = :lu`, machine precision).

using Test
using XCTS
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: ReferenceElement
using StaticArrays: SVector

@testset "apparent-horizon Robin BC closure on ψ" begin
    # Schwarzschild Kerr–Schild, M = 1: apparent horizon at r = 2M = 2. The residual
    # s̃ᵏ∂ₖψ − (−¼H̃ψ + ¼J̃ψ⁻¹) on the background must vanish (to round-off) on the
    # horizon — and only there. This also exercises the J̃ψ⁻¹ term (K ≠ 0 in KS).
    m = SuperposedKerrSchild([(mass = 1.0,)])
    onsphere(r, θ, φ) = SVector(r * sin(θ) * cos(φ), r * sin(θ) * sin(φ), r * cos(θ))
    dirs = ((0.3, 0.7), (1.1, 2.0), (2.4, 4.5), (1.5708, 0.0))
    res_h = [XCTS.horizon_bc_residual(m, onsphere(2.0, θ, φ)) for (θ, φ) in dirs]
    @test maximum(abs, res_h) < 1e-12                       # closes at the horizon
    @test maximum(res_h) - minimum(res_h) < 1e-12           # spherically symmetric
    @test all(XCTS.horizon_bc_residual(m, onsphere(1.5, θ, φ)) < -1e-3 for (θ, φ) in dirs)  # inside
    @test all(XCTS.horizon_bc_residual(m, onsphere(2.5, θ, φ)) >  1e-3 for (θ, φ) in dirs)  # outside
end

@testset "coupled XCTS apparent-horizon Robin BC on ψ" begin
    # The full 5-field solve with the θ=0 Robin BC on the ψ-block (β,Q stay Dirichlet
    # to the background). Horizon-fitted R1=2; recovers the background spectrally and
    # converges quadratically.
    # `lapse_bc = :dirichlet` (Q pinned to the exact background) so the single vacuum hole is
    # reproduced exactly — a clean machinery check of the solved-K ψ-BC. (The production default
    # `:neumann` leaves the lapse free, so it would NOT reproduce the background lapse; see the
    # Neumann-lapse testset below.)
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mk() = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    s2 = solve_xcts(m, mk(), 2; horizon_bc = true, lapse_bc = :dirichlet, init = :seed, linear = :lu)
    s3 = solve_xcts(m, mk(), 3; horizon_bc = true, lapse_bc = :dirichlet, init = :seed, linear = :lu)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8                 # quadratic, not maxit
    @test s3.relψ < s2.relψ / 3 && s3.relQ < s2.relQ / 3 && s3.relβ < s2.relβ   # spectral
    @test s2.relψ < 1e-3
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2
end

# The Robin and shift BCs are in the quick tier on the conforming shell, at their cheapest.
@tier :gate @testset "Neumann lapse (default): converges + clean MOTS" begin
    # The production default `lapse_bc = :neumann` (Cook–Pfeiffer): the lapse is un-pinned, so the
    # solve no longer reproduces the background lapse — but it must still converge, and the excision
    # must remain a marginally-trapped surface (|Θ| → 0). The mass becomes a solve output (the
    # excision radius, not the background, sets it), so M_ADM ≠ M exactly.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mesh = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 4, inner_bc = :dirichlet)
    refel = ReferenceElement(Float64, 4)
    s = solve_xcts(m, mesh, 4; horizon_bc = true, shift_bc = true, lapse_bc = :neumann, init = :seed, linear = :lu)
    @test s.result.converged && s.result.iters ≤ 10
    hor = apparent_horizon(m, s.U, s.dof, mesh, refel; origin = SVector(0.0, 0.0, 0.0), lmax = 8, r_guess = 2.1, maxiters = 300)
    @test hor.success && hor.H_norm < 1e-3          # excision is a MOTS of the solved data
end

@testset "coupled XCTS no-shear shift BC" begin
    # θ=0 Robin on ψ AND the no-shear (Killing-horizon) shift β^i = (Q/ψ³) s̃^i + v∥.
    # The Kerr-Schild horizon satisfies β⊥ = α exactly, so the non-rotating
    # (Ω_spin = Ω₀ = 0) horizon-fitted solve recovers the background.
    # `lapse_bc = :dirichlet` again, so the non-rotating horizon-fitted solve reproduces the
    # background exactly (the machinery check for the no-shear shift BC).
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mk() = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    s2 = solve_xcts(m, mk(), 2; horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, init = :seed, linear = :lu)
    s3 = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, init = :seed, linear = :lu)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8                 # quadratic, not maxit
    @test s3.relβ < s2.relβ / 3 && s3.relQ < s2.relQ / 3 && s3.relψ < s2.relψ   # spectral
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2

    # Intrinsic spin: Ω_spin ≠ 0 adds β∥ = Ω_spin (â×(x−c)); the constraint
    # β = (Q/ψ³)s̃ + v∥ IS the excision residual, so convergence ⇒ it holds, and the
    # data departs from the non-rotating background (relβ grows).
    ssp = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, spin_omega = 0.1, init = :seed, linear = :lu)
    @test ssp.result.converged && ssp.result.iters ≤ 8
    @test ssp.relβ > 3 * s3.relβ          # rotation genuinely changed the shift

    # `orbital_omega` is deprecated and IGNORED (inertial frame): setting it must not change the
    # solution (identical to the non-rotating solve), and it must emit no error.
    o0 = solve_xcts(m, mk(), 2; horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, orbital_omega = 0.5, init = :seed, linear = :lu)
    @test isapprox(o0.relβ, s2.relβ; rtol = 1e-8)
end

@tier :gate @testset "AH BCs on a non-conforming mortar mesh" begin
    # The isolated-horizon excision (ψ θ=0 Robin + no-shear shift) on a one-hole-ball
    # MORTAR mesh. The excision sits off the mortar seam, so its DOFs stay independent
    # under the constraint operator — the BCs compose with the mortar reduction.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mesh = make_one_hole_ball_mortar_mesh(Float64, 2.0, Inf, 1; inner_bc = :dirichlet)
    @test !is_conforming(mesh)
    kw = (; mortar = true, horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, init = :seed, linear = :lu)
    s2 = solve_xcts(m, mesh, 2; kw...)
    s3 = solve_xcts(m, mesh, 3; kw...)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8
    @test s3.relβ < s2.relβ / 2 && s3.relQ < s2.relQ / 2   # spectral (relψ already at its ~1e-6 floor by p=2)
    @test s3.relψ < 1e-4
end
