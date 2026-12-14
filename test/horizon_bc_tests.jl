# Verification of the SpEC isolated-horizon excision boundary conditions:
#   (a) BC closure — the Cook–Pfeiffer θ = 0 residual on the analytic Kerr–Schild
#       background crosses zero exactly at the apparent horizon (r = 2M);
#   (b) the coupled horizon-fitted solve recovers the background spectrally for the
#       ψ Robin BC and the no-shear shift BC (β⊥ = α + v∥), including the
#       orbital-corotation regression (Ω₀ = 0 is inert);
#   (c) the full BC set composes with the non-conforming mortar reduction;
#   (d) per-hole horizon angular velocities: Kerr's sign and value, each excision node
#       on its own hole, and a spinning hole solved with Kerr's Ω⃗_H;
#   (e) moving holes: β = αs − V on a boosted horizon, the velocities and ∂_t K from the free
#       data, and a boosted hole solved in the standard and the extended system.
# Single-BH validation uses the direct LU (`linear = :lu`, machine precision).

using Test
using XCTS
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh, is_conforming
using HexCGSEM: ReferenceElement
using StaticArrays: SVector
using LinearAlgebra: cross, dot, norm
using ForwardDiff: ForwardDiff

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

@testset "per-hole horizon angular velocities" begin
    # Kerr's sign: on the equator of a spinning Kerr-Schild horizon (the spheroid
    # (x²+y²)/(r₊²+a²) + z²/r₊² = 1), β = αs − Ω⃗_H × x.
    M, a = 1.0, 0.5
    rp = M + sqrt(M^2 - a^2)
    m = SuperposedKerrSchild([(mass = M, spin = a)])
    Ω = kerr_horizon_omega(M, a)
    @test Ω ≈ SVector(0.0, 0.0, a / (rp^2 + a^2))
    @test kerr_horizon_omega(M, (0.0, a, 0.0)) ≈ SVector(0.0, a / (rp^2 + a^2), 0.0)
    for x in (SVector(sqrt(rp^2 + a^2), 0.0, 0.0), SVector(0.0, -sqrt(rp^2 + a^2), 0.0))
        dF = SVector(2x[1] / (rp^2 + a^2), 2x[2] / (rp^2 + a^2), 2x[3] / rp^2)
        γu = inv(spatial_metric(m, x))
        s = γu * dF / sqrt(dot(dF, γu * dF))
        @test shift(m, x) - lapse(m, x) * s ≈ -cross(Ω, x) atol = 1e-14
    end
    @test_throws ArgumentError kerr_horizon_omega(1.0, 1.0)

    # Two holes, SpEC free data: the excision centres are the hole positions (not the
    # origin), each node takes its own hole's Ω⃗, and the older `spin_omega` keeps its sense.
    holes = [(mass = 0.5, position = (3.0, 0.0, 0.0), width = 6.0),
             (mass = 0.5, position = (-3.0, 0.0, 0.0), width = 6.0)]
    for mh in (SuperposedKerrSchild(holes), SuperposedKerrSchildSpEC(holes))
        @test XCTS._default_centers(mh) == [SVector(3.0, 0.0, 0.0), SVector(-3.0, 0.0, 0.0)]
    end
    mh = SuperposedKerrSchildSpEC(holes)
    cs = XCTS._default_centers(mh)
    coords = [SVector(4.0, 0.0, 0.0), SVector(3.0, 1.0, 0.0), SVector(-3.0, 0.0, 1.0), SVector(-2.0, 0.0, 0.0)]
    Ωs = XCTS._horizon_omegas([(0.0, 0.0, 0.1), (0.2, 0.0, 0.0)], 0.0, (0.0, 0.0, 1.0), 2)
    ss, vs = XCTS._shift_bc_data(mh, coords, 1:4, cs, Ωs)
    for (x, v, s) in zip(coords, vs, ss)
        k = x[1] > 0 ? 1 : 2
        @test v ≈ -cross(Ωs[k], x - cs[k])
        @test dot(s, x - cs[k]) > 0                     # normal points away from its own hole
    end
    @test XCTS._horizon_omegas(nothing, 0.1, (0.0, 0.0, 2.0), 2) == fill(SVector(0.0, 0.0, -0.1), 2)
    @test_throws ArgumentError XCTS._horizon_omegas([(0.0, 0.0, 0.1)], 0.0, (0.0, 0.0, 1.0), 2)
    @test_throws ArgumentError XCTS._horizon_omegas([(0.0, 0.0, 0.1)], 0.1, (0.0, 0.0, 1.0), 1)
end

@tier :gate @testset "spinning hole with Kerr's horizon angular velocity" begin
    # A spinning hole (spin axis tilted off ẑ) on a round excision at r₊: Kerr's Ω⃗_H brings
    # the shift several times closer to the background than a non-rotating horizon, and the
    # opposite sense is worse still. (Not onto it: the Kerr-Schild horizon is a spheroid.)
    M, a = 1.0, 0.3
    rp = M + sqrt(M^2 - a^2)
    â = SVector(1.0, 1.0, 0.0) / sqrt(2.0)
    m = SuperposedKerrSchild([(mass = M, spin = a * â)])
    Ω = kerr_horizon_omega(M, a * â)
    solve(om) = solve_xcts(m, make_shell_mesh(Float64, rp, Inf, 2; M_r = 2, inner_bc = :dirichlet), 3;
                           horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, horizon_omega = [om],
                           init = :seed, linear = :lu)
    sΩ, s0, sm = solve(Ω), solve(0 * Ω), solve(-Ω)
    @test sΩ.result.converged && s0.result.converged && sm.result.converged
    @test sΩ.relβ < s0.relβ / 3 < sm.relβ / 3
    @test sΩ.relβ < 3e-3 && sΩ.relψ < 1e-4
end

@testset "moving holes: the horizon velocity" begin
    # On a boosted Kerr-Schild horizon — at t = 0 the Lorentz-contracted ellipsoid
    # γ²(r·V̂)² + |r⊥|² = (2M)² about the centre — β = αs − V exactly.
    M, V = 0.5, SVector(0.2, 0.1, 0.0)
    v = norm(V); γ = 1 / sqrt(1 - v^2); V̂ = V / v
    c = SVector(1.0, 2.0, 0.0)
    m = SuperposedKerrSchild([(mass = M, velocity = V, position = Tuple(c))])
    for n̂ in (SVector(1.0, 0, 0), SVector(0, 1.0, 0), SVector(0, 0, 1.0), SVector(1.0, -1, 1) / sqrt(3.0))
        μ = dot(n̂, V̂)
        r = 2M / sqrt(γ^2 * μ^2 + 1 - μ^2) * n̂
        dF = γ^2 * dot(r, V̂) * V̂ + (r - dot(r, V̂) * V̂)
        γu = inv(spatial_metric(m, c + r))
        s = γu * dF / sqrt(dot(dF, γu * dF))
        @test shift(m, c + r) - lapse(m, c + r) * s ≈ -V atol = 1e-14
    end

    # The free data record the velocities (through the SpEC wrapper too, and in the low-level
    # constructor); the BC data add −Vₐ for each node's own hole.
    holes = [(mass = 0.5, position = (3.0, 0.0, 0.0), velocity = (0.0, 0.1, 0.0)),
             (mass = 0.5, position = (-3.0, 0.0, 0.0), velocity = (0.0, -0.1, 0.0))]
    mh = SuperposedKerrSchildSpEC(holes)
    Vs = XCTS._horizon_velocities(nothing, mh, 2)
    @test Vs == [SVector(0.0, 0.1, 0.0), SVector(0.0, -0.1, 0.0)]
    @test SuperposedKerrSchild(mh.base.components, mh.base.centers, mh.base.widths).velocities == fill(zero(SVector{3, Float64}), 2)
    @test XCTS._horizon_velocities(nothing, mh.base.components[1], 3) == fill(zero(SVector{3, Float64}), 3)
    @test_throws ArgumentError XCTS._horizon_velocities(nothing, mh, 3)
    @test_throws ArgumentError XCTS._horizon_velocities([(0.0, 0.0, 0.0)], mh, 2)
    cs = XCTS._default_centers(mh)
    Ωs = [SVector(0.0, 0.0, 0.1), SVector(0.0, 0.0, 0.0)]
    coords = [SVector(4.0, 0.0, 0.0), SVector(-3.0, 0.0, 1.0)]
    _, vs = XCTS._shift_bc_data(mh, coords, 1:2, cs, Ωs, Vs)
    @test vs[1] ≈ -Vs[1] - cross(Ωs[1], coords[1] - cs[1])
    @test vs[2] ≈ -Vs[2]

    # ∂_t K of the free data, for the extended system's lapse equation: −V·∇K for a moving
    # hole (plain and SpEC, whose K is superposed directly), zero at rest. Unattenuated: the
    # attenuation window stays in place while the hole moves (as for ũ).
    for mk in (SuperposedKerrSchild, SuperposedKerrSchildSpEC)
        mb = mk([(mass = 0.5, velocity = Tuple(V), position = Tuple(c))])
        for x in (SVector(2.5, 0.3, -0.2), SVector(0.0, 1.5, 1.0))
            gK = ForwardDiff.gradient(y -> mean_curvature(mb, y), x)
            @test mean_curvature_time_derivative(mb, x) ≈ -dot(V, gK) rtol = 1e-12
        end
    end
    @test mean_curvature_time_derivative(SuperposedKerrSchild([(mass = 1.0,)]), SVector(2.5, 0.3, 0.1)) == 0
end

@tier :gate @testset "a boosted hole with the horizon velocity" begin
    # A hole moving at v = 0.2 on a round excision at r = 2M (the horizon to O(v²)), in the
    # standard system and in the extended one (with ∂_t K = −V·∇K from the free data). With −V
    # (the free data's velocity, the default) each solve converges near the boosted background
    # and P_ADM ≈ γMv. (Without −V Newton stalls; without ∂_t K, P_ADM is 12% low.)
    M, v = 1.0, 0.2
    γ = 1 / sqrt(1 - v^2)
    m = SuperposedKerrSchild([(mass = M, velocity = (v, 0.0, 0.0))])
    for lapse in (:fixed, :solved)
        mesh = make_shell_mesh(Float64, 2M, Inf, 2; M_r = 2, inner_bc = :dirichlet)
        s = solve_xcts(m, mesh, 3; horizon_bc = true, shift_bc = true, lapse_bc = :dirichlet, lapse,
                       init = :seed, linear = :lu)
        a = adm_quantities(m, s.U, s.dof, mesh, ReferenceElement(Float64, 3))
        @test s.result.converged && s.result.iters ≤ 6
        @test isapprox(a.P_ADM[1], γ * M * v; rtol = 0.03)
        @test isapprox(a.M_ADM, γ * M; rtol = 0.02)
        @test s.relβ < 1e-2 && s.relψ < 1e-4
    end
end
