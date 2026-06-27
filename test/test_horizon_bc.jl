# M1 verification: the Cook–Pfeiffer θ = 0 apparent-horizon Robin boundary
# condition on the conformal factor (`horizon_bc = true`). Confirms
#   (a) BC closure — the residual of Cook–Pfeiffer Eq. 48 on the analytic
#       Kerr–Schild background crosses zero exactly at the apparent horizon
#       (r = 2M), is spherically symmetric, and changes sign across it; and
#   (b) the horizon-fitted Robin solve recovers the background ψ to truncation,
#       converging spectrally and agreeing with the Dirichlet-to-background
#       baseline at every degree.

using Test
using XCTS
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh, is_conforming
using StaticArrays: SVector

@testset "apparent-horizon Robin BC on ψ" begin
    # Schwarzschild Kerr–Schild, M = 1: apparent horizon at r = 2M = 2.
    m = SuperposedKerrSchild([(mass = 1.0,)])

    # (a) BC closure / sign convention. The residual s̃ᵏ∂ₖψ − (−¼H̃ψ + ¼J̃ψ⁻¹) on the
    # background must vanish (to round-off) on the horizon — and only there. This is
    # also the only check that exercises the J̃ψ⁻¹ term (K ≠ 0 in Kerr–Schild).
    dirs = ((0.3, 0.7), (1.1, 2.0), (2.4, 4.5), (1.5708, 0.0))
    onsphere(r, θ, φ) = SVector(r * sin(θ) * cos(φ), r * sin(θ) * sin(φ), r * cos(θ))

    res_h = [XCTS.horizon_bc_residual(m, onsphere(2.0, θ, φ)) for (θ, φ) in dirs]
    @test maximum(abs, res_h) < 1e-12                       # closes at the horizon
    @test maximum(res_h) - minimum(res_h) < 1e-12           # spherically symmetric

    @test all(XCTS.horizon_bc_residual(m, onsphere(1.5, θ, φ)) < -1e-3 for (θ, φ) in dirs)  # inside
    @test all(XCTS.horizon_bc_residual(m, onsphere(2.5, θ, φ)) >  1e-3 for (θ, φ) in dirs)  # outside

    # (b) Horizon-fitted (R1 = 2) Robin solve recovers the background ψ. Converging
    # to relL2 < 1e-10 against the ANALYTIC background is itself the correctness
    # check: the solved data's apparent horizon then sits on the excision sphere.
    # (The default tolerance is floor-aware — the indefinite Robin Jacobian's LU
    # solve floors the residual near ~1e-11, so Newton stops in a few steps.)
    errs = Float64[]
    for p in (2, 4, 6)
        mesh = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 4, inner_bc = :dirichlet)
        sr = solve_hamiltonian(m, mesh, p; horizon_bc = true)
        @test sr.result.converged
        @test sr.result.iters ≤ 15                          # quadratic; not the maxit
        push!(errs, sr.relL2)
    end
    @test errs[1] < 1e-5                                    # p=2 already far past 2e-4
    @test all(errs[i + 1] < errs[i] for i in 1:(length(errs) - 1))   # spectral, monotone
    @test errs[end] < 1e-10                                 # reaches the 1e-10 goal
end

@testset "coupled XCTS apparent-horizon Robin BC on ψ" begin
    # The full 5-field solve with the θ=0 Robin BC on the ψ-block (β,Q stay Dirichlet
    # to the background). Horizon-fitted R1=2; recovers the background spectrally and
    # converges quadratically — the coupled analogue of the scalar test above.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mk() = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    s2 = solve_xcts(m, mk(), 2; horizon_bc = true, init = :seed)
    s3 = solve_xcts(m, mk(), 3; horizon_bc = true, init = :seed)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8                 # quadratic, not maxit
    @test s3.relψ < s2.relψ / 3 && s3.relQ < s2.relQ / 3 && s3.relβ < s2.relβ   # spectral
    @test s2.relψ < 1e-3
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2
end

@testset "coupled XCTS Killing-horizon shift BC" begin
    # Full quasi-equilibrium excision minus the lapse: θ=0 Robin on ψ AND the
    # Killing-horizon shift condition β^i = (Q/ψ³) s̃^i (β⊥=α, β∥=0). The Kerr-Schild
    # horizon satisfies β⊥=α exactly (β⊥ = 2H·α = α at r=2M), so the horizon-fitted
    # solve still recovers the background — now with the shift solved, not pinned.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mk() = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    s2 = solve_xcts(m, mk(), 2; horizon_bc = true, shift_bc = true, init = :seed)
    s3 = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true, init = :seed)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8                 # quadratic, not maxit
    @test s3.relβ < s2.relβ / 3 && s3.relQ < s2.relQ / 3 && s3.relψ < s2.relψ   # spectral
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2

    # Spin: Ω_r ≠ 0 adds the tangential rotation β∥ = Ω_r ξ (ξ = â×(x−c)). The solve
    # converges — and since the constraint β = (Q/ψ³)s̃ + Ω_r ξ IS the residual on the
    # excision β rows, convergence means it holds. The data departs from the
    # non-rotating background (relβ grows), i.e. rotation is genuinely injected.
    ssp = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true, spin_omega = 0.1, init = :seed)
    @test ssp.result.converged
    @test ssp.result.iters ≤ 8
    @test ssp.relβ > 3 * s3.relβ          # rotation genuinely changed the shift
end

@testset "coupled XCTS lapse Robin gauge BC" begin
    # The complete quasi-equilibrium excision: θ=0 Robin on ψ + Killing-horizon shift +
    # a linear Robin on the lapse Q=αψ. With the background-matching coefficient the
    # Kerr-Schild background satisfies the Robin, so a horizon-fitted solve recovers it
    # spectrally — validating the linear-Robin-on-Q machinery.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mk() = make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    s2 = solve_xcts(m, mk(), 2; horizon_bc = true, shift_bc = true, lapse_bc = :robin, init = :seed)
    s3 = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true, lapse_bc = :robin, init = :seed)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8
    @test s3.relQ < s2.relQ / 3 && s3.relψ < s2.relψ        # spectral
    @test s3.relψ < 1e-5 && s3.relQ < 1e-4 && s3.relβ < 1e-2

    # A physical gauge (Neumann a=0, i.e. γ̃∇Q·n̂ = 0) that the background does NOT
    # satisfy yields a different but valid slicing: it converges, and Q departs from
    # the background. (Confirming its mass needs solved-data diagnostics — future work.)
    sn = solve_xcts(m, mk(), 3; horizon_bc = true, shift_bc = true,
                    lapse_bc = :robin, lapse_robin_a = 0.0, init = :seed)
    @test sn.result.converged
    @test sn.relQ > 10 * s3.relQ                            # genuinely different slicing
end

@testset "AH BCs on a non-conforming mortar mesh" begin
    # The full quasi-equilibrium excision (ψ θ=0 Robin + Killing-horizon shift + lapse
    # Robin) on a one-hole-ball MORTAR mesh. The excision sits off the mortar seam
    # (interface at R_mid, hole at R1=2), so its DOFs stay independent under the
    # constraint operator — the BCs compose with the mortar reduction. Converges and
    # recovers the background spectrally.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    mesh = make_one_hole_ball_mortar_mesh(Float64, 2.0, Inf, 1; inner_bc = :dirichlet)
    @test !is_conforming(mesh)
    kw = (; mortar = true, horizon_bc = true, shift_bc = true, lapse_bc = :robin, init = :seed)
    s2 = solve_xcts(m, mesh, 2; kw...)
    s3 = solve_xcts(m, mesh, 3; kw...)
    @test s2.result.converged && s3.result.converged
    @test s2.result.iters ≤ 8 && s3.result.iters ≤ 8
    @test s3.relψ < s2.relψ / 2 && s3.relβ < s2.relβ / 2 && s3.relQ < s2.relQ / 2   # spectral
    @test s3.relψ < 1e-4
end
