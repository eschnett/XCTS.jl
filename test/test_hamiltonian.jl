# M1 verification: the single-black-hole XCTS Hamiltonian constraint on a
# compactified spherical-shell mesh with inside-horizon excision. Confirms
#   (a) the SKS free data is self-consistent (the conformal Hamiltonian residual at
#       ψ_exact is machine zero for vacuum Schwarzschild and Kerr data),
#   (b) the conformal factor ψ converges spectrally to the analytic value, past the
#       ~2e-4 reliability cap of the old unstructured-curved-tet discretization,
#       down to ≤ 1e-10, with quadratic (few-step) Newton convergence and no BC
#       floor (the compactification imposes ψ = 1 exactly at i⁰), and
#   (c) a spinning Kerr hole solves cleanly — no spin ceiling.

using Test
using XCTS
using HexMeshes: make_shell_mesh
using StaticArrays: SVector

@testset "single-BH Hamiltonian constraint" begin
    # (a) Free-data self-consistency: residual at ψ_exact ≈ 0 for vacuum data.
    for spin in (0.0, 0.6)
        m = SuperposedKerrSchild([(mass = 1.0, spin = spin)])
        for x in (SVector(2.0, 0.5, -0.3), SVector(6.0, -1.0, 2.0))
            @test abs(conformal_hamiltonian_residual(m, x)) < 1e-12
        end
    end

    # (b) Schwarzschild: spectral p-convergence to the target, quadratic Newton.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    errs = Float64[]
    for p in (2, 4, 6)
        mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 4, inner_bc = :dirichlet)
        sol = solve_hamiltonian(m, mesh, p)
        @test sol.result.converged
        @test sol.result.iters ≤ 6                       # quadratic; not the maxit
        push!(errs, sol.relL2)
    end
    @test errs[1] < 1e-5                                  # p=2 already far past 2e-4
    @test all(errs[i + 1] < errs[i] for i in 1:(length(errs) - 1))   # spectral, monotone
    @test errs[end] < 1e-10                               # p=6 reaches the 1e-10 goal (≈1.4e-11)

    # (c) Spinning Kerr (a = 0.6), excision inside the horizon (r₊ = 1.8) and outside
    # the ring (ρ = 0.6): the solve converges and is accurate — no spin ceiling.
    mk = SuperposedKerrSchild([(mass = 1.0, spin = 0.6)])
    meshk = make_shell_mesh(Float64, 1.2, Inf, 2; M_r = 3, inner_bc = :dirichlet)
    solk = solve_hamiltonian(mk, meshk, 6)
    @test solk.result.converged
    @test solk.relL2 < 1e-8                               # ≈6.9e-10 in practice
end
