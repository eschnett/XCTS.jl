# Validate ILU-preconditioned GMRES linear solver: must converge (quadratic Newton) and
# match the direct-LU solution, on both the conforming shell and the mortar mesh, for
# linesearch and dogleg globalizations.
using XCTS, HexMeshes, HexCGSEM
using Printf
SKS = XCTS.SuperposedKerrSchild
m = SKS([(mass = 1.0, spin = 0.0)])

run(label, mesh, p; kw...) = (t = @elapsed s = solve_xcts(m, mesh, p; verbose = false, tol = 1e-10, maxit = 30, kw...);
    @printf("  %-34s conv=%s it=%2d ‖R‖→%.1e relψ=%.2e relβ=%.2e relQ=%.2e  (%.1fs)\n",
            label, s.result.converged, s.result.iters, s.result.history[end], s.relψ, s.relβ, s.relQ, t); s)

println("=== conforming shell single-BH, p=4 ===")
shell = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 4, inner_bc = :dirichlet)
sref = run("LU      / dogleg     (baseline)", shell, 4; method = :tangent, linear = :lu, globalization = :dogleg)
sild = run("ILU-GMRES / dogleg",            shell, 4; method = :tangent, linear = :ilu_gmres, globalization = :dogleg)
sils = run("ILU-GMRES / linesearch",        shell, 4; method = :tangent, linear = :ilu_gmres, globalization = :linesearch)
@printf("  ‖U_ilu - U_lu‖∞ (dogleg)     = %.2e\n", maximum(abs, sild.U .- sref.U))
@printf("  ‖U_ilu - U_lu‖∞ (linesearch) = %.2e\n", maximum(abs, sils.U .- sref.U))

println("=== mortar one-hole single-BH, p=3 (linear=:ilu_gmres) ===")
mo = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, 4; M_f = 2, inner_bc = :dirichlet, outer_bc = :dirichlet)
run("ILU-GMRES / dogleg  mortar", mo, 3; mortar = true, method = :tangent, linear = :ilu_gmres, globalization = :dogleg)
run("LU        / dogleg  mortar", mo, 3; mortar = true, method = :tangent, linear = :lu, globalization = :dogleg)
println("VALIDATE-ILU DONE")
