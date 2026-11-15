# One harmonic Kerr hole (`SpacetimeMetrics.Harmonic`, mass `M = 1/2`, spin 0) through
# XCTS with the inner sphere deep inside the horizon (harmonic horizon `r = M`): Dirichlet
# to the free data on the sphere `r = R1` (`horizon_bc = false`), i⁰ outside. The exact
# solution is the free data themselves (harmonic Kerr is stationary in harmonic time, so
# ∂_t γ̃ = 0 and ∂_t K = 0 hold), so the solution's distance from them is the
# discretization error. Prints that error pointwise by radius, the independent
# constraints by radius (the solved data and the analytic data on the same mesh), the ADM
# mass and the horizon's irreducible mass.
#
#     julia -t 32 --project=. examples/harmonic_single.jl key=value …
#
# Keys (defaults): p=6 M=2 M_h=2 L=0.25 A=0.5 M_f=2 M_i=2 M_s=4 R1=0.125 mass=0.5
#                  tol=1e-10 gmres_rtol=1e-12 maxit=30 horizon=1

using XCTS, SpacetimeMetrics
using HexMeshes: make_one_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement, dof_coords
using StaticArrays: SVector
using Printf

const OPT = Dict(split(a, "="; limit = 2) |> (kv -> kv[1] => kv[2]) for a in ARGS)
opt(k, d) = get(OPT, k, d)
p    = parse(Int, opt("p", "6"));      Mt  = parse(Int, opt("M", "2"))
M_h  = parse(Int, opt("M_h", "2"));    M_f = parse(Int, opt("M_f", "2"))
M_i  = parse(Int, opt("M_i", "2"));    M_s = parse(Int, opt("M_s", "4"))
L    = parse(Float64, opt("L", "0.25")); A = parse(Float64, opt("A", "0.5"))
R1   = parse(Float64, opt("R1", "0.125")); Mass = parse(Float64, opt("mass", "0.5"))
tol  = parse(Float64, opt("tol", "1e-10")); grtol = parse(Float64, opt("gmres_rtol", "1e-12"))
maxit = parse(Int, opt("maxit", "30")); dohor = opt("horizon", "1") == "1"

m = SuperposedKerrSchildSpEC(SuperposedKerrSchild([Harmonic(Mass, 0.0)], [SVector(0.0, 0, 0)], [Inf]))
mesh = make_one_hole_ball_mortar_mesh(Float64, R1, Inf, Mt; L, A, M_f, M_h, M_i, M_s,
                                      inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
@printf("harmonic single hole M=%.3f R1=%.4f | p=%d M=%d M_h=%d L=%.3f A=%.3f M_f=%d M_i=%d M_s=%d | Ne=%d threads=%d\n",
        Mass, R1, p, Mt, M_h, L, A, M_f, M_i, M_s, mesh.Ne, Threads.nthreads())
flush(stdout)

t = @elapsed s = solve_xcts(m, mesh, p; mortar = true, horizon_bc = false, shift_bc = false,
                            init = :seed, linear = :matrix_free, globalization = :dogleg,
                            tol, maxit, gmres_rtol = grtol)
h = s.result.history
@printf("solve: converged=%s iters=%d ‖R‖ %.2e → %.2e (%s) ndofs/field=%d %.0fs maxrss=%.1fGB\n",
        s.result.converged, s.result.iters, h[1], h[end], join((@sprintf("%.1e", x) for x in h), " "),
        s.dof.ndofs, t, Sys.maxrss() / 2^30)
@printf("  rel L² vs free data: ψ %.3e  β %.3e  Q %.3e\n", s.relψ, s.relβ, s.relQ)
flush(stdout)

# Pointwise errors at the DOFs, by radius.
coords = dof_coords(s.dof, mesh, refel)
nd = s.dof.ndofs
edges = (R1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0, Inf)
emax = zeros(length(edges) - 1, 3)
for g in 1:nd
    x = coords[g]
    all(isfinite, x) || continue
    r = sqrt(x[1]^2 + x[2]^2 + x[3]^2)
    b = findlast(e -> e ≤ r, edges)
    (b === nothing || b ≥ length(edges)) && continue
    ex = XCTS._exact_fields(m, x)
    eψ = abs(s.U[g] - ex[1])
    eβ = sqrt(sum(abs2, (s.U[f * nd + g] - ex[f + 1]) for f in 1:3))
    eQ = abs(s.U[4nd + g] - ex[5])
    emax[b, 1] = max(emax[b, 1], eψ); emax[b, 2] = max(emax[b, 2], eβ); emax[b, 3] = max(emax[b, 3], eQ)
end
println("  max |error| at the DOFs by radius:   ψ          |β|        Q")
for b in 1:(length(edges) - 1)
    @printf("    r ∈ [%6.3f, %6.1f)          %.3e  %.3e  %.3e\n", edges[b], edges[b + 1], emax[b, :]...)
end
flush(stdout)

println("  constraints by radius (L²; solved | analytic data on the same mesh):")
for (lo, hi) in ((R1, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, Inf))
    cs = constraint_norms(m, mesh, refel; source = :solved, U = s.U, dof = s.dof, rmin = lo, rmax = hi)
    ca = constraint_norms(m, mesh, refel; source = :analytic, rmin = lo, rmax = hi)
    @printf("    r ∈ [%6.3f, %6.1f)  H %.3e  M %.3e | H %.3e  M %.3e\n", lo, hi, cs.L2_H, cs.L2_M, ca.L2_H, ca.L2_M)
end
flush(stdout)
t = @elapsed adm = adm_quantities(m, s.U, s.dof, mesh, refel)
@printf("  M_ADM = %.12f  (free data: %.3f; %.0fs)\n", adm.M_ADM, Mass, t)
if dohor
    t = @elapsed q = horizon_quantities(m, s.U, s.dof, mesh, refel; origin = SVector(0.0, 0, 0),
                                        lmax = 12, r_guess = 1.1Mass, maxiters = 400)
    @printf("  horizon: success=%s  M_irr = %.12f  (Schwarzschild: %.3f; %.0fs)\n",
            q.success, q.irreducible_mass, Mass, t)
end
@printf("done: maxrss=%.1fGB\n", Sys.maxrss() / 2^30)
