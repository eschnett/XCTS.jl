# DECISIVE mesh-quality diagnostic: can make_two_ball_mesh reach machine precision?
# Solve the LINEAR Laplace Δu=0 with the manufactured "binary monopole"
# u = 1/|x−p₁| + 1/|x−p₂| (singularities at the excised ball centres ⇒ analytic on
# the domain), p-refining on a FIXED mesh. A geometry-exact, good-quality mesh ⇒
# spectral convergence to ~1e-12 (like the pure shell mesh's 1.4e-15). A plateau at
# ~1e-3 would mean the two-ball mesh is accuracy-capped (a Gridap-like ceiling),
# which would explain why the nonlinear binary can't reach 1e-10 regardless of solver.
# This is a fast, well-conditioned Cholesky solve (single field, identity coef).
#
# Run: julia -t N --project=. two_ball_linear_conv.jl

using HexCGSEM
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                assemble_stiffness, dof_coords, boundary_dofs, solve_dirichlet
using HexMeshes: make_two_ball_mesh
using Printf

function two_ball_linf(mesh, p, d)
    a = d / 2
    uex(x) = 1 / hypot(x[1] - a, x[2], x[3]) + 1 / hypot(x[1] + a, x[2], x[3])
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    qr = QuadratureRule(refel, 2p)
    tq = TensorQuadrature(refel, qr, Val(3))
    K = assemble_stiffness(dof, mesh, tq)
    Xg = dof_coords(dof, mesh, refel)
    b = zeros(dof.ndofs)
    dvals = Dict(g => (isfinite(Xg[g][1]) ? uex(Xg[g]) : 0.0) for g in boundary_dofs(dof, mesh))
    u = solve_dirichlet(K, b, dvals, dof.ndofs)
    return maximum(abs(u[g] - uex(Xg[g])) for g in eachindex(u) if isfinite(Xg[g][1]))
end

d = 10.0
@printf("two-ball LINEAR Laplace mesh-quality test, d=%.1f, compactified (i⁰)\n\n", d)
flush(stdout)
# warm-up
two_ball_linf(make_two_ball_mesh(Float64, 1.0, Inf, d, 2; M_h = 2, M_b = 2, M_i = 2, M_s = 2), 2, d)
for (Mc, Mh) in ((2, 2), (4, 3))
    mesh = make_two_ball_mesh(Float64, 1.0, Inf, d, Mc; M_h = Mh, M_b = Mh, M_i = Mh, M_s = Mc)
    dh = DofHandler(mesh, 2)
    @printf("--- Mc=%d Mh=%d  Ne=%d ---\n", Mc, Mh, mesh.Ne)
    flush(stdout)
    for p in 2:2:8
        e = two_ball_linf(mesh, p, d)
        @printf("  p=%d  ndofs=%d  Linf=%.3e\n", p, DofHandler(mesh, p).ndofs, e)
        flush(stdout)
    end
end
@printf("=== TWO-BALL LINEAR DONE ===\n")
flush(stdout)
