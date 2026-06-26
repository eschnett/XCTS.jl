# Quantify grid-leaning options for the mortar two-ball mesh: how Ne, reduced coupled
# DOFs (at p=4), and mesh quality change when we shrink the big-cube half-side A
# (cuts the smooth-region tangential count N) and the shell radial count M_s. Near-hole
# M=4 and far-field M_f=2 (the mortar minimum) are held fixed.

using HexMeshes: make_two_hole_ball_mortar_mesh, mesh_quality, assert_nested_mortar
using HexCGSEM: DofHandler, ReferenceElement, build_constraints
using Printf

d = 1.5; R1 = 0.5; p = 4
configs = [(:current, nothing, 2), (:A2_25, 2.25, 2), (:A2_25_Ms1, 2.25, 1), (:A2_25_Mi_def, 2.25, 2)]
@printf("%-14s %-7s %-4s | %-6s %-9s %-11s | %-10s %-7s\n",
        "config", "A", "M_s", "Ne", "indep/f", "reduced(5×)", "minScaledJ", "maxAR")
for (name, A, Ms) in configs
    mesh = A === nothing ?
        make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 4; M_f = 2, M_h = 1, M_i = 1, M_s = Ms,
                                       inner_bc = :dirichlet, outer_bc = :dirichlet) :
        make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 4; A = A, M_f = 2, M_h = 1, M_i = 1, M_s = Ms,
                                       inner_bc = :dirichlet, outer_bc = :dirichlet)
    assert_nested_mortar(mesh)
    q = mesh_quality(mesh)
    dof = DofHandler(mesh, p)
    _, indep = build_constraints(dof, mesh, ReferenceElement(Float64, p))
    @printf("%-14s %-7s %-4d | %-6d %-9d %-11d | %-10.3f %-7.1f\n",
            String(name), A === nothing ? "2d=3.0" : string(A), Ms,
            mesh.Ne, length(indep), 5 * length(indep), q.min_scaled_jacobian, q.max_aspect_ratio)
end
println("GRID PROBE DONE")
