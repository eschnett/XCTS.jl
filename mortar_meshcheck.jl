# Mortar two-ball mesh DOF-count probe + sanity checks (run before committing cluster
# time). For each (M_near, M_f, p) it reports Ne, ndofs/field, n_indep/field, the
# reduced coupled size 5·n_indep and the full 5·ndofs, asserts nestedness, and verifies
# the campaign INVARIANT that no excision (tag 2) or i⁰ (tag 1) boundary DOF is a mortar
# slave (else solve_xcts would try to pin an eliminated DOF).
#
# Run:  julia -t1 --project=. mortar_meshcheck.jl

using HexMeshes: make_two_hole_ball_mortar_mesh, is_conforming, assert_nested_mortar
using HexCGSEM: DofHandler, ReferenceElement, build_constraints, boundary_dofs
using Printf

d  = 1.5
R1 = 0.5
println("mortar two-ball mesh probe: d=$d, R1=$R1 (M=½ horizon r₊=1.0), compactified i⁰\n")
@printf("%-4s %-4s %-3s | %-6s %-9s %-9s %-11s %-11s | %s\n",
        "M", "M_f", "p", "Ne", "ndofs/f", "indep/f", "reduced(5×)", "full(5×)", "bdry-indep?")

for (Mn, Mf) in ((4, 2), (6, 2))
    mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, Mn;
                                          M_f = Mf, M_h = 2, M_i = 2, M_s = 2,
                                          inner_bc = :dirichlet, outer_bc = :dirichlet)
    assert_nested_mortar(mesh)
    for p in (2, 4, 6)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        C, indep = build_constraints(dof, mesh, refel)
        nind = length(indep)
        S = Set(indep)
        bdry = boundary_dofs(dof, mesh; tags = (Int8(1), Int8(2)))
        ok = all(g -> g in S, bdry)
        @printf("%-4d %-4d %-3d | %-6d %-9d %-9d %-11d %-11d | %s\n",
                Mn, Mf, p, mesh.Ne, dof.ndofs, nind, 5 * nind, 5 * dof.ndofs, ok ? "yes" : "NO ❌")
    end
    println()
end
println("MESHCHECK DONE")
