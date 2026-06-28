# Rigorous (floor-free) EXACT constraint violation of the superposed free data vs
# per-hole mass M, on the binary mortar mesh — the "before" the solve removes.
# Uses the analytic point methods (no nodal-differentiation diagnostic floor), so it
# is the true free-data Einstein-constraint violation. Runnable on a laptop (no solve).
using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement
using StaticArrays: SVector
using Printf

d, R1 = 1.5, 0.5
p = get(ENV, "P", "2") |> x -> parse(Int, x)
mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 2,
                                      inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
mk(M) = SuperposedKerrSchild([(mass = M, position = ( d/2, 0.0, 0.0), width = Inf),
                              (mass = M, position = (-d/2, 0.0, 0.0), width = Inf)])

@printf("EXACT free-data constraint violation vs M  (binary mortar mesh, d=%.2f R1=%.2f, p=%d, Ne=%d)\n", d, R1, p, mesh.Ne)
@printf("%-7s | %-26s | %-26s\n", "M", "full domain", "near-binary window r≤3")
@printf("%-7s | %10s %10s %9s | %10s %10s %9s\n", "", "L2_H", "Linf_H", "L2_|M|", "L2_H", "Linf_H", "L2_|M|")
for M in (0.10, 0.15, 0.20, 0.275, 0.35, 0.50)
    m = mk(M)
    cf = constraint_norms_exact(m, mesh, refel)
    cw = constraint_norms_exact(m, mesh, refel; rmax = 3.0)
    @printf("%-7.3f | %10.3e %10.3e %9.3e | %10.3e %10.3e %9.3e\n",
            M, cf.L2_H, cf.Linf_H, cf.L2_M, cw.L2_H, cw.Linf_H, cw.L2_M)
end
println("DONE")
