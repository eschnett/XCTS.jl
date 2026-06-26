# M5 breakdown: separate the THREADED kernel (variable-coefficient stiffness
# assembly) from the SERIAL tail (sparse Cholesky factor+solve) at the launched
# thread count, to attribute the full-solve plateau.

using XCTS, HexMeshes, HexCGSEM, StaticArrays, Printf
using LinearAlgebra: BLAS

nt = Threads.nthreads(); BLAS.set_num_threads(1)
m = SuperposedKerrSchild([(mass = 1.0, spin = 0.0)])
R1, Mang, Mr, p = 1.5, 3, 4, 6
coef(x) = inverse_conformal_metric(m, x)

let mw = make_compactified_shell_mesh(Float64, R1, 2; M_r = 2)
    rw = ReferenceElement(Float64, 2); qw = QuadratureRule(rw, 4); tw = TensorQuadrature(rw, qw, Val(3))
    dw = DofHandler(mw, 2); Kw = assemble_stiffness(dw, mw, tw; coef = coef)
    solve_dirichlet(Kw, zeros(dw.ndofs), Dict(d => 0.0 for d in boundary_dofs(dw, mw)), dw.ndofs)
end

mesh = make_compactified_shell_mesh(Float64, R1, Mang; M_r = Mr)
refel = ReferenceElement(Float64, p); qr = QuadratureRule(refel, p + 2)
tq = TensorQuadrature(refel, qr, Val(3)); dof = DofHandler(mesh, p)

BLAS.set_num_threads(1)
tasm = @elapsed K = assemble_stiffness(dof, mesh, tq; coef = coef)
bd = boundary_dofs(dof, mesh)
dvec = Dict(d => 0.0 for d in bd)
tchol1 = @elapsed solve_dirichlet(K, zeros(dof.ndofs), dvec, dof.ndofs)   # CHOLMOD, BLAS=1
BLAS.set_num_threads(nt)
tcholN = @elapsed solve_dirichlet(K, zeros(dof.ndofs), dvec, dof.ndofs)   # CHOLMOD, BLAS=nt
@printf("BREAK threads=%2d  ndofs=%d  |  asm=%6.2fs  |  chol(BLAS=1)=%6.2fs  |  chol(BLAS=%d)=%6.2fs\n",
        nt, dof.ndofs, tasm, tchol1, nt, tcholN)
flush(stdout)
