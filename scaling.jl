# M5 threading scaling study: time the dominant threaded kernels of the XCTS solver
# (the nested-AD free-data precompute and the full single-BH Hamiltonian solve) at
# the Julia thread count this process was launched with. Run at -t 1, 8, 64 to get
# the speedup. The free-data precompute (conformal Ricci R̃ etc.) is compute-bound
# and threaded, so it should scale well; the sparse Cholesky tail does not, so the
# full-solve speedup is Amdahl-limited.

using XCTS, HexMeshes, HexCGSEM, StaticArrays, Printf
using LinearAlgebra: BLAS

nt = Threads.nthreads()
BLAS.set_num_threads(1)                          # avoid Julia×BLAS oversubscription in threaded loops
m = SuperposedKerrSchild([(mass = 1.0, spin = 0.0)])
R1, Mang, Mr, p = 1.5, 3, 4, 6

# free-data field used to isolate the threaded nested-AD precompute cost
gfun(x) = SVector(conformal_ricci_scalar(m, x), mean_curvature(m, x), conformal_AA(m, x))

# warm-up: compile the solve path and the precompute path at tiny size
let mw = make_compactified_shell_mesh(Float64, R1, 2; M_r = 2)
    solve_hamiltonian(m, mw, 2)
    rw = ReferenceElement(Float64, 2); qw = QuadratureRule(rw, 4); tw = TensorQuadrature(rw, qw, Val(3))
    precompute_gauss(mw, tw, gfun)
end

mesh = make_compactified_shell_mesh(Float64, R1, Mang; M_r = Mr)
refel = ReferenceElement(Float64, p); qr = QuadratureRule(refel, p + 2)
tq = TensorQuadrature(refel, qr, Val(3)); dof = DofHandler(mesh, p)

tprecomp = @elapsed P = precompute_gauss(mesh, tq, gfun)
tsolve = @elapsed sol = solve_hamiltonian(m, mesh, p)
@printf("RESULT threads=%2d  Ne=%d  ndofs=%d  |  precompute(free-data)=%7.2fs  |  full_solve=%7.2fs  |  relL2=%.3e\n",
        nt, mesh.Ne, dof.ndofs, tprecomp, tsolve, sol.relL2)
flush(stdout)
