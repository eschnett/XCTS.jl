# Matrix-free Newton–Krylov with the low-order (LOR) preconditioner. Gates:
#   * the hand-written bulk JVP / VJP equal the assembled Jacobian's action and its transpose to
#     machine precision, and satisfy the adjoint identity ⟨w,Jv⟩ = ⟨Jᵀw,v⟩;
#   * the sparse principal-part LOR is O(DOFs) (not (p+1)⁶) and makes matrix-free GMRES converge in
#     far fewer iterations than unpreconditioned;
#   * a full `linear=:matrix_free` solve reproduces the assembled `:lu` solution — conforming and
#     mortar, with line-search AND dogleg, and with the horizon-Robin + no-shear shift BCs.

using Test
using XCTS
using XCTS: SuperposedKerrSchild, solve_xcts, assemble_coupled_jacobian_tangent, CoupledFreeData,
            _bulk_jvp!, _bulk_vjp!, matfree_jvp_ad, matfree_gmres, _PrecOp, _exact_fields,
            assemble_loworder_jacobian, build_loworder_preconditioner,
            inverse_conformal_metric, conformal_metric, conformal_christoffel,
            conformal_ricci_scalar, mean_curvature
using HexMeshes: make_shell_mesh, make_one_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler, dof_coords,
                gauss_weights, gauss_jacobian_inv, precompute_gauss, ndofs, boundary_dofs, build_constraints,
                assemble_mass
using StaticArrays: SVector
using ForwardDiff, LinearAlgebra, SparseArrays, Random

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

_fdc(m) = x -> CoupledFreeData(inverse_conformal_metric(m, x), conformal_metric(m, x),
                conformal_christoffel(m, x), conformal_ricci_scalar(m, x), mean_curvature(m, x),
                ForwardDiff.gradient(y -> mean_curvature(m, y), SVector{3, Float64}(x)),
                conformal_time_derivative(m, x))

@testset "matrix-free JVP/VJP + LOR + solve" begin
    m = SuperposedKerrSchild([(mass = 1.0,)]); NF = 5

    @testset "bulk JVP/VJP vs assembled Jacobian" begin
        p = 2
        mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet)
        refel = ReferenceElement(Float64, p); qr = QuadratureRule(refel, p + 2)
        tq = TensorQuadrature(refel, qr, Val(3)); dof = DofHandler(mesh, p); nd = ndofs(dof)
        w = gauss_weights(mesh, tq); Ji = gauss_jacobian_inv(mesh, tq); P = precompute_gauss(mesh, tq, _fdc(m))
        X = dof_coords(dof, mesh, refel)
        U = zeros(NF * nd)                         # finite physical state (i⁰ → flat)
        for gi in 1:nd
            if all(isfinite, X[gi]); f = _exact_fields(m, X[gi]); for c in 1:NF; U[(c - 1) * nd + gi] = f[c]; end
            else U[gi] = 1.0; U[4nd + gi] = 1.0; end
        end
        J = assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P)
        Random.seed!(1); v = randn(NF * nd); x = randn(NF * nd)
        y = similar(v); _bulk_jvp!(y, U, v, dof, mesh, tq, w, Ji, P)
        yt = similar(x); _bulk_vjp!(yt, U, x, dof, mesh, tq, w, Ji, P)
        _progress("JVP/VJP consistency")
        @test norm(y - J * v) / norm(J * v) < 1e-11                        # forward = assembled J·v
        @test norm(yt - transpose(J) * x) / norm(transpose(J) * x) < 1e-11 # adjoint = Jᵀ·x
        @test abs(dot(x, J * v) - dot(yt, v)) / abs(dot(x, J * v)) < 1e-12 # adjoint identity
        # ForwardDiff-through-residual oracle agrees with the hand-written JVP
        yad = matfree_jvp_ad(u -> XCTS.assemble_coupled_residual(u, dof, mesh, tq, w, Ji, P), U, v)
        @test norm(y - yad) / norm(yad) < 1e-11
    end

    # The memory-lean pieces of the matrix-free solve must be what they replace, or the solve
    # changes with them: the dG cache refilled in place against a fresh one, the BC rows zeroed
    # in place and summed against `M − D·M + A`, the mortar reduction restricted to the free
    # DOFs first against restricting the reduced operator, all to the bit, and the quadrature
    # norm against the assembled consistent mass matrix to roundoff.
    @testset "memory-lean pieces = what they replace" begin
        p = 2
        mesh = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                              inner_bc = :dirichlet)
        refel = ReferenceElement(Float64, p); qr = QuadratureRule(refel, p + 2)
        tq = TensorQuadrature(refel, qr, Val(3)); dof = DofHandler(mesh, p); nd = ndofs(dof)
        w = gauss_weights(mesh, tq); Ji = gauss_jacobian_inv(mesh, tq); fd = _fdc(m)
        P = precompute_gauss(mesh, tq, fd)
        X = dof_coords(dof, mesh, refel)
        U = zeros(NF * nd)
        for gi in 1:nd
            if all(isfinite, X[gi]); f = _exact_fields(m, X[gi]); for c in 1:NF; U[(c - 1) * nd + gi] = f[c]; end
            else U[gi] = 1.0; U[4nd + gi] = 1.0; end
        end
        Random.seed!(3)
        U2 = U .* (1 .+ 1e-2 .* rand(NF * nd))
        _progress("dG cache in place, BC rows, restricted reduction, quadrature norm")
        dg = XCTS.precompute_dg(U, dof, mesh, tq, Ji, P)
        dgr = XCTS.precompute_dg(U2, dof, mesh, tq, Ji, P)
        XCTS.precompute_dg!(dgr, U, dof, mesh, tq, Ji, P)
        @test dgr == dg
        @test_throws DimensionMismatch XCTS.precompute_dg!(dg[1:1, :], U, dof, mesh, tq, Ji, P)

        M = assemble_loworder_jacobian(U, dof, mesh, refel, fd)
        n = size(M, 1)
        mask = zeros(n); mask[[(f - 1) * nd + g for f in (2, 5) for g in 1:nd if rand() < 0.2]] .= 1.0
        A = Diagonal(mask) * sprandn(n, n, 5 / n) + Diagonal(mask)
        ref = (M - Diagonal(mask) * M) + A
        new = XCTS._zero_rows!(copy(M), mask) + A
        @test findnz(new) == findnz(ref)

        C, indep = build_constraints(dof, mesh, refel)
        Ccpl = blockdiag(ntuple(_ -> C, NF)...)
        free = sort!(unique!(rand(1:size(Ccpl, 2), size(Ccpl, 2) - 100)))
        Cf = Ccpl[:, free]
        @test findnz(transpose(Cf) * M * Cf) == findnz((transpose(Ccpl) * M * Ccpl)[free, free])

        Mm = assemble_mass(dof, mesh, tq)
        for e in (randn(nd), U[1:nd])
            @test XCTS._mnorm2(e, dof, mesh, tq, w) ≈ dot(e, Mm * e) rtol = 1e-13
        end
    end

    @testset "LOR preconditioner: sparse + accelerates GMRES" begin
        p = 3
        mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet)
        refel = ReferenceElement(Float64, p); qr = QuadratureRule(refel, p + 2)
        tq = TensorQuadrature(refel, qr, Val(3)); dof = DofHandler(mesh, p); nd = ndofs(dof)
        w = gauss_weights(mesh, tq); Ji = gauss_jacobian_inv(mesh, tq); P = precompute_gauss(mesh, tq, _fdc(m))
        X = dof_coords(dof, mesh, refel)
        U = zeros(NF * nd)
        for gi in 1:nd
            if all(isfinite, X[gi]); f = _exact_fields(m, X[gi]); for c in 1:NF; U[(c - 1) * nd + gi] = f[c]; end
            else U[gi] = 1.0; U[4nd + gi] = 1.0; end
        end
        J = assemble_coupled_jacobian_tangent(U, dof, mesh, tq, w, Ji, P)
        Mlo = assemble_loworder_jacobian(U, dof, mesh, refel, _fdc(m))
        _progress("LOR sparsity + GMRES acceleration")
        @test nnz(Mlo) < 100 * NF * nd                                    # O(DOFs), not (p+1)⁶
        # The in-place assembly (pattern first, values added by column owner) against the
        # sub-cells' own matrices summed as triplets in the sub-cells' order: bit for bit, and
        # with the full coupling too. Guards a pattern that misses an entry (a value added at
        # the wrong row), a column added twice or by two threads, and a lost sub-cell.
        for full in (false, true)
            Xn = XCTS.node_coords(mesh, refel); nsub = p^3
            Kb = Array{Float64, 3}(undef, 8NF, 8NF, nsub); Gb = Vector{NTuple{8, Int}}(undef, nsub)
            Ii = Int[]; Jj = Int[]; Vv = Float64[]
            for e in 1:mesh.Ne
                XCTS._lor_element!(Kb, Gb, 0, e, U, dof, Xn, _fdc(m), full)
                for sc in 1:nsub, ft in 1:NF, a in 1:8, fs in 1:NF, b in 1:8
                    Gb[sc][1] == 0 && continue
                    val = Kb[(ft - 1) * 8 + a, (fs - 1) * 8 + b, sc]
                    val == 0.0 && continue
                    push!(Ii, (ft - 1) * nd + Gb[sc][a]); push!(Jj, (fs - 1) * nd + Gb[sc][b]); push!(Vv, val)
                end
            end
            Mref = sparse(Ii, Jj, Vv, NF * nd, NF * nd)
            @test (full ? assemble_loworder_jacobian(U, dof, mesh, refel, _fdc(m); full = true) : Mlo) == Mref
        end
        bd = union(boundary_dofs(dof, mesh; tags = (Int8(2),)), boundary_dofs(dof, mesh; tags = (Int8(1),)))
        dirset = Set{Int}(); for g in bd, f in 1:NF; push!(dirset, (f - 1) * nd + g); end
        free = setdiff(1:NF * nd, dirset); Jff = J[free, free]; b = randn(length(free))
        prec = build_loworder_preconditioner(U, dof, mesh, refel, _fdc(m); free = free)
        _, su = matfree_gmres((y, u) -> mul!(y, Jff, u), b, length(free); rtol = 1e-8, itmax = 5000)
        xp, sp = matfree_gmres((y, u) -> mul!(y, Jff, u), b, length(free); N = prec, rtol = 1e-8, itmax = 5000, memory = 300)
        @test sp.niter < su.niter ÷ 2                                    # LOR at least halves iterations
        @test norm(xp - (Jff \ b)) / norm(Jff \ b) < 1e-6                # correct solution
        # Scaled to unit diagonal (a relative drop threshold): still a preconditioner of the
        # same operator — guards a wrong S·(ILU)⁻¹·S apply.
        precs = build_loworder_preconditioner(U, dof, mesh, refel, _fdc(m); free = free, τ = 1e-3, scale = true)
        xs, ss = matfree_gmres((y, u) -> mul!(y, Jff, u), b, length(free); N = precs, rtol = 1e-8, itmax = 5000, memory = 300)
        @test ss.niter < su.niter ÷ 2
        @test norm(xs - (Jff \ b)) / norm(Jff \ b) < 1e-6
        # Algebraic multigrid on the same operator, one hierarchy per field, one and two
        # V-cycles: a preconditioner of the same operator (guards a hierarchy applied to the
        # wrong field's range, the couplings to earlier fields with the wrong sign, a second
        # cycle that restarts from zero).
        for cycles in (1, 2)
            pa = build_loworder_preconditioner(U, dof, mesh, refel, _fdc(m); free = free, precond = :amg,
                                               amg_cycles = cycles)
            xa, sa = matfree_gmres((y, u) -> mul!(y, Jff, u), b, length(free); N = pa, rtol = 1e-8, itmax = 5000,
                                   memory = 300)
            @test sa.niter < su.niter ÷ 2
            @test norm(xa - (Jff \ b)) / norm(Jff \ b) < 1e-6
        end
        # The field blocks: each field's free DOFs are one range, in field order, and the
        # hierarchy's nonzeros are of the order of the operator's.
        Mff = Mlo[free, free]
        fr = [searchsortedfirst(free, (f - 1) * nd + 1):searchsortedlast(free, f * nd) for f in 1:NF]
        Pa = XCTS._amg_preconditioner(Mff, fr)
        @test Pa.ranges == fr
        @test XCTS._amg_nnz(Pa) < 2 * nnz(Mff)
    end

    # A matrix-free solve must reproduce the assembled :lu solution (line-search & dogleg).
    # `mf` are options of the matrix-free solves only (the preconditioner).
    function _check_solve(mesh; globs = (:linesearch, :dogleg), mf = (;), kw...)
        p = 2
        ref = solve_xcts(m, mesh, p; linear = :lu, init = :seed, tol = 1e-10, maxit = 40, kw...)
        for glob in globs
            s = solve_xcts(m, mesh, p; linear = :matrix_free, globalization = glob,
                           init = :seed, tol = 1e-10, maxit = 40, mf..., kw...)
            @test norm(s.U - ref.U) / norm(ref.U) < 1e-7
        end
        return ref
    end

    @testset "matrix-free solve = :lu solution (conforming, no BC)" begin
        _progress("conforming shell solve")
        _check_solve(make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet))
    end

    # The quick tier keeps one mortar solve (fixed lapse) and the conforming one.
    @tier :gate @testset "matrix-free solve = :lu solution (mortar, no BC)" begin
        _progress("mortar one-hole solve")
        mesh = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                              inner_bc = :dirichlet)
        refel = ReferenceElement(Float64, 2); dof = DofHandler(mesh, 2)
        C, indep = build_constraints(dof, mesh, refel)
        _check_solve(mesh; C = C, indep = indep)
    end

    # The fixed lapse's reduced rows (independent DOFs only) and their matrix-free applies
    # must give the same root as the assembled reduced Jacobian.
    @testset "matrix-free solve = :lu solution (mortar, fixed lapse)" begin
        _progress("mortar one-hole solve, fixed lapse")
        mesh = make_one_hole_ball_mortar_mesh(Float64, 1.5, Inf, 4; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                              inner_bc = :dirichlet)
        refel = ReferenceElement(Float64, 2); dof = DofHandler(mesh, 2)
        C, indep = build_constraints(dof, mesh, refel)
        ref = _check_solve(mesh; C = C, indep = indep, lapse = :fixed)
        # The AMG preconditioner on the reduced LOR operator, whose Q block is the fixed
        # lapse's nodal rows (no strong connections: one level, the sparse LU), coupled to ψ
        # below the diagonal: the same root. Guards the mortar reduction, the free-index
        # blocks and the block Gauss–Seidel order.
        _progress("mortar one-hole solve, fixed lapse, AMG")
        s = solve_xcts(m, mesh, 2; linear = :matrix_free, globalization = :dogleg, init = :seed, tol = 1e-10,
                       maxit = 40, C = C, indep = indep, lapse = :fixed, precond = :amg)
        # Newton stops at the fixed lapse's residual floor (1.5e-8, with ILU as well), not at
        # `tol`; the root is the assembled one's.
        @test s.result.history[end] < 1e-7
        @test norm(s.U - ref.U) / norm(ref.U) < 1e-7
        # AMG preconditions the matrix-free path only.
        @test_throws ArgumentError solve_xcts(m, mesh, 2; linear = :lu, C = C, indep = indep, precond = :amg)
    end

    @tier :gate @testset "matrix-free solve = :lu solution (horizon Robin + shift BC)" begin
        _progress("shell AH + shift solve")
        _check_solve(make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :excision);
                     horizon_bc = true, shift_bc = true)
    end

    # The AMG preconditioner with the BC rows `bc_modify` adds: the Robin rows on ψ, which
    # couple it to β and Q (above the diagonal, dropped by the block sweep), and the shift
    # constraint replacing the excision's β rows (unsymmetric rows inside a field block).
    @tier :gate @testset "matrix-free solve with AMG = :lu solution (horizon Robin + shift BC)" begin
        _progress("shell AH + shift solve, AMG")
        _check_solve(make_shell_mesh(Float64, 2.0, Inf, 2; M_r = 2, inner_bc = :excision);
                     globs = (:dogleg,), mf = (; precond = :amg), horizon_bc = true, shift_bc = true)
    end
end
