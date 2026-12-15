# Solution files (`save_solution` / `load_solution`, CODE.md "Solution files"). Gates:
#   * the file gives back the solution to the bit: U, the DOF numbering, every array of the
#     mortar mesh (the patch maps rebuilt from their parameters) and the free data, so that
#     `solved_spacetime` from the file is the writer's;
#   * the reader refuses what it cannot vouch for: another format, another format version,
#     and free data that no longer give the check points' values.

using Test
using XCTS
using HexMeshes: make_two_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement, DofHandler
using HDF5: h5open, attributes, delete_attribute
using StaticArrays: SVector
using Random

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

# Guards a file that reads back as something else than was written: a field of the mesh, the
# numbering or the free data lost or reordered on the way through HDF5.
@testset "a solution file gives back the solution to the bit" begin
    _progress("save_solution / load_solution on the two-hole mortar mesh")
    d = 4.0; R1 = 0.5; p = 2
    mesh = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 2; M_f = 2, M_h = 1, M_i = 1,
                                          M_s = 1, inner_bc = :dirichlet)
    dof = DofHandler(mesh, p)
    Random.seed!(5)
    U = 1 .+ 1e-2 .* rand(5 * dof.ndofs)
    # Two holes that differ in every parameter, so that a swap shows.
    fd = (; masses = [0.5, 0.3], spins = [0.0, 0.2], widths = [4.0, 3.0],
          centers = [SVector(d / 2, 0, 0), SVector(-d / 2, 0, 0)],
          velocities = [SVector(0.0, 0.1, 0), SVector(0.05, -0.1, 0)])
    m = harmonic_holes_free_data(fd.masses, fd.spins, fd.centers, fd.velocities, fd.widths)
    path = joinpath(mktempdir(), "sol.h5")
    save_solution(path; mesh, p, U, dof, fd..., R1, d, options = Dict("p" => "2", "d" => "4"))
    @test isfile(path) && !isfile(path * ".tmp")

    s = load_solution(path)
    @test s.p == p && s.U == U && s.R1 == R1 && s.d == d
    @test s.dof.local2global == dof.local2global && s.dof.ndofs == dof.ndofs
    @test typeof(s.mesh) == typeof(mesh)
    for f in fieldnames(typeof(mesh))
        a, b = getfield(s.mesh, f), getfield(mesh, f)
        @test f === :conn ? all(getfield(a, g) == getfield(b, g) for g in fieldnames(typeof(a))) :
              f === :mortar ? a.rowptr == b.rowptr && a.segments == b.segments : isequal(a, b)
    end
    @test s.masses == fd.masses && s.spins == fd.spins && s.widths == fd.widths
    @test s.centers == fd.centers && s.velocities == fd.velocities
    @test isnan(s.Mass) && isnan(s.ell)                   # the holes differ
    @test s.opts == Dict("p" => "2", "d" => "4")
    refel = ReferenceElement(Float64, p)
    for x in (SVector(d / 2 + 0.7, 0.1, -0.2), SVector(-0.3, 1.1, 0.4), SVector(30.0, -4.0, 9.0))
        @test solved_spacetime(s.m, s.U, s.dof, s.mesh, s.refel, x) ==
              solved_spacetime(m, U, dof, mesh, refel, x)
    end
end

# Guards a reader that returns other data from the same file without saying so: the free data,
# the mesh maps and the interpolation are code, which a later version may change.
@testset "load_solution refuses what it cannot vouch for" begin
    _progress("load_solution's refusals")
    mesh = make_two_hole_ball_mortar_mesh(Float64, 0.5, Inf, 4.0, 2; M_f = 2, M_h = 1, M_i = 1,
                                          M_s = 1, inner_bc = :dirichlet)
    dof = DofHandler(mesh, 2)
    U = ones(5 * dof.ndofs)
    dir = mktempdir()
    args = (; mesh, p = 2, U, dof, masses = [0.5, 0.5], spins = [0.0, 0.0],
            centers = [SVector(2.0, 0, 0), SVector(-2.0, 0, 0)],
            velocities = [SVector(0.0, 0, 0), SVector(0.0, 0, 0)], widths = [4.0, 4.0], R1 = 0.5)
    good = joinpath(dir, "good.h5")
    save_solution(good; args...)
    s = load_solution(good)
    @test s.Mass == 0.5 && s.ell == 4.0
    # A changed mass: the check points' values no longer follow from the file.
    bad = joinpath(dir, "mass.h5"); cp(good, bad)
    h5open(bad, "r+") do f
        f["free_data/masses"][1:1] = [0.6]
    end
    @test_throws ErrorException load_solution(bad)
    @test load_solution(bad; check = false).masses == [0.6, 0.5]
    # Another format version, and a file that is not a solution.
    vers = joinpath(dir, "vers.h5"); cp(good, vers)
    h5open(vers, "r+") do f
        delete_attribute(f, "format_version")
        attributes(f)["format_version"] = 99
    end
    @test_throws ArgumentError load_solution(vers)
    other = joinpath(dir, "other.h5")
    h5open(f -> (f["x"] = [1.0]), other, "w")
    @test_throws ArgumentError load_solution(other)
    @test_throws ArgumentError save_solution(joinpath(dir, "x.h5"); args..., spins = [0.0])
end
