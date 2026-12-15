# A solution as a file that does not depend on Julia's version or on XCTS's types:
# HDF5, with the mesh, the DOF numbering and the solved fields stored explicitly as
# arrays, and the free data as the parameters of the analytic metric they are
# (`CODE.md`, "Solution files").

using HDF5: HDF5, h5open, attributes, read_attribute
using HexMeshes: Mesh, MeshConnectivity, MortarTable, MortarSegment, PatchDesc, PatchKind,
                 PatchCubic, PatchWedge, PatchInflation, PatchShell, PatchWarpedCubic,
                 PatchTrilinearHex, element_point_and_jac
using HexMeshes: Cubic, Wedge, Inflation, Shell, WarpedCubic, BilinearQuad, TrilinearHex
using HexCGSEM: ReferenceElement, DofHandler
using StaticArrays: SVector

const SOLUTION_FORMAT = "XCTS solution"
const SOLUTION_FORMAT_VERSION = 1
const _NPARAMS = 24          # the longest patch parameter list (a trilinear hex's corners)

"""
    harmonic_holes_free_data(masses, spins, centers, velocities, widths)

The free data of `examples/harmonic_holes.jl`: harmonic Kerr holes
(`SpacetimeMetrics.Harmonic(mass, spin)`), each boosted to its velocity (by `−v`, since
`boost` boosts the frame) and translated to its center, superposed with attenuation
widths `widths` (`SuperposedKerrSchild`), with the direct mean curvature
(`SuperposedKerrSchildSpEC`). A solution file stores these parameters and its reader
rebuilds the metric through this function, so it is the one place the recipe is written.
"""
function harmonic_holes_free_data(masses, spins, centers, velocities, widths)
    comps = map(masses, spins, centers, velocities) do M, a, c, v
        h = Harmonic(Float64(M), Float64(a))
        any(!iszero, v) && (h = boost(h, -SVector{3, Float64}(v)))
        return iszero(c) ? h : translate(h, SVector(0.0, c[1], c[2], c[3]))
    end
    cs = [SVector{3, Float64}(c) for c in centers]
    vs = [SVector{3, Float64}(v) for v in velocities]
    return SuperposedKerrSchildSpEC(SuperposedKerrSchild(comps, cs, collect(Float64, widths);
                                                         velocities = vs))
end

# ----- the patch table ------------------------------------------------------------

# A patch as (kind, dims, dir, params): `params` is the kind's numbers in the order of
# its struct's fields (`CODE.md`, "Solution files", lists them), padded with zeros.
function _patch_row(pd::PatchDesc{3, Float64})
    k = pd.kind
    pad(v) = vcat(Float64.(v), zeros(_NPARAMS - length(v)))
    if k === Cubic
        c = pd.cubic
        return (c.dims, Int8(0), pad([c.x_lo..., c.x_hi...]))
    elseif k === Wedge || k === Shell
        s = k === Wedge ? pd.wedge : pd.shell
        return (s.dims, s.dir, pad([s.a_lo, s.a_hi, s.b_lo, s.b_hi, s.c_lo, s.c_hi, s.R1, s.R2]))
    elseif k === Inflation
        s = pd.inflation
        return (s.dims, s.dir, pad([s.a_lo, s.a_hi, s.b_lo, s.b_hi, s.c_lo, s.c_hi, s.L, s.R1,
                                    s.center...]))
    elseif k === WarpedCubic
        w = pd.warped_cubic
        wk = w.warp_kind === :diagonal ? 0.0 : w.warp_kind === :coupled ? 1.0 :
             throw(ArgumentError("save_solution: unknown warp kind $(w.warp_kind)"))
        return (w.dims, Int8(0), pad([w.x_lo..., w.x_hi..., w.amplitude, wk]))
    elseif k === TrilinearHex
        h = pd.trilinear_hex
        return (h.dims, Int8(0), pad(collect(Iterators.flatten(h.corners))))
    end
    throw(ArgumentError("save_solution: a 3D mesh has no patch of kind $k"))
end

function _patch_desc(kind::Integer, dims::NTuple{3, Int}, dir::Int8, q::AbstractVector{Float64})
    k = PatchKind(kind)
    t3(i) = (q[i], q[i + 1], q[i + 2])
    if k === Cubic
        return PatchDesc(PatchCubic{3, Float64}(dims, t3(1), t3(4)))
    elseif k === Wedge
        return PatchDesc(PatchWedge{3, Float64}(dims, dir, q[1:8]...))
    elseif k === Shell
        return PatchDesc(PatchShell{3, Float64}(dims, dir, q[1:8]...))
    elseif k === Inflation
        return PatchDesc(PatchInflation{3, Float64}(dims, dir, q[1:8]..., t3(9)))
    elseif k === WarpedCubic
        return PatchDesc(PatchWarpedCubic{3, Float64}(dims, t3(1), t3(4), q[7],
                                                       q[8] == 0 ? :diagonal : :coupled))
    elseif k === TrilinearHex
        return PatchDesc(PatchTrilinearHex{3, Float64}(dims, ntuple(i -> t3(3i - 2), 8)))
    end
    throw(ArgumentError("load_solution: a 3D mesh has no patch of kind $k"))
end

# ----- writing ----------------------------------------------------------------------

function _write_mesh(g, mesh::Mesh{3, Float64})
    attributes(g)["Ne"] = mesh.Ne
    g["vertex_coords"] = mesh.vertex_coords
    g["vertex_idx"] = mesh.vertex_idx
    g["neighbour"] = mesh.conn.neighbour
    g["neighbour_face"] = mesh.conn.neighbour_face
    g["orientation"] = mesh.conn.orientation
    g["bdry"] = mesh.conn.bdry
    g["patch_id"] = mesh.patch_id
    g["patch_idx"] = mesh.patch_idx
    g["patch_element_offset"] = mesh.patch_element_offset
    rows = map(_patch_row, mesh.patch_desc)
    np = length(rows)
    g["patches/kind"] = Int8[Int8(pd.kind) for pd in mesh.patch_desc]
    g["patches/dims"] = [rows[j][1][i] for i in 1:3, j in 1:np]
    g["patches/dir"] = Int8[r[2] for r in rows]
    g["patches/params"] = reduce(hcat, [r[3] for r in rows]; init = zeros(_NPARAMS, 0))
    sg = mesh.mortar.segments
    ns = length(sg)
    g["mortar/rowptr"] = mesh.mortar.rowptr
    g["mortar/nbr_elem"] = Int32[s.nbr_elem for s in sg]
    g["mortar/nbr_face"] = Int8[s.nbr_face for s in sg]
    g["mortar/orientation"] = Int8[s.orientation for s in sg]
    for f in (:a_lo, :a_hi, :den_a, :b_lo, :b_hi, :den_b)
        g["mortar/$f"] = Int32[getfield(sg[j], f)[i] for i in 1:2, j in 1:ns]
    end
    return nothing
end

"""
    save_solution(path; mesh, p, U, dof, masses, spins, centers, velocities, widths,
                  R1, d = NaN, options = Dict(), npoints = 32)

Write a solution of `examples/harmonic_holes.jl` to `path` as HDF5 (`CODE.md`, "Solution
files", has the layout): the fields `U` (`solve_xcts`'s, field-major `[ψ; β¹; β²; β³;
Q]`) with the DOF numbering `dof.local2global` and the GLL nodes of degree `p`, the mesh
(every array of the `HexMeshes.Mesh`, the patch maps as their parameters), the free
data's parameters (see [`harmonic_holes_free_data`](@ref)), `R1`, `d`, the run's
`options` as strings, and `npoints` check points: `solved_spacetime` (α, β, γ, K) at
points spread over the elements, which [`load_solution`](@ref) evaluates again.

The file is written as `path * ".tmp"` and renamed, so a job killed while writing leaves
the previous file whole.
"""
function save_solution(path::AbstractString; mesh::Mesh{3, Float64}, p::Integer,
                       U::AbstractVector{Float64}, dof::DofHandler{3}, masses, spins,
                       centers, velocities, widths, R1::Real, d::Real = NaN,
                       options = Dict{String, String}(), npoints::Integer = 32)
    nh = length(masses)
    length(spins) == length(centers) == length(velocities) == length(widths) == nh ||
        throw(ArgumentError("save_solution: masses, spins, centers, velocities and widths " *
                            "must have one entry per hole"))
    dof.p == p && length(U) == 5 * dof.ndofs ||
        throw(ArgumentError("save_solution: U ($(length(U))) and dof (p = $(dof.p), " *
                            "$(dof.ndofs) DOFs) are not five fields at p = $p"))
    m = harmonic_holes_free_data(masses, spins, centers, velocities, widths)
    refel = ReferenceElement(Float64, p)
    chk = _check_points(m, U, dof, mesh, refel, npoints)
    tmp = path * ".tmp"
    h5open(tmp, "w") do f
        a = attributes(f)
        a["format"] = SOLUTION_FORMAT
        a["format_version"] = SOLUTION_FORMAT_VERSION
        a["xcts_version"] = string(pkgversion(@__MODULE__))
        a["julia_version"] = string(VERSION)
        a["created"] = Libc.strftime("%Y-%m-%dT%H:%M:%S", time())
        f["solution/U"] = reshape(U, dof.ndofs, 5)
        attributes(f["solution/U"])["fields"] = ["psi", "beta^x", "beta^y", "beta^z", "Q"]
        f["solution/local2global"] = Int32.(dof.local2global)
        f["solution/nodes"] = collect(Float64, refel.nodes)
        sa = attributes(f["solution"])
        sa["p"] = Int(p)
        sa["ndofs"] = dof.ndofs
        _write_mesh(HDF5.create_group(f, "mesh"), mesh)
        f["free_data/masses"] = collect(Float64, masses)
        f["free_data/spins"] = collect(Float64, spins)
        f["free_data/centers"] = Float64[c[i] for i in 1:3, c in centers]
        f["free_data/velocities"] = Float64[v[i] for i in 1:3, v in velocities]
        f["free_data/widths"] = collect(Float64, widths)
        attributes(f["free_data"])["kind"] = "harmonic_holes"
        ra = attributes(HDF5.create_group(f, "run"))
        ra["R1"] = Float64(R1)
        ra["d"] = Float64(d)
        ks = sort!([string(k) for k in keys(options)])
        f["run/option_keys"] = isempty(ks) ? [""] : ks
        f["run/option_values"] = isempty(ks) ? [""] : [string(options[k]) for k in ks]
        for (k, v) in pairs(chk)
            f["checks/$k"] = v
        end
    end
    mv(tmp, path; force = true)
    return path
end

# `solved_spacetime` at `n` points spread over the elements, at an interior reference
# point (away from a compactified face, where the map reaches i⁰).
function _check_points(m, U, dof, mesh, refel, n)
    es = unique(round.(Int, range(1, mesh.Ne; length = n)))
    ξ = SVector(0.31, 0.47, 0.62)
    x = zeros(3, length(es))
    α = zeros(length(es)); β = zeros(3, length(es))
    γ = zeros(3, 3, length(es)); K = zeros(3, 3, length(es))
    for (j, e) in enumerate(es)
        xj = element_point_and_jac(mesh, e, ξ)[1]
        s = solved_spacetime(m, U, dof, mesh, refel, xj)
        x[:, j] = xj; α[j] = s.α; β[:, j] = s.β; γ[:, :, j] = s.γ; K[:, :, j] = s.K
    end
    return (; x, alpha = α, beta = β, gamma = γ, K)
end

# ----- reading ----------------------------------------------------------------------

function _read_mesh(g)
    Ne = Int(read_attribute(g, "Ne"))
    conn = MeshConnectivity{3}(read(g["neighbour"]), read(g["neighbour_face"]),
                               read(g["orientation"]), read(g["bdry"]))
    kind = read(g["patches/kind"]); dims = read(g["patches/dims"])
    dir = read(g["patches/dir"]); params = read(g["patches/params"])
    patch_desc = PatchDesc{3, Float64}[_patch_desc(kind[j], Tuple(Int.(dims[:, j])), dir[j],
                                                   params[:, j]) for j in eachindex(kind)]
    nbr = read(g["mortar/nbr_elem"]); nf = read(g["mortar/nbr_face"])
    ori = read(g["mortar/orientation"])
    t = Dict(f => read(g["mortar/$f"]) for f in ("a_lo", "a_hi", "den_a", "b_lo", "b_hi", "den_b"))
    tup(f, j) = (t[f][1, j], t[f][2, j])
    segs = MortarSegment{2}[MortarSegment{2}(nbr[j], nf[j], ori[j], tup("a_lo", j), tup("a_hi", j),
                                             tup("den_a", j), tup("b_lo", j), tup("b_hi", j),
                                             tup("den_b", j)) for j in eachindex(nbr)]
    return Mesh{3, Float64}(Ne, conn, read(g["vertex_coords"]), read(g["vertex_idx"]);
                            patch_id = read(g["patch_id"]), patch_idx = read(g["patch_idx"]),
                            patch_desc, patch_element_offset = read(g["patch_element_offset"]),
                            mortar = MortarTable{2}(read(g["mortar/rowptr"]), segs))
end

"""
    load_solution(path; check = true) -> NamedTuple

Read a file [`save_solution`](@ref) wrote: `(; m, mesh, p, U, dof, refel, opts, masses,
spins, centers, velocities, widths, Mass, ell, R1, d)`, where `m` is the free data
rebuilt from their parameters, `mesh` the `HexMeshes.Mesh` rebuilt from its arrays, and
`dof` `HexCGSEM`'s numbering of that mesh. `Mass` and `ell` are the holes' common mass
and width (as `examples/harmonic_holes.jl`'s serialized files have them), or `NaN` when
the holes differ.

The reader refuses a file whose numbering or GLL nodes this version of `HexCGSEM` does
not reproduce, and with `check = true` evaluates `solved_spacetime` at the file's check
points again and refuses a difference beyond `1e-12` relative: the free data, the mesh
maps and the interpolation are code, not data, and a later version of the packages that
changed one of them would otherwise give other data from the same file.
"""
function load_solution(path::AbstractString; check::Bool = true)
    h5open(path, "r") do f
        a = attributes(f)
        haskey(a, "format") && read(a["format"]) == SOLUTION_FORMAT ||
            throw(ArgumentError("load_solution: $path is not an XCTS solution file"))
        v = read(a["format_version"])
        v == SOLUTION_FORMAT_VERSION ||
            throw(ArgumentError("load_solution: $path has format version $v; this XCTS " *
                                "reads version $SOLUTION_FORMAT_VERSION"))
        p = Int(read_attribute(f["solution"], "p"))
        mesh = _read_mesh(f["mesh"])
        refel = ReferenceElement(Float64, p)
        nodes = read(f["solution/nodes"])
        maximum(abs, nodes .- refel.nodes) ≤ 1e-14 ||
            error("load_solution: this HexCGSEM's GLL nodes at p = $p differ from the file's")
        dof = DofHandler(mesh, p)
        l2g = read(f["solution/local2global"])
        dof.local2global == l2g ||
            error("load_solution: this HexCGSEM numbers the DOFs of the file's mesh " *
                  "differently; the file's local2global is the numbering of its U")
        U = vec(read(f["solution/U"]))
        length(U) == 5 * dof.ndofs || error("load_solution: U has $(length(U)) entries, " *
                                             "not 5 × $(dof.ndofs)")
        kind = read_attribute(f["free_data"], "kind")
        kind == "harmonic_holes" ||
            throw(ArgumentError("load_solution: free data of kind \"$kind\" are not known"))
        masses = read(f["free_data/masses"]); spins = read(f["free_data/spins"])
        C = read(f["free_data/centers"]); V = read(f["free_data/velocities"])
        centers = [SVector{3, Float64}(C[:, j]) for j in axes(C, 2)]
        velocities = [SVector{3, Float64}(V[:, j]) for j in axes(V, 2)]
        widths = read(f["free_data/widths"])
        m = harmonic_holes_free_data(masses, spins, centers, velocities, widths)
        ks = read(f["run/option_keys"]); vs = read(f["run/option_values"])
        opts = Dict{String, String}(k => v for (k, v) in zip(ks, vs) if !isempty(k))
        R1 = read_attribute(f["run"], "R1"); d = read_attribute(f["run"], "d")
        if check
            x = read(f["checks/x"])
            want = (; alpha = read(f["checks/alpha"]), beta = read(f["checks/beta"]),
                    gamma = read(f["checks/gamma"]), K = read(f["checks/K"]))
            for j in axes(x, 2)
                s = solved_spacetime(m, U, dof, mesh, refel, SVector{3, Float64}(x[:, j]))
                got = (; alpha = s.α, beta = s.β, gamma = s.γ, K = s.K)
                for k in keys(want)
                    w = selectdim(want[k], ndims(want[k]), j)
                    err = maximum(abs, vec(w) .- vec(collect(got[k])))
                    err ≤ 1e-12 * max(1, maximum(abs, w)) || error(
                        "load_solution: $k at the check point $(Tuple(x[:, j])) is " *
                        "$(collect(got[k])) from the file's data and $(collect(w)) as " *
                        "written: the free data, the mesh maps or the interpolation of " *
                        "this version differ from the writer's")
                end
            end
        end
        same(v) = all(==(first(v)), v) ? first(v) : NaN
        return (; m, mesh, p, U, dof, refel, opts, masses, spins, centers, velocities,
                widths, Mass = same(masses), ell = same(widths), R1, d)
    end
end
