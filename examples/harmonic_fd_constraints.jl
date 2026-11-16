# Is XCTS's error, once the solution is sampled onto a TreeGeneralizedHarmonic grid, below
# that grid's own discretization error? Solves one harmonic Kerr hole (spin 0, mass
# `mass`, inner Dirichlet sphere `R1`) as `harmonic_single.jl` does, then samples the
# solved 3+1 fields (γ_ij, K_ij) and the exact ones at the vertices of a uniform grid of
# spacing h, the way initial data are put onto that grid, and evaluates the Hamiltonian
# and momentum constraints there with TreeGeneralizedHarmonic's centered finite
# differences of order q (compact ∂_i∂_i, mixed ∂_i∂_j as the product of two first
# derivatives). Per shell it prints
#   ours  = the constraints of the exact data (the grid's own truncation error), and
#   XCTS  = the solved minus the exact data's constraints (what XCTS's error adds),
# plus the sampled fields' errors. The grid is the octant [0, rmax]³ plus the stencils'
# reach; the hole is spherically symmetric, so the octant stands for the whole.
#
#     julia -t 32 --project=. examples/harmonic_fd_constraints.jl key=value …
#
# Keys (defaults): harmonic_single.jl's p M M_h L A M_f M_i M_s R1 mass tol gmres_rtol
#                  maxit, and q=4 hs=48,96,192 (h = 1/each) rmax=1.5

using XCTS, SpacetimeMetrics
using HexMeshes: make_one_hole_ball_mortar_mesh
using HexCGSEM: ReferenceElement
using StaticArrays, LinearAlgebra, Printf

const OPT = Dict(split(a, "="; limit = 2) |> (kv -> kv[1] => kv[2]) for a in ARGS)
opt(k, d) = get(OPT, k, d)
p    = parse(Int, opt("p", "6"));      Mt  = parse(Int, opt("M", "2"))
M_h  = parse(Int, opt("M_h", "2"));    M_f = parse(Int, opt("M_f", "2"))
M_i  = parse(Int, opt("M_i", "2"));    M_s = parse(Int, opt("M_s", "4"))
L    = parse(Float64, opt("L", "0.25")); A = parse(Float64, opt("A", "0.5"))
R1   = parse(Float64, opt("R1", "0.125")); Mass = parse(Float64, opt("mass", "0.5"))
tol  = parse(Float64, opt("tol", "1e-10")); grtol = parse(Float64, opt("gmres_rtol", "1e-12"))
maxit = parse(Int, opt("maxit", "30"))
q    = parse(Int, opt("q", "4"))
hs   = [1 / parse(Int, s) for s in split(opt("hs", "48,96,192"), ",")]
rmax = parse(Float64, opt("rmax", "1.5"))

# Centered weights of order q for unit spacing, offsets -q/2 … q/2, in exact arithmetic
# (the Fornberg recursion), as TreeGeneralizedHarmonic builds them.
function fd_weights(q, m)
    xs = Rational{BigInt}.(-(q ÷ 2):(q ÷ 2)); n = length(xs)
    c = zeros(Rational{BigInt}, n, m + 1); c[1, 1] = 1; c1 = big(1) // 1; c4 = xs[1]
    for i in 2:n
        mn = min(i, m + 1); c2 = big(1) // 1; c5 = c4; c4 = xs[i]
        for j in 1:(i - 1)
            c3 = xs[i] - xs[j]; c2 *= c3
            if j == i - 1
                for k in mn:-1:2
                    c[i, k] = c1 * ((k - 1) * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                end
                c[i, 1] = -c1 * c5 * c[i - 1, 1] / c2
            end
            for k in mn:-1:2
                c[j, k] = (c4 * c[j, k] - (k - 1) * c[j, k - 1]) / c3
            end
            c[j, 1] = c4 * c[j, 1] / c3
        end
        c1 = c2
    end
    return Float64.(c[:, m + 1])
end
const W1 = fd_weights(q, 1)
const W2 = fd_weights(q, 2)
const R = q ÷ 2

m = SuperposedKerrSchildSpEC(SuperposedKerrSchild([Harmonic(Mass, 0.0)], [SVector(0.0, 0, 0)], [Inf]))
mesh = make_one_hole_ball_mortar_mesh(Float64, R1, Inf, Mt; L, A, M_f, M_h, M_i, M_s,
                                      inner_bc = :dirichlet, outer_bc = :dirichlet)
refel = ReferenceElement(Float64, p)
@printf("harmonic FD constraints M=%.3f R1=%.4f | p=%d M=%d M_h=%d M_f=%d M_i=%d M_s=%d | Ne=%d q=%d threads=%d\n",
        Mass, R1, p, Mt, M_h, M_f, M_i, M_s, mesh.Ne, q, Threads.nthreads())
flush(stdout)
t = @elapsed s = solve_xcts(m, mesh, p; mortar = true, horizon_bc = false, shift_bc = false,
                            init = :seed, linear = :matrix_free, globalization = :dogleg,
                            tol, maxit, gmres_rtol = grtol)
@printf("solve: ‖R‖ %.2e → %.2e  ndofs/field=%d  %.0fs  relψ %.2e relβ %.2e relQ %.2e\n",
        s.result.history[1], s.result.history[end], s.dof.ndofs, t, s.relψ, s.relβ, s.relQ)
flush(stdout)

const S3 = SMatrix{3, 3, Float64, 9}
nanS() = S3(ntuple(_ -> NaN, 9))

# γ and K at the vertices x = (i - 1 - R) h, i = 1 … n, per axis; NaN where nobody reads.
function sample(geom, h, n, rreach)
    γ = Array{S3, 3}(undef, n, n, n); K = Array{S3, 3}(undef, n, n, n)
    Threads.@threads for k in 1:n
        for j in 1:n, i in 1:n
            x = SVector((i - 1 - R) * h, (j - 1 - R) * h, (k - 1 - R) * h)
            r = norm(x)
            if rreach[1] ≤ r ≤ rreach[2]
                g = geom(x); γ[i, j, k] = S3(g[1]); K[i, j, k] = S3(g[3])
            else
                γ[i, j, k] = nanS(); K[i, j, k] = nanS()
            end
        end
    end
    return γ, K
end

# ∂_a F and ∂_a∂_b F of a grid function at (i, j, k), spacing h.
@inline function d1(F, I, a, h)
    e = CartesianIndex(ntuple(d -> d == a ? 1 : 0, 3))
    return sum(W1[o + R + 1] * F[I + o * e] for o in -R:R) / h
end
@inline function d2(F, I, a, b, h)
    ea = CartesianIndex(ntuple(d -> d == a ? 1 : 0, 3))
    if a == b
        return sum(W2[o + R + 1] * F[I + o * ea] for o in -R:R) / h^2
    end
    eb = CartesianIndex(ntuple(d -> d == b ? 1 : 0, 3))
    return sum(W1[o + R + 1] * sum(W1[l + R + 1] * F[I + o * ea + l * eb] for l in -R:R)
               for o in -R:R) / h^2
end

# ℋ = R + K² − K_ij K^ij and ℳ_i = D_j K^j_i − ∂_i K from finite differences of γ and K.
function constraints(γ, K, I, h)
    g = γ[I]; gu = inv(g); Kd = K[I]
    dg = ntuple(a -> d1(γ, I, a, h), 3)                     # dg[a][i,j] = ∂_a γ_ij
    ddg = ntuple(a -> ntuple(b -> d2(γ, I, a, b, h), 3), 3)  # ddg[a][b][i,j]
    dK = ntuple(a -> d1(K, I, a, h), 3)
    Γl(l, i, j) = (dg[i][l, j] + dg[j][l, i] - dg[l][i, j]) / 2           # Γ_lij
    Γu(k, i, j) = sum(gu[k, l] * Γl(l, i, j) for l in 1:3)                 # Γ^k_ij
    dΓl(mm, l, i, j) = (ddg[mm][i][l, j] + ddg[mm][j][l, i] - ddg[mm][l][i, j]) / 2
    dgu(mm, k, l) = -sum(gu[k, a] * dg[mm][a, b] * gu[b, l] for a in 1:3, b in 1:3)
    dΓu(mm, k, i, j) = sum(gu[k, l] * dΓl(mm, l, i, j) + dgu(mm, k, l) * Γl(l, i, j) for l in 1:3)
    Ric(i, j) = sum(dΓu(k, k, i, j) - dΓu(j, k, i, k) for k in 1:3) +
                sum(Γu(k, k, l) * Γu(l, i, j) - Γu(k, j, l) * Γu(l, i, k) for k in 1:3, l in 1:3)
    Rs = sum(gu[i, j] * Ric(i, j) for i in 1:3, j in 1:3)
    Ku = gu * Kd * gu; trK = sum(gu .* Kd)
    H = Rs + trK^2 - sum(Ku .* Kd)
    Mi = ntuple(3) do i
        sum(gu[j, k] * (dK[j][k, i] - dK[i][j, k]) for j in 1:3, k in 1:3) -
        sum(gu[j, k] * (Γu(l, j, k) * Kd[l, i] + Γu(l, j, i) * Kd[k, l]) for j in 1:3, k in 1:3, l in 1:3) +
        sum(gu[j, a] * dg[i][a, b] * gu[b, k] * Kd[j, k] for j in 1:3, k in 1:3, a in 1:3, b in 1:3)
    end
    return H, SVector(Mi)
end

exact(x) = (f = XCTS.adm_fields(m, x); (f.γ, f.∂γ, f.K))
solved(x) = XCTS._solved_geometry(m, s.U, s.dof, mesh, refel, x)
edges = (0.2, 0.375, 0.5, 0.75, 1.0, rmax)

for h in hs
    n = ceil(Int, rmax / h) + 1 + 2R
    rr = (edges[1] - 2R * h, rmax + 2R * h)          # the shells plus the stencils' reach
    te = @elapsed (γe, Ke) = sample(exact, h, n, rr)
    ts = @elapsed (γs, Ks) = sample(solved, h, n, rr)
    nb = length(edges) - 1
    acc = zeros(nb, 10)       # Σ ours_H², Σ xcts_H², max ours_H, max xcts_H, same for |ℳ|, count, max|δγ|, max|δK|
    cnt = zeros(Int, nb)
    lk = ReentrantLock()
    Threads.@threads for k in (1 + R):(n - R)
        loc = zeros(nb, 10); lc = zeros(Int, nb)
        for j in (1 + R):(n - R), i in (1 + R):(n - R)
            x = SVector((i - 1 - R) * h, (j - 1 - R) * h, (k - 1 - R) * h)
            r = norm(x)
            b = findlast(e -> e ≤ r, edges)
            (b === nothing || b > nb || r ≥ rmax) && continue
            I = CartesianIndex(i, j, k)
            He, Me = constraints(γe, Ke, I, h)
            Hs, Ms = constraints(γs, Ks, I, h)
            (isfinite(He) && isfinite(Hs)) || continue
            dH = abs(Hs - He); dM = norm(Ms - Me); Me = norm(Me)
            loc[b, 1] += He^2; loc[b, 2] += dH^2; loc[b, 3] = max(loc[b, 3], abs(He)); loc[b, 4] = max(loc[b, 4], dH)
            loc[b, 5] += Me^2; loc[b, 6] += dM^2; loc[b, 7] = max(loc[b, 7], Me); loc[b, 8] = max(loc[b, 8], dM)
            loc[b, 9] = max(loc[b, 9], maximum(abs, γs[I] - γe[I]))
            loc[b, 10] = max(loc[b, 10], maximum(abs, Ks[I] - Ke[I]))
            lc[b] += 1
        end
        lock(lk) do
            for b in 1:nb
                acc[b, [1, 2, 5, 6]] .+= loc[b, [1, 2, 5, 6]]
                for c in (3, 4, 7, 8, 9, 10); acc[b, c] = max(acc[b, c], loc[b, c]); end
                cnt[b] += lc[b]
            end
        end
    end
    @printf("h = 1/%d  (%d³ vertices, sampling %.0fs exact, %.0fs solved)\n", round(Int, 1 / h), n, te, ts)
    println("   shell              rms ℋ: ours   XCTS      max ℋ: ours   XCTS    | rms |ℳ|: ours  XCTS     | max δγ    max δK     points")
    for b in 1:nb
        c = max(cnt[b], 1)
        @printf("   [%5.3f, %5.3f)   %.2e  %.2e     %.2e  %.2e  |  %.2e  %.2e   | %.2e  %.2e  %d\n",
                edges[b], edges[b + 1], sqrt(acc[b, 1] / c), sqrt(acc[b, 2] / c), acc[b, 3], acc[b, 4],
                sqrt(acc[b, 5] / c), sqrt(acc[b, 6] / c), acc[b, 9], acc[b, 10], cnt[b])
    end
    flush(stdout)
end
@printf("done: maxrss=%.1fGB\n", Sys.maxrss() / 2^30)
