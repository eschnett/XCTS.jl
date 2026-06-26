# Step 1 of the mesh-quality plan: measure & localize element distortion in
# make_two_ball_mesh, compared against the clean compactified shell mesh (the
# reference that reaches 1.4e-15). Cheap: Jacobian-based metrics only, NO solve.
#
# Run: julia -t 1 --project=. mesh_quality_probe.jl

using HexMeshes
using HexMeshes: make_two_ball_mesh, make_compactified_shell_mesh, mesh_quality
using Printf

function report(label, mesh)
    q = mesh_quality(mesh; nodes = range(0.0, 1.0; length = 5))
    @printf("%-26s Ne=%5d  min_scaledJ=%.3e  max_cond=%.3e  max_aspect=%.3e  inverted=%d\n",
            label, mesh.Ne, q.min_scaled_jacobian, q.max_condition_number, q.max_aspect_ratio, q.n_inverted)
    pp = q.per_patch
    order = sortperm([p.min_scaled_jacobian for p in pp])
    for i in order[1:min(6, length(pp))]
        @printf("      patch %2d:  sJ=%.3e  cond=%.2e  aspect=%.2e\n",
                i, pp[i].min_scaled_jacobian, pp[i].max_condition_number, pp[i].max_aspect_ratio)
    end
    flush(stdout)
end

@printf("=== reference: clean compactified shell mesh (single hole) ===\n")
report("shell R1=1.5 Mang=3 Mr=4", make_compactified_shell_mesh(Float64, 1.5, 3; M_r = 4))
@printf("\n=== two-ball meshes (patches 1-12 = hole inflations, ~13-24 = frustums, then outer) ===\n")
report("two_ball sep d=8 M=1", make_two_ball_mesh(Float64, 1.0, Inf, 8.0, 1; mode = :separated, inner_bc = :dirichlet))
report("two_ball sep d=8 M=2", make_two_ball_mesh(Float64, 1.0, Inf, 8.0, 2; mode = :separated, inner_bc = :dirichlet))
report("two_ball sep d=10 M=2", make_two_ball_mesh(Float64, 1.0, 100.0, 10.0, 2; M_h = 2, M_b = 2, M_i = 2, M_s = 2, mode = :separated))
report("two_ball touch d=3 M=2", make_two_ball_mesh(Float64, 1.0, Inf, 3.0, 2; M_h = 1, M_b = 1, M_i = 1, M_s = 1, inner_bc = :dirichlet, mode = :touching))
@printf("\n=== MESH QUALITY DONE ===\n")
flush(stdout)
