#!/bin/bash
# Matrix-free GMRES sweep driver for Symmetry. -t 8 (threaded free-data precompute)
# + default BLAS. GMRES is matrix-free (no LU), so high p is feasible.
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
cd /home/eschnetter/claude/jl/XCTS
echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3
echo "=== matrix-free gmres sweep at d=8 ==="
julia -t 8 --project=. gmres_sweep.jl 8
echo "=== GMRES RUN DONE ==="
