#!/bin/bash
# M5 scaling driver for Symmetry. Launch inside ONE 64-core amddebugq allocation;
# precompiles once, then runs the scaling script at 1, 8, 64 Julia threads.
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -2

for N in 1 8 64; do
  echo "=== run threads=$N ==="
  JULIA_EXCLUSIVE=1 julia -t "$N" --project=. scaling.jl
done
echo "=== SCALING DONE ==="
