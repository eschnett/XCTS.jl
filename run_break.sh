#!/bin/bash
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
cd /home/eschnetter/claude/jl/XCTS
for N in 1 8 64; do
  echo "=== threads=$N ==="
  JULIA_EXCLUSIVE=1 julia -t "$N" --project=. breakdown.jl
done
echo "=== BREAK-DONE ==="
