#!/bin/bash
# Separated-binary "where are we now" driver for Symmetry. Launch inside ONE
# amddebugq allocation. The coupled assembly is serial Julia, so -t 8 (enough for
# the threaded free-data precompute) + default BLAS (cores free for the UMFPACK LU).
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3

echo "=== resolution + solver sweep at d=8 ==="
julia -t 8 --project=. separated_sweep.jl 8

echo "=== separation dependence (p=4, Mh=3): d=6, d=12 ==="
for D in 6 12; do
  julia -t 8 --project=. separated_probe.jl "$D" 4 tangent 1 3 2>&1 | grep -E "SEPARATED|RESULT|history|deviation"
done
echo "=== SEP RUN DONE ==="
