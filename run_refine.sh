#!/bin/bash
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
cd /home/eschnetter/claude/jl/XCTS
echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3
echo "=== refine sweep at d=8 ==="
julia -t 8 --project=. refine_sweep.jl 8
echo "=== REFINE RUN DONE ==="
