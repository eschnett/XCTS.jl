#!/bin/bash
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
cd /home/eschnetter/claude/jl/XCTS
echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3
echo "=== nonlinear mesh-quality reality check ==="
julia -t 8 --project=. nonlin_meshcheck.jl
echo "=== MESHCHECK RUN DONE ==="
