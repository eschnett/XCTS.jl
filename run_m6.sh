#!/bin/bash
# M6 binary p-convergence driver for Symmetry. Launch inside ONE 64-core amddebugq
# allocation; precompiles once, then runs the full-strength binary solve at the
# requested degrees. Args after the script name are passed as the p list.
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
# NB: unlike the M5 scalar path, the coupled tangent assembly is SERIAL Julia, so
# there is no Julia-thread × BLAS oversubscription to guard against. Leave BLAS at
# its default thread count so the (dominant, at high p) UMFPACK LU factorization
# can use the cores.
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3

echo "=== run binary_pconv.jl ${*:-4 6} ==="
JULIA_EXCLUSIVE=1 julia -t 64 --project=. binary_pconv.jl "$@"
echo "=== M6 RUN DONE ==="
