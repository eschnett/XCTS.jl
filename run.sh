#!/bin/bash
# Compute-node driver (inside one 64-core allocation): precompile once, then run a task.
#   bash run.sh test            # the full tier of the suite (jobs/full.toml replaces this)
#   bash run.sh single [spin]   # examples/solve_single_bh.jl (single-BH convergence)
#   bash run.sh binary [d p Ω₀] # examples/solve_binary_bh.jl (one binary solve)
#   bash run.sh cont [p]        # examples/continuation_separation.jl (walk d: separated → close)
#   bash run.sh adaptive [mode] # examples/solve_xcts_adaptive.jl (automated mesh adaptation; mode=single|binary)
# Default task: test. Matrix-free Newton–Krylov keeps memory bounded; OpenBLAS spans both sockets for
# any direct-LU frontal work.
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
export JULIA_EXCLUSIVE=1
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-64}
export PATH="$HOME/.juliaup/bin:$PATH"          # ensure the juliaup julia is found under srun
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) $(date) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3

task=${1:-test}; shift 2>/dev/null || true
echo "=== run: $task  $(date) ==="
case "$task" in
  test)   XCTS_TEST_TIER=full TREE_TEST_CORES=64 julia -t 1 --project=. -e 'using Pkg; Pkg.test()' ;;
  single) julia -t 64 --project=. examples/solve_single_bh.jl "$@" ;;
  binary) julia -t 64 --project=. examples/solve_binary_bh.jl "$@" ;;
  cont)   julia -t 64 --project=. examples/continuation_separation.jl "$@" ;;
  adaptive) XCTS_MAXP=${XCTS_MAXP:-6} XCTS_MAXNDOFS=${XCTS_MAXNDOFS:-150000} XCTS_MAXLEVELS=${XCTS_MAXLEVELS:-8} \
              julia -t 64 --project=. examples/solve_xcts_adaptive.jl "$@" ;;
  *) echo "unknown task: $task (expected test|single|binary|cont|adaptive)"; exit 1 ;;
esac
echo "=== done $(date) ==="
