#!/bin/bash
# Outer launcher: load slurm, grab one exclusive 64-core amddebugq node, run the
# M6 binary p-convergence driver on it. Invoke detached via
#   setsid bash -lc "bash launch_m6.sh <p list> > m6.log 2>&1" </dev/null &
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition=amddebugq --time=01:00:00 \
  bash run_m6.sh "$@"
