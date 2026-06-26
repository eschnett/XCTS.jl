#!/bin/bash
# Outer launcher: load slurm, grab one exclusive 64-core amddebugq node, run the
# scaling driver on it. Invoke detached via `setsid bash -lc "... > log" </dev/null &`.
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition=amddebugq --time=00:45:00 \
  bash run_scaling.sh
