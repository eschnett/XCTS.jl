#!/bin/bash
# setsid bash -lc "bash launch_meshcheck.sh > meshcheck.log 2>&1" </dev/null &
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition=amddebugq --time=01:00:00 \
  bash run_meshcheck.sh
