#!/bin/bash
# Launch XCTS on one exclusive 64-core Symmetry node (binary systems are too large for a
# laptop — run them here). Sync first with `bash copy-to-symmetry.sh`, then from the
# Symmetry login node run detached:
#   setsid bash -lc "bash launch.sh <task> > xcts.log 2>&1" </dev/null & echo launched
# Args are forwarded to run.sh (task = test | single | binary | cont). Partition/time via
# XCTS_PART (default amddebugq, 1h) / XCTS_TIME (use amdq + 1-00:00:00 for long ramps).
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
PART=${XCTS_PART:-amddebugq}
TIME=${XCTS_TIME:-01:00:00}
echo "submitting to partition=$PART time=$TIME args=[$*]"
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition="$PART" --time="$TIME" \
  bash run.sh "$@"
