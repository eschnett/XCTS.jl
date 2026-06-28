#!/bin/bash
# Outer launcher: grab one exclusive 64-core node and run the binary-analysis driver.
# Re-runnable: the driver resumes from analysis/out checkpoints, so on a wall-time
# kill just launch again with the same args/env.
#
#   setsid bash -lc "bash analysis/launch_analyze.sh p4l > analysis/p4l.log 2>&1" </dev/null &
# Arg forwarded to run_analyze.sh = a PRESET (p2|p4l|p4). Partition/time via XCTS_PART/XCTS_TIME.
# Symmetry partitions: amddebugq (AMD 64-core, ≤1h, short runs), amdq (AMD 64-core,
# 1-day, the default for real runs), defq (Intel 80-core, 1-day — use only if amdq is
# busy and defq has free nodes).  cpus-per-task is set per partition (AMD 64 / Intel 80).
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
PART=${XCTS_PART:-amddebugq}
TIME=${XCTS_TIME:-01:00:00}
case "$PART" in defq) CPT=${XCTS_CPT:-80} ;; *) CPT=${XCTS_CPT:-64} ;; esac
echo "submitting analyze: partition=$PART time=$TIME cpus=$CPT args=[$*]"
srun -N1 --exclusive -n1 --cpus-per-task="$CPT" --cpu-bind=none --partition="$PART" --time="$TIME" \
  bash analysis/run_analyze.sh "$@"
