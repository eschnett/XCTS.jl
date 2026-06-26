#!/bin/bash
# Outer launcher: load slurm, grab one exclusive 64-core amddebugq node, run the M9
# mass-continuation experiment campaign on it. Invoke detached from the login node via
#   setsid bash -lc "bash launch_mass.sh > mass.log 2>&1" </dev/null &
# Optional args are forwarded to run_mass.sh (e.g. a single custom "p glob method").
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
# Partition/time selectable: amddebugq (1h, quick) for short checks; amdq (1 day) for
# full high-p ramps. Default amddebugq/1h.
PART=${XCTS_PART:-amddebugq}
TIME=${XCTS_TIME:-01:00:00}
echo "submitting to partition=$PART time=$TIME presets=[$*]"
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition="$PART" --time="$TIME" \
  bash run_mass.sh "$@"
