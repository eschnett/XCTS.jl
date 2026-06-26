#!/bin/bash
# Outer launcher: load slurm, grab one exclusive 64-core node, run the MORTAR
# mass-continuation campaign on it. Invoke detached from the login node via
#   setsid bash -lc "bash launch_mass_mortar.sh > mass_mortar.log 2>&1" </dev/null &
# Optional args are forwarded to run_mass_mortar.sh (presets or "p glob method").
source /etc/profile.d/modules.sh 2>/dev/null || true
module load slurm/slurm/21.08.8 2>/dev/null || true
cd /home/eschnetter/claude/jl/XCTS
# amddebugq (1h) for short checks; amdq (1 day) for full high-p ramps. Default amddebugq.
PART=${XCTS_PART:-amddebugq}
TIME=${XCTS_TIME:-01:00:00}
echo "submitting to partition=$PART time=$TIME presets=[$*]"
srun -N1 --exclusive -n1 --cpus-per-task=64 --cpu-bind=none --partition="$PART" --time="$TIME" \
  bash run_mass_mortar.sh "$@"
