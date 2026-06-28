#!/bin/bash
# Compute-node script: precompile once, then run the resume-aware binary-analysis
# driver on one exclusive 64-core node. Mesh/grid env is set HERE (compute-node side)
# so it does NOT depend on SLURM env propagation. Re-running RESUMES from the latest
# checkpoint in analysis/out (per-mass granularity) — a wall-time kill loses ≤1 step.
#
# Usage (inside an srun allocation):  bash analysis/run_analyze.sh <preset>
#   p2    p=2, default-lean grid (M=4 M_f=2 M_h1 M_i1 M_s2)   — fast full ramp
#   p4l   p=4, LEAN grid (A=2.25 M_s1, ~275k reduced DOF)      — ceiling + hi-res constraints
#   p4    p=4, fuller grid (M_h2 M_i2 M_s2)
# Continuation range via XCTS_M0/XCTS_MTARGET (default 0.1→0.5).
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
NT=${SLURM_CPUS_PER_TASK:-64}                       # 64 on AMD nodes, 80 on Intel defq
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$NT}
cd /home/eschnetter/claude/jl/XCTS
PRESET=${1:-p4l}

echo "=== precompile (compute node) $(date) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' 2>&1 | tail -5

drive() {  # drive <p>
  echo ""
  echo "=== analyze_binary_mortar  preset=$PRESET p=$1  threads=$NT  (resume-aware) $(date) ==="
  JULIA_EXCLUSIVE=1 julia -t "$NT" --project=. analysis/analyze_binary_mortar.jl "$1" dogleg
  echo "=== ANALYZE DONE  preset=$PRESET  $(date) ==="
}

# …w presets are ATTENUATED (finite Gaussian width — SpEC-style) close binaries:
# individual horizons + ADM mass/spin are the observables (common horizon ignored).
case "$PRESET" in
  p2)  ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=2;            drive 2 ) ;;
  p4l) ( export XCTS_A=2.25 XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=1; drive 4 ) ;;
  p4)  ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=2 XCTS_MI=2 XCTS_MS=2;            drive 4 ) ;;
  p2w) ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=2 \
                XCTS_WIDTH=${XCTS_WIDTH:-1.0} XCTS_MTARGET=${XCTS_MTARGET:-0.7} XCTS_ADM_R=${XCTS_ADM_R:-20}; drive 2 ) ;;
  p4w) ( export XCTS_A=2.25 XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=1 \
                XCTS_WIDTH=${XCTS_WIDTH:-1.0} XCTS_MTARGET=${XCTS_MTARGET:-0.7} XCTS_ADM_R=${XCTS_ADM_R:-20}; drive 4 ) ;;
  # SpEC conformal-data superposition (direct K) at the moderate width≈d sweet spot.
  p4spec) ( export XCTS_A=2.25 XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=1 XCTS_SPEC=1 \
                   XCTS_WIDTH=${XCTS_WIDTH:-1.5} XCTS_MTARGET=${XCTS_MTARGET:-0.8} XCTS_ADM_R=${XCTS_ADM_R:-20}; drive 4 ) ;;
  *) echo "unknown preset: $PRESET (expected p2|p4l|p4|p2w|p4w|p4spec)"; exit 1 ;;
esac
