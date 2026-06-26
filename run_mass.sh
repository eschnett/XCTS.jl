#!/bin/bash
# M9 mass-continuation experiment campaign for Symmetry. Launch inside ONE 64-core
# amddebugq allocation; precompiles once, then drives continuation_mass.jl (mass ramp
# M=0.1→0.5 on the tangent/touching two-ball mesh, common-horizon endpoint) over a set
# of named PRESETS to push the constraint residual ‖R‖ toward 1e-4 at M=0.5.
#
# Usage:
#   bash run_mass.sh                       # default grid: p4base then p6base
#   bash run_mass.sh p4base p6base ...     # run the listed presets in order
#   bash run_mass.sh <p> <glob> <method>   # raw passthrough (3 numeric/word args)
#
# Presets (each sets its own mesh ENV explicitly so SLURM env-propagation is irrelevant):
#   p4base  p=4, Ne=256  (Mang2 Mh2 Mb1 Mi1 Ms2)   — p=4 baseline floor/reach
#   p4fine  p=4, finer   (Mang3 Mh4 Mb2 Mi2 Ms2)   — resolution-vs-floor at p=4
#   p6base  p=6, Ne=256  (Mang2 Mh3 Mb2 Mi2 Ms2)   — higher p, lean mesh (affordable LU)
#   p6fine  p=6, finer   (Mang3 Mh4 Mb2 Mi2 Ms2)   — best shot at M=0.5 (heavy LU)
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
# Each Newton iteration is one UMFPACK LU; in-basin steps converge in ~6 iters, so cap
# maxit low (floored steps detected quickly), and raise the step floor so we don't burn
# many maxit-length probes locating each floor. Leave BLAS default (LU can thread).
export XCTS_MAXIT=${XCTS_MAXIT:-20}
export XCTS_STEPFLOOR=${XCTS_STEPFLOOR:-0.01}
# CPU utilization: the coupled solve is dominated by the serial-ish UMFPACK LU, during
# which the 64 pinned Julia threads idle and only BLAS runs. OpenBLAS defaults to 32
# (one 32-core EPYC socket), capping the node at ~3200% CPU. Force 64 so the LU's dense
# frontal BLAS uses BOTH sockets. (Threaded element assembly is StaticArrays/gemm-with-
# BLAS-pinned-to-1 internally, so no Julia×BLAS oversubscription. JULIA_EXCLUSIVE=1 is
# set on each julia invocation below — already standard, pins thread i→core i.)
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-64}
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) $(date) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3

drive() {  # drive <label> <p>   (mesh via the XCTS_* exported just before)
  echo ""
  echo "########## PRESET: $1  (p=$2 glob=dogleg method=tangent)  $(date) ##########"
  JULIA_EXCLUSIVE=1 julia -t 64 --project=. continuation_mass.jl "$2" dogleg tangent
  echo "########## END: $1  $(date) ##########"
}

preset() {
  case "$1" in
    p4base) ( export XCTS_MANG=2 XCTS_MH=2 XCTS_MB=1 XCTS_MI=1 XCTS_MS=2; drive p4base 4 ) ;;
    p4fine) ( export XCTS_MANG=3 XCTS_MH=4 XCTS_MB=2 XCTS_MI=2 XCTS_MS=2; drive p4fine 4 ) ;;
    p6base) ( export XCTS_MANG=2 XCTS_MH=3 XCTS_MB=2 XCTS_MI=2 XCTS_MS=2; drive p6base 6 ) ;;
    p6fine) ( export XCTS_MANG=3 XCTS_MH=4 XCTS_MB=2 XCTS_MI=2 XCTS_MS=2; drive p6fine 6 ) ;;
    *) echo "unknown preset: $1 (expected p4base|p4fine|p6base|p6fine)"; return 1 ;;
  esac
}

# Raw passthrough if the first arg is an integer (a degree): bash run_mass.sh 6 dogleg tangent
# (uses whatever XCTS_* mesh ENV is set, else the driver's p-keyed defaults).
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  echo ""; echo "########## custom (p=$1 glob=${2:-dogleg} method=${3:-tangent}) $(date) ##########"
  JULIA_EXCLUSIVE=1 julia -t 64 --project=. continuation_mass.jl "$1" "${2:-dogleg}" "${3:-tangent}"
  echo "########## END custom $(date) ##########"
elif [ "$#" -ge 1 ]; then
  for ps in "$@"; do preset "$ps"; done
else
  preset p4base
  preset p6base
fi
echo "=== M9 RUN DONE $(date) ==="
