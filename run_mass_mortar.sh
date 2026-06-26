#!/bin/bash
# MASS-continuation campaign on the 3D MORTAR two-ball mesh, for Symmetry. Launch
# inside ONE 64-core allocation; precompiles once, then drives
# continuation_mass_mortar.jl (mass ramp M=0.1→0.5, common-horizon endpoint) over a
# set of named PRESETS to push the constraint residual ‖R‖ toward 1e-4 at M=0.5.
#
# Usage:
#   bash run_mass_mortar.sh                  # default grid: mp4 then mp6
#   bash run_mass_mortar.sh mp4 mp6 ...      # run the listed presets in order
#   bash run_mass_mortar.sh <p> <glob> <method>   # raw passthrough (uses XCTS_* env)
#
# Presets (M_f must be even AND divide M ⇒ nested integer refinement):
#   mp2   p=2, M=4 M_f=2  (M_h1 M_i1 M_s2)  — reproduce laptop p=2 (reaches M≈0.275)
#   mp4   p=4, M=4 M_f=2  (M_h1 M_i1 M_s2)  — KEY ceiling test: does the floor drop vs p=2?
#   mp6   p=6, M=4 M_f=2  (M_h1 M_i1 M_s2)  — highest p on the lean mesh
#   mp4f  p=4, M=6 M_f=2  (M_h2 M_i2 M_s2)  — finer near field (3:1 nested), heavier LU
export JULIA_DEPOT_PATH=/home/eschnetter/claude/depot
export XCTS_MAXIT=${XCTS_MAXIT:-20}
export XCTS_STEPFLOOR=${XCTS_STEPFLOOR:-0.01}
# OpenBLAS over both EPYC sockets for the UMFPACK LU frontal BLAS (the serial-ish tail).
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-64}
cd /home/eschnetter/claude/jl/XCTS

echo "=== precompile (compute node) $(date) ==="
julia -t 8 --project=. -e 'using Pkg; Pkg.precompile()' 2>&1 | tail -3

drive() {  # drive <label> <p>   (mesh via the XCTS_* exported just before)
  echo ""
  echo "########## PRESET: $1  (p=$2 glob=dogleg method=tangent)  $(date) ##########"
  JULIA_EXCLUSIVE=1 julia -t 64 --project=. continuation_mass_mortar.jl "$2" dogleg tangent
  echo "########## END: $1  $(date) ##########"
}

preset() {
  case "$1" in
    mp2)  ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=2; drive mp2  2 ) ;;
    mp4)  ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=2; drive mp4  4 ) ;;
    mp6)  ( export XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=2; drive mp6  6 ) ;;
    # LEAN presets: small big-cube (A=2.25) + single shell layer ⇒ ~55% fewer DOFs,
    # same near-hole resolution & mesh quality. (Mesh env set HERE, compute-node-side,
    # so it does NOT depend on SLURM env propagation.)
    mp4l) ( export XCTS_A=2.25 XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=1; drive mp4l 4 ) ;;
    mp6l) ( export XCTS_A=2.25 XCTS_M=4 XCTS_MF=2 XCTS_MH=1 XCTS_MI=1 XCTS_MS=1; drive mp6l 6 ) ;;
    mp4f) ( export XCTS_M=6 XCTS_MF=2 XCTS_MH=2 XCTS_MI=2 XCTS_MS=2; drive mp4f 4 ) ;;
    *) echo "unknown preset: $1 (expected mp2|mp4|mp6|mp4l|mp6l|mp4f)"; return 1 ;;
  esac
}

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  echo ""; echo "########## custom (p=$1 glob=${2:-dogleg} method=${3:-tangent}) $(date) ##########"
  JULIA_EXCLUSIVE=1 julia -t 64 --project=. continuation_mass_mortar.jl "$1" "${2:-dogleg}" "${3:-tangent}"
  echo "########## END custom $(date) ##########"
elif [ "$#" -ge 1 ]; then
  for ps in "$@"; do preset "$ps"; done
else
  preset mp4
  preset mp6
fi
echo "=== MORTAR MASS RUN DONE $(date) ==="
