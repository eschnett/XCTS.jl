#!/bin/sh
# Sync this repo to Symmetry's compute path (the one the launch_*.sh scripts use:
# /home/eschnetter/claude/jl/XCTS).  Excludes .git, editor backups, the (host-local)
# Manifest, and run outputs/checkpoints so the cluster keeps its own resolved
# environment and its own analysis/out checkpoints (needed for resume).
rsync \
    --archive \
    --compress \
    --partial \
    --progress \
    --exclude .git \
    --exclude '*~' \
    --exclude 'Manifest*.toml' \
    --exclude 'analysis/out' \
    --exclude '*.jls' \
    --exclude '*.log' \
    ~/src/jl/XCTS/ \
    symmetry:claude/jl/XCTS/
