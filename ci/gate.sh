#!/bin/bash
# The gate (TreeAMR's TESTING.md, "Gate, on a cluster"): TreeAMR's script, on this
# repository. XCTS's test environment has no TreeAMR (`test/shared/TreeTests.jl` says why),
# so the script is taken from a TreeAMR checkout, `~/src/jl/TreeAMR` unless `TREEAMR_DIR`
# says otherwise. Run it in the main checkout, `~/src/jl/XCTS`, not in a worktree: a
# SimLaunch snapshot taken from a worktree breaks the relative `[sources]` paths.
#
#   ci/gate.sh submit  [--site SITE] [--post] [REV]
#   ci/gate.sh collect [--site SITE] [--post] [REV]
exec bash "${TREEAMR_DIR:-$HOME/src/jl/TreeAMR}/ci/gate.sh" "$@"
