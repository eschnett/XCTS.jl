# The test files, the tier of each, and how a run splits them over processes (CODE.md,
# "Tests"; TreeAMR's TESTING.md for the rules). Every test file runs on its own, so any split
# of them is a correct one: the weights below only balance it. The layout itself is the
# shared module's, `TreeTests` (`testfile`, `suite_plan`, `run_suite`); what is XCTS's is
# the list.
#
# A test file (`testfile`): its seconds alone in a process at one thread, compilation
# included (the weight a split balances), the first tier that runs it, and whether it starts
# subprocesses of its own (none here). A file in the quick tier may still leave testsets to
# a later tier (`@tier`). A new file starts in `:quick`, and moves when the quick run is
# measured over its budget (TESTING.md, "Budgets").
#
# The seconds are every testset of each file (the full tier but the binary solve), each file
# alone in a process at one thread on the laptop (Apple M-series, no bounds checks,
# 2026-12-13). They need refreshing only when the groups come out badly unbalanced.
const TEST_FILES = [testfile("horizon_bc_tests", 144),
                    testfile("diagnostics_tests", 59),
                    testfile("coupled_tests", 61),
                    testfile("binary_tests", 6),
                    testfile("constraints_tests", 88),
                    testfile("adaptive_tests", 151),
                    testfile("matfree_tests", 108),
                    testfile("io_tests", 20)]

# A group lighter than a minute of weight is not worth a process, since each pays the
# shared compilation again (the shared module's default). `XCTS_TEST_GROUPS` sets the number
# of groups by hand.
const GROUP_SECONDS = 60
