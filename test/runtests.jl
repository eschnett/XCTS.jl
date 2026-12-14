# The test suite (TreeAMR's TESTING.md has the rules; "Tests" in CODE.md what is in which
# tier). With no arguments it runs the files of this run's tier, `XCTS_TEST_TIER` (`quick`
# unless set; `gate`, `full`), split over as many processes as the core budget allows,
# `TREE_TEST_CORES` (3 unless set), holding the machine-wide test lock. With test file names
# as arguments it runs those, in this process:
#
#     julia --project=. test/runtests.jl coupled_tests matfree_tests
#
# which is also how each process of the suite is started. `TREE_TEST_VERBOSE=1` prints every
# testset's time.
#
# The shared test code, `TreeTests`, is a copy of TreeAMR's (`test/shared/TreeTests.jl` says
# why and from which commit).

using Test

include(joinpath(@__DIR__, "shared", "TreeTests.jl"))
using .TreeTests

const TIER = set_tier!("XCTS")
include("test_groups.jl")

const VERBOSE = get(ENV, "TREE_TEST_VERBOSE", "") == "1"

const START = time()
const PASSED = Ref(false)

if isempty(ARGS)
    # The suite: this process starts the others and waits for them.
    const PLAN = suite_plan(tier_files(TEST_FILES); group_seconds = GROUP_SECONDS)
    const NPROCESSES = suite_processes(PLAN)
    @info "Running the $TIER tier of the tests in $(length(PLAN.groups)) process(es) " *
          "of $(PLAN.threads) thread(s), on a budget of $(PLAN.budget) cores"
    try
        with_test_lock() do
            @testset "XCTS.jl" begin
                @testset "Every test file is in a tier" begin
                    # A file that `TEST_FILES` does not name runs in no tier, and nothing
                    # else would notice.
                    @test isempty(unlisted_test_files(TEST_FILES, @__DIR__))
                end
                run_suite(PLAN, @__FILE__)
            end
        end
        PASSED[] = true
    finally
        report_left_out(; files = left_out_files(TEST_FILES))
        println("\nAt most $NPROCESSES test process(es) at a time.")
        report_outcome("XCTS", PASSED[], time() - START)
    end
else
    using XCTS

    const SELECTED = selected_test_files(TEST_FILES, ARGS)
    @info "Running $(length(SELECTED)) test file(s) in the $TIER tier on " *
          "$(Threads.nthreads()) thread(s)"

    try
        with_test_lock() do
            @testset verbose = VERBOSE "XCTS.jl" begin
                for file in SELECTED
                    timed(file) do
                        include("$file.jl")
                    end
                end
            end
        end
        PASSED[] = true
    finally
        report_times()
        report_left_out()
        report_outcome("XCTS", PASSED[], time() - START)
    end
end
