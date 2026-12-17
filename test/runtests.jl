using MORFE
using MORFETransients
using Test
using Random
using LinearAlgebra
using SparseArrays

# The core package's tests. By default the core suite,
# test/core/runtests.jl: the product chart, its letters and hits, the kernel-route fit, the full-order reference, statistics.
#     julia --project=test test/runtests.jl                        the core suite (the arch regression skipped)
#     FEM_GATES=1 julia --project=examples test/runtests.jl        with the arch regression (mesh operators)
#     julia --project=test test/runtests.jl slow                   plus the full-order reference's slow files
# The word axis's tests are the extension's: lib/MORFETransientsWords/test/runtests.jl.
const RUN_SLOW = "slow" in ARGS || get(ENV, "SLOW_TESTS", "0") == "1"
# the identification's steps (test/fit_steps, Chapter 7): on request only, and then alone
#     julia --project=test test/runtests.jl fit
const RUN_FIT = "fit" in ARGS
RUN_FIT && include("fit_steps/runtests.jl")
# the functions behind the results that had no test (test/results_tests): on request only, and then alone
#     julia --project=test test/runtests.jl results
const RUN_RESULTS = "results" in ARGS
RUN_RESULTS && include("results_tests/runtests.jl")
if !RUN_FIT && !RUN_RESULTS
    include("core/runtests.jl")
    RUN_SLOW && @testset "Core, slow" begin
        include("FullOrderReference/runtests.jl")
    end
end # !RUN_FIT && !RUN_RESULTS
