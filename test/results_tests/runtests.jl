# test/results_tests/runtests.jl — tests for the functions behind the thesis's results that had none:
# Appendix D.6's moments from the words (`word_moments`, Example "Mean and variance of a chain without sampling") and the fit's untested pieces (the walk over
# the number of pairs, the default candidates, the delay rule, Student's quantile, the record shares, the trimming, `predict`), the
# exact step weights of the convolutions and the swimmer's model. Not in the package's default run. On request:
#     julia --project=test test/runtests.jl results          from the package's runner
#     julia --project=test test/results_tests/runtests.jl    alone
using Test, LinearAlgebra, Random, Statistics, MORFETransients
@testset "Results' functions (Part C, 27 Nov)" begin
    for f in (joinpath(@__DIR__, "..", "Statistics", "test_word_moments.jl"),
        joinpath(@__DIR__, "test_results_functions.jl"))
        t0 = time()
        include(f)
        @info "results_tests: $(basename(f)) done in $(round(time() - t0; digits = 1)) s"
    end
end
