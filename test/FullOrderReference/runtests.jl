# The second-order full-order reference, five tests.
#
# Runs under `Pkg.test()` through `test/runtests.jl`, and standalone as
#
#     julia --project=test test/FullOrderReference/runtests.jl
#
# The standalone form is the one to iterate with: the five files below take a few seconds
# together, and the full suite takes ten minutes.

using MORFE
using MORFETransients
using Test
using Random
using LinearAlgebra
using SparseArrays
using StaticArrays

if !isdefined(Main, :MLM)
    include(joinpath(@__DIR__, "..", "CorePreamble.jl"))
end

using MORFE.FullOrderModel: NthOrderModel
using MORFETransients: max_degree   # not exported; first_order_heun.jl needs it (repaired 13 December: the group did not run)
using MORFETransients.StochasticModel: _phi1   # the oracle below calls it (as the library's TestEvaluators.jl imports it)
# fixtures.jl builds the exact filter with the library's test oracle, which nothing else loads in the package's suite
isdefined(Main, :LinearModalClosure) ||
    include(joinpath(@__DIR__, "..", "..", "lib", "MORFETransientsWords", "test", "Support", "LinearModalClosure.jl"))

include(joinpath(@__DIR__, "fixtures.jl"))
include(joinpath(@__DIR__, "first_order_heun.jl"))

@testset "Second-order full-order reference" begin
    include(joinpath(@__DIR__, "test_second_order_reference.jl"))
    include(joinpath(@__DIR__, "test_additive_filter.jl"))
    include(joinpath(@__DIR__, "test_multiplicative_stratonovich.jl"))
    include(joinpath(@__DIR__, "test_midpoint_fallback.jl"))
    include(joinpath(@__DIR__, "test_sparse_beam_energy.jl"))
end
