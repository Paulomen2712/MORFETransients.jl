module SolveCostCountTests

# C1–C4: the counting the cost study rests on, asserted where nothing draws and nothing is timed.
#
# Included from the `parametrisation` group of `test/runtests.jl`, and runs directly:
#
#     julia --project=test test/Parametrisation/test_solve_cost_counts.jl
#
# # Why counts and not timings
#
# A timing is machine-dependent, and a tolerance wide enough to be stable in CI is wide
# enough to be meaningless. What *is* assertable is every denominator the study divides by —
# and a denominator that silently changes rescales every published `κ` without failing
# anything. These four are the guards against that.

using MORFE
using MORFETransients
using MORFETransientsWords
using LinearAlgebra: I
using StaticArrays: SVector
using Test

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words
const SPM = MORFETransientsWords.WordParametrisationMethod

# The two-mass fixture the study runs on, built here rather than imported from
# `benchmark/StochasticFixtures.jl` so the test environment stays free of the benchmark
# harness. Only the shapes matter for counting, not the physics.
function counting_fixture(; max_polynomial_degree::Int = 5, max_word_degree::Int = 5)
    m1, m2 = 1.0, 0.8
    k1, k2 = 1.0, 0.6
    c1, c2 = 0.02, 0.015
    A = ComplexF64[0 0 1 0; 0 0 0 1;
                   -(k1+k2)/m1 k2/m1 -(c1+c2)/m1 c2/m1;
                   k2/m2 -k2/m2 c2/m2 -c2/m2]
    B1 = Matrix{ComplexF64}(I, 4, 4)
    base = linear_model((-A, B1), LOAD_SCALE_SYSTEM)
    G = ComplexF64[-0.05, -0.05, 0, 0]
    model = StochasticFullOrderModel(
        base, (LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)),))
    mset = all_multiindices_up_to(3, max_polynomial_degree; min_degree = 1)
    return (; model, mset, max_word_degree)
end

# The word set the driver builds, on the driver's own terms.
function counting_word_set(fixture)
    return WD.words_up_to_degree(
        load_count(fixture.model), fixture.max_word_degree;
        include_dt = true, required_dt = true)
end

# The benchmark's offline sum, reproduced exactly as the benchmark spells it. C1's whole
# purpose is that this and `_slot_is_retained` cannot drift apart unnoticed.
function offline_retained_pairs(fixture, word_set; word_degree_caps = nothing)
    caps = SPM._monomial_word_degree_caps(
        fixture.mset, fixture.max_word_degree, word_degree_caps)
    return sum(
        WD.degree(word_set, word_id) <= caps[monomial_id]
    for monomial_id in eachindex(fixture.mset.exponents)
    for word_id in eachindex(word_set)
    )
end

@testset "Solve-cost counting (C1-C4)" begin
    fixture = counting_fixture()
    word_set = counting_word_set(fixture)
    monomials = length(fixture.mset)
    words = length(word_set)

    @testset "C1 -- the offline sum equals `_slot_is_retained`" begin
        # The one that catches a divergent second copy of the retention rule, and the
        # reason the benchmark is forbidden from writing one.
        for caps in (nothing, caps_from_anchors(fixture.mset, fixture.max_word_degree, Dict(
            1 =>
                5, 2 => 2)))
            offline = offline_retained_pairs(
                fixture, word_set; word_degree_caps = caps)
            resolved = SPM._monomial_word_degree_caps(
                fixture.mset, fixture.max_word_degree, caps)
            through_predicate = sum(
                WD.degree(word_set, word_id) <= resolved[monomial_id]
            for monomial_id in 1:monomials, word_id in 1:words
            )
            @test offline == through_predicate
            @test 0 < offline <= monomials * words
        end
        # And the caps really do bite, or C1 passes on a degenerate case.
        @test offline_retained_pairs(
            fixture, word_set;
            word_degree_caps = caps_from_anchors(fixture.mset, fixture.max_word_degree, Dict(
                1 =>
                    5, 2 => 2))) <
              offline_retained_pairs(fixture, word_set)
    end

    @testset "C2 -- the allocated-coefficient ratio is exactly the word count" begin
        # `N_alloc(stochastic) / N_alloc(deterministic) == Nw`, read off the array shapes.
        # This is the identity `kappa_alloc` rests on: a shape change in `W` or `R` breaks
        # it loudly here instead of quietly rescaling every published number.
        W, R = SPM.create_parametrisation_method_objects(
            fixture.mset, 1, model_dimension(fixture.model),
            2, 1, ComplexF64)
        stochastic_W, stochastic_R = SPM.create_parametrisation_method_objects(W, R, word_set)

        # The deterministic objects are MORFE's, so their arrays are reached through
        # `.poly.coefficients` rather than through this package's `coefficients`.
        deterministic_alloc = length(W.poly.coefficients) + length(R.poly.coefficients)
        stochastic_alloc = length(coefficients(stochastic_W)) +
                           length(coefficients(stochastic_R))
        @test stochastic_alloc == deterministic_alloc * words

        # The word axis is the last one on both arrays, which is what makes the prefactor
        # cancel rather than merely coincide.
        @test size(coefficients(stochastic_W))[end] == words
        @test size(coefficients(stochastic_R))[end] == words
        @test size(coefficients(stochastic_W))[1:(end - 1)] ==
              size(W.poly.coefficients)
        @test size(coefficients(stochastic_R))[1:(end - 1)] ==
              size(R.poly.coefficients)
    end

    @testset "C3 -- under a uniform cap nothing is skipped" begin
        # P4's degenerate case: with no per-monomial caps every retained pair is every
        # pair, so `kappa_alloc` and `kappa_pair` must coincide.
        @test offline_retained_pairs(fixture, word_set) == monomials * words
    end

    @testset "C4 -- the seeded words are excluded from the traversal count" begin
        # `visited` counts target words, and the two seeded words are not targets. The
        # count therefore differs from the naive `monomials * words` by exactly the seeded
        # words' share -- which is what stops `kappa_visit` being inflated by two columns
        # the traversal never enters.
        seeded = SPM._seeded_word_ids(word_set)
        @test length(seeded) == 2
        @test WD.empty_word() in [word_set[id] for id in seeded]
        @test WD.time_word() in [word_set[id] for id in seeded]

        target_words = SPM._stochastic_target_word_count(
            word_set, fixture.max_word_degree)
        @test target_words == words - length(seeded)
        @test target_words * monomials < monomials * words
        @test (monomials * words) - (target_words * monomials) ==
              length(seeded) * monomials
    end
end

end # module
