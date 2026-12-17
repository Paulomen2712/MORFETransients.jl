module Example02Tests

# Chen's identity, behind demo 02.
#
# The page's subject is that a signature over a long interval is the *product* of signatures
# over its pieces, and that a restart is that identity used deliberately. Both are exact
# algebraic statements about the piecewise-linear path the increments define, so both are
# asserted here to roundoff rather than to a tolerance chosen by eye.
#
# Built from the package directly -- `window_signatures`, `SignaturePlan` -- so this test
# needs nothing from the examples layer and a defect in `examples/common/` cannot make it
# pass or fail.

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words
const SEED = 20250815

function increments_for(n_steps, dt; channels = 1, seed = SEED)
    rng = MersenneTwister(seed)
    inc = zeros(channels + 1, n_steps)
    inc[1, :] .= dt
    for c in 1:channels
        inc[c + 1, :] .= sqrt(dt) .* randn(rng, n_steps)
    end
    return inc
end

@testset "Example 02 — signatures and Chen's identity" begin
    dt, n_steps = 0.01, 100
    words = WD.words_up_to_level(1, 3)
    plan = SignaturePlan(words)
    inc = increments_for(n_steps, dt)

    @testset "the unit signature is the multiplicative identity" begin
        unit = unit_signature(ComplexF64, words)
        @test unit[WD.EMPTY_WORD_ID] == 1
        @test all(iszero, unit[2:end])
        @test sum(unit) == 1

        other = straight_segment_signature!(
            Vector{ComplexF64}(undef, length(words)), ComplexF64[0.01, 0.2], plan)
        left = chen_concatenate!(
            Vector{ComplexF64}(undef, length(words)), unit, other, plan)
        right = chen_concatenate!(
            Vector{ComplexF64}(undef, length(words)), other, unit, plan)
        @test left ≈ other
        @test right ≈ other
    end

    @testset "the drift word integrates elapsed time exactly" begin
        history = window_signatures(inc, plan; restart_steps = n_steps)
        drift = WD.find_in_set(words, Word(0))
        # `J_(0)` over `[0,t]` is `t`, so the last column is the whole horizon.
        @test real(history[drift, end])≈dt * n_steps rtol=1e-12
        # And it is exactly linear in the sample index, because every step is `dt`.
        for k in (1, 25, 50, 100)
            @test real(history[drift, k + 1])≈k * dt rtol=1e-12
        end
    end

    @testset "the one-letter noise word is the Brownian increment itself" begin
        history = window_signatures(inc, plan; restart_steps = n_steps)
        noise = WD.find_in_set(words, Word(1))
        @test real(history[noise, end])≈sum(inc[2, :]) rtol=1e-12
    end

    # (Chen across a split: "Chen composition across a split" in StratonovichPolynomials/test_stratonovich_polynomials.jl, mixed
    # words and a composition written in the test, and test_window_signatures.jl's complete-path oracle, which sees a wrong
    # chen_concatenate! order; the check here, with chen_concatenate! on both sides, was removed)

    @testset "a restart resets the signature and nothing else" begin
        restart_steps = 25
        restarted = window_signatures(inc, plan; restart_steps = restart_steps)
        drift = WD.find_in_set(words, Word(0))
        # Each window accumulates its own elapsed time and no more, so the drift word is
        # the window length rather than the horizon -- the exact quantity a restart divides.
        @test real(restarted[drift, restart_steps + 1])≈restart_steps * dt rtol=1e-12
        # The column just after an interior boundary carries exactly one step.
        after = restarted[:, restart_steps + 2]
        one_step = window_signatures(
            inc[:, (restart_steps + 1):(restart_steps + 1)], plan; restart_steps = 1)[:, end]
        @test after ≈ one_step
        # Before the first restart nothing has changed (a restarted integral can be the larger one).
        global_history = window_signatures(inc, plan; restart_steps = n_steps)
        @test restarted[:, 1:(restart_steps + 1)] ≈ global_history[:, 1:(restart_steps + 1)]
    end

    @testset "truncating the word set does not move a retained entry" begin
        # Chen computes each word from its own prefix, so a word's integral cannot depend on
        # what else the set carries. This is what licenses solving once at the largest cap.
        big = WD.words_up_to_level(1, 4)
        big_history = window_signatures(inc, SignaturePlan(big); restart_steps = n_steps)
        small_history = window_signatures(inc, plan; restart_steps = n_steps)
        for w in collect(words)
            isempty(w) && continue
            @test real(big_history[WD.find_in_set(big, w), end]) ≈
                  real(small_history[WD.find_in_set(words, w), end]) rtol=1e-12
        end
    end
end

end # module
