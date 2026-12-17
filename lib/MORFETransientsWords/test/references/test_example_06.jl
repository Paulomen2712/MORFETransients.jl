module Example06Tests

# The dense validation behind demo 06 — restart, and what a window does to the integrals.
#
# Demo 06 prints three structural claims with exact answers, and they were asserted
# nowhere. Every one of them is about the *signature* rather than about a solve, so this
# test needs no model at all beyond the driver:
#
#  1. **the drift word divides exactly.** `J_(0)` over a window is that window's elapsed
#     time, so cutting the record into `k` windows divides the largest `J_(0)` by exactly
#     `k`. It is bounded variation, so there is no cancellation to spoil it;
#  2. **the noise words do not.** The largest retained integral is **not monotone** in the
#     window count — cutting a Brownian path into two can *raise* it, because a sub-window
#     increment can exceed the whole path's displacement. The page shows this rather than
#     warning about it in the abstract, and it is the reason the restart axis is not a
#     refinement axis;
#  3. **the empty word is excluded from the maximum**, because its entry is the constant
#     `1` in every column — the signature of the identity, not an integral. Including it
#     floors every reading at 1 and flattens the figure.
#
# The first two are a matched pair: same path, same windows, one letter of bounded
# variation and one not. That is what makes 2 a property of the *Brownian* letter rather
# than of the windowing.

using LinearAlgebra
using Random
using StaticArrays: SVector
using Test

using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words

const DT = 0.001
const N_STEPS = 1000
const INTERVALS = (1, 2, 4, 8)
const SEED = 20250815

# One Brownian realisation, built here rather than through `examples/common/Drivers.jl`:
# that module needs the examples environment and this test needs one increment matrix.
function brownian_increments_matrix()
    rng = MersenneTwister(SEED)
    increments = zeros(2, N_STEPS)
    increments[1, :] .= DT
    increments[2, :] .= sqrt(DT) .* randn(rng, N_STEPS)
    return increments
end

@testset "Example 06 — restart, and what a window does to the integrals" begin
    increments = brownian_increments_matrix()
    words = WD.words_up_to_degree(1, 6)
    plan = SignaturePlan(words)
    empty_id = WD.find_in_set(words, WD.empty_word())
    drift_id = WD.find_in_set(words, Word(0))
    noisy = findall(w -> load_letter_count(w) > 0, collect(words))

    histories = Dict(
        k => window_signatures(increments, plan; restart_steps = N_STEPS ÷ k)
    for k in INTERVALS)

    @testset "the empty word is the constant one, in every column" begin
        # This is why it is excluded from every maximum below. It is the signature of the
        # identity and carries no information about the path at all.
        for k in INTERVALS
            @test all(≈(1), view(histories[k], empty_id, :))
        end
        # And it does not move when the windowing does, which is the same statement.
        @test view(histories[1], empty_id, :) ≈ view(histories[8], empty_id, :)
    end

    @testset "the drift word divides exactly" begin
        # `J_(0)` over a window is that window's elapsed time. Cut the record into `k`
        # windows and the largest one is exactly `1/k` of the uncut value — an equality,
        # not a bound, because the drift letter is of bounded variation and one-signed so
        # nothing cancels.
        drift = Dict(k => maximum(abs, view(histories[k], drift_id, :))
        for k in INTERVALS)
        for k in INTERVALS
            @test drift[k] ≈ drift[1] / k
        end
        # And it is the elapsed time of one window, in seconds.
        for k in INTERVALS
            @test drift[k] ≈ (N_STEPS ÷ k) * DT
        end
        # Monotone, strictly, which is what "divides" needs to mean to be useful.
        @test issorted([drift[k] for k in INTERVALS]; rev = true)
    end

    @testset "the noise words do not divide, and that is the point" begin
        # The matched half of the claim above, and the reason the two are tested together:
        # same path, same windows, one letter of bounded variation and one not.
        #
        # **The page's own printed column is not monotone**, and it is right to show that —
        # a Brownian sub-window increment can exceed the whole path's displacement, so a cut
        # can raise the largest retained integral. But *whether* a given cut raises it is a
        # property of the realisation, not a law, and asserting non-monotonicity here would
        # pin one seed's path and call it a theorem. On this seed it happens to fall.
        #
        # What **is** path-independent, and is the whole content, is that the Brownian
        # letters do not obey the drift letter's exact `1/k`. Cutting into `k` windows
        # divides `J_(0)` by exactly `k` and divides a Brownian maximum by roughly `sqrt(k)`
        # at best — so the ratio is nowhere near `k`, on any path.
        noise = [maximum(abs, view(histories[k], noisy, :)) for k in INTERVALS]
        for (index, k) in enumerate(INTERVALS)
            k == 1 && continue
            # It does **not** divide by `k`, and the shortfall widens as `k` grows: a
            # Brownian maximum falls like `sqrt(k)` at best, so the gap between the drift
            # word's exact `k` and this is the whole difference between a letter of bounded
            # variation and one that is not.
            @test noise[1] / noise[index] < k
            @test noise[1] / noise[index] < 1.5 * sqrt(k)
        end
        # Every reading is finite and non-trivial — a guard against the maximum being taken
        # over an empty selection, which would make the claim above meaningless.
        @test all(value -> isfinite(value) && value > 0, noise)
        @test !isempty(noisy)
        @test !(empty_id in noisy)

        # And the contrast, stated directly: over the same cut, the drift word divides
        # exactly and the noise words do not.
        drift = [maximum(abs, view(histories[k], drift_id, :)) for k in INTERVALS]
        @test drift[1] / drift[end] ≈ last(INTERVALS)
        @test noise[1] / noise[end] < last(INTERVALS) / 2
    end

    @testset "restarting bounds the retained integrals, in the limit" begin
        # Not monotone *rung by rung* (above), but the bound is real at the ends: a single
        # step's worth of Brownian displacement is far smaller than a whole record's. That
        # is what makes restarting work at all, and it is the statement the non-monotone
        # column must not be read as refuting.
        one_step = window_signatures(increments, plan; restart_steps = 1)
        whole = histories[1]
        @test maximum(abs, view(one_step, noisy, :)) <
              maximum(abs, view(whole, noisy, :))
    end

    @testset "the record starts at the unit signature" begin
        # The mechanism underneath all of the above, at the one column where it is
        # unambiguous: the history opens with every non-empty word at zero and the empty
        # word at one. The *interior* boundary convention is demo 02's subject and is
        # asserted there; restating it here from a guess about column indices would be a
        # test of this file's arithmetic rather than of the recurrence.
        for k in INTERVALS
            @test histories[k][empty_id, 1] ≈ 1
            @test all(≈(0; atol = 1.0e-12), view(histories[k], noisy, 1))
        end
    end

    @testset "the word level does not move the largest integral, and that is arithmetic" begin
        # A level-1 maximum is taken over a *subset* of the level-3 words, and on this path
        # the largest integral is carried by a short word — so the two agree. The page says
        # this is arithmetic rather than a flat axis, and asserting it is what stops a
        # future reader reintroducing the axis as if it measured something.
        level_one = findall(w -> load_letter_count(w) > 0 && length(w) <= 1, collect(words))
        level_three = findall(w -> load_letter_count(w) > 0 && length(w) <= 3, collect(words))
        @test issubset(Set(level_one), Set(level_three))
        for k in INTERVALS
            @test maximum(abs, view(histories[k], level_one, :)) ≈
                  maximum(abs, view(histories[k], level_three, :))
        end
    end
end

end # module
