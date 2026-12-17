module Example07Tests

# The dense validation behind demo 07.
#
# **This is the only quantitative theory-versus-measurement comparison in the repository**,
# and it is the one every other page's convergence claim is read against: measured `Emax`
# against the predicted `μ^{K+1}/(K+1)!` at six word-degree rungs and three horizons, on a
# scalar Ornstein–Uhlenbeck process with a closed form.
#
# It needs **no solver and no model**. The expansion is a contraction of iterated integrals
# against `(-λ)^k σ`, the reference is the exact piecewise-linear flow on the same
# increments, and both are written out here rather than imported — so a defect in the solve
# cannot make this test pass and a defect here cannot be mistaken for one in the solve.
#
# # What is asserted, and what is deliberately not
#
# The **regime structure** is asserted exactly, because it is what the page claims and what
# every other page cites:
#
#   μ ≈ 0.1   the error falls at every rung
#   μ ≈ 1     the error falls at every rung, over several decades
#   μ ≈ 10    the error *rises* at every rung
#
# The **ratio to the predicted `ε_K`** is asserted as a band, not as a value. `ε_K` is the
# tail of a series whose leading term it is; the measured error carries a
# realisation-dependent constant of order one in front of it, and pinning that constant
# would be pinning this seed's Brownian path rather than the theory. The band is what the
# theory actually claims: the same order of magnitude, at every rung, over four decades of
# `ε_K`.
#
# The **rung spacing** `ε_{K+1}/ε_K = μ/(K+2)` is asserted the same way and for the same
# reason.

using LinearAlgebra
using Random
using Test

using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words

# The page's own parameters. `T = 10` with `λ = 1` puts the three horizons at `μ = 0.1`,
# `1` and `10`, which are demo 07's three regimes exactly.
const LAMBDA = 1.0
const SIGMA = 1.0
const T = 10.0
const DT = 0.001
const HORIZONS = (0.1, 1.0, 10.0)
const DEGREES = (1, 3, 5, 7, 9, 11)
const SEED = 20250815

taps(degree) = (degree - 1) ÷ 2
sample(horizon) = round(Int, horizon / DT) + 1
mu(horizon) = LAMBDA * horizon
epsilon(K, horizon) = mu(horizon)^(K + 1) / factorial(K + 1)

# The exact flow of `dy = -λ y dt + σ dX` when `X` is the piecewise-linear path through the
# stored increments — which is the path the signature machinery reads. Anything else would
# measure the Wong–Zakai gap instead of the truncation, and the truncation is the subject.
function exact_response(increments, dt)
    decay = exp(-LAMBDA * dt)
    gain = SIGMA * (1 - decay) / LAMBDA
    y = zeros(size(increments, 2) + 1)
    for step in axes(increments, 2)
        y[step + 1] = decay * y[step] + gain * (increments[2, step] / dt)
    end
    return y
end

@testset "Example 07 — word-length convergence against a closed form" begin
    rng = MersenneTwister(SEED)
    n_steps = round(Int, T / DT)
    increments = zeros(2, n_steps)
    increments[1, :] .= DT
    increments[2, :] .= sqrt(DT) .* randn(rng, n_steps)

    # `window_signatures` with `restart_steps = n_steps` is one continuous chart over the
    # whole record -- the same object `examples/common/`'s `signature_history` builds, taken
    # from the package directly so this test needs nothing from the examples layer.
    signatures(set) = window_signatures(
        increments, SignaturePlan(set); restart_steps = n_steps)

    words = WD.words_up_to_degree(1, maximum(DEGREES))
    history = signatures(words)
    family_id(k) = WD.find_in_set(words, Word(1, ntuple(_ -> 0, k)...))
    family = [real.(view(history, family_id(k), :)) for k in 0:taps(maximum(DEGREES))]

    reference = exact_response(increments, DT)
    expansion(degree) = sum(
        (-LAMBDA)^k * SIGMA * family[k + 1] for k in 0:taps(degree))

    function emax(degree, horizon)
        last = sample(horizon)
        scale = maximum(abs, view(reference, 1:last))
        gap = maximum(abs, view(expansion(degree), 1:last) .- view(reference, 1:last))
        return gap / scale
    end

    errors = Dict((degree, horizon) => emax(degree, horizon)
    for degree in DEGREES, horizon in HORIZONS)

    @testset "the word set is what the grading says it is" begin
        # `Word(1, 0^k)` costs `1 + 2k` under the parabolic grading, so a cap of `d` admits
        # `k ≤ (d-1)/2` taps. That arithmetic is the page's whole abscissa.
        for degree in DEGREES
            word = Word(1, ntuple(_ -> 0, taps(degree))...)
            @test word_degree(word, default_letter_weights(1)) <= degree
            deeper = Word(1, ntuple(_ -> 0, taps(degree) + 1)...)
            @test word_degree(deeper, default_letter_weights(1)) > degree
            @test !isnothing(WD.find_in_set(WD.words_up_to_degree(1, degree), word))
            @test isnothing(WD.find_in_set(WD.words_up_to_degree(1, degree), deeper))
        end
    end

    @testset "truncating the word set does not change a retained integral" begin
        # Chen's relation computes each word's integral from its own prefix and nothing
        # else, so `J_(1,0^k)` cannot depend on what else the set carries. This is what
        # licenses the page computing one history at the largest cap and reading every rung
        # off it.
        small = WD.words_up_to_degree(1, 5)
        small_history = signatures(small)
        for k in 0:taps(5)
            @test family[k + 1] ≈ real.(view(small_history,
                WD.find_in_set(small, Word(1, ntuple(_ -> 0, k)...)), :))
        end
    end

    @testset "the three regimes, exactly as the page claims them" begin
        # μ ≈ 0.1 and μ ≈ 1: monotone decrease at every rung.
        for horizon in (0.1, 1.0)
            rungs = [errors[(degree, horizon)] for degree in DEGREES]
            @test issorted(rungs; rev = true)
            @test all(>(0), rungs)
        end
        # And μ = 1 spans several decades over the six rungs, which is the difference
        # between "converges" and "converges usefully".
        span = errors[(first(DEGREES), 1.0)] / errors[(last(DEGREES), 1.0)]
        @test span > 1.0e3

        # μ ≈ 10: monotone *increase*. This is the row that makes the table a diagnosis
        # rather than a demonstration, and it is why every other page reports its own `μ`.
        rising = [errors[(degree, 10.0)] for degree in DEGREES]
        @test issorted(rising)
        @test last(rising) > 100 * first(rising)
        # Past `Emax = 1` the expansion is further from the truth than zero is.
        @test errors[(last(DEGREES), 10.0)] > 1
    end

    @testset "the measured error tracks the predicted tail, to a constant" begin
        # The claim is the *shape*, not the value: `ε_K` is the leading term of the tail and
        # the measured error carries a realisation-dependent constant in front of it.
        # Asserting the constant would pin this seed's path; asserting the band is what the
        # theory says. Every rung, every horizon, over four decades of `ε_K`.
        for horizon in HORIZONS, degree in DEGREES

            ratio = errors[(degree, horizon)] / epsilon(taps(degree), horizon)
            @test 1.0e-3 < ratio < 1.0
        end
        # And the constant is *stable* within a horizon — it does not drift by orders of
        # magnitude across the rungs, which is what "tracks" means.
        for horizon in HORIZONS
            ratios = [errors[(degree, horizon)] / epsilon(taps(degree), horizon)
                      for degree in DEGREES]
            @test maximum(ratios) / minimum(ratios) < 40
        end
    end

    @testset "rung spacing follows mu/(K+2)" begin
        # `ε_{K+1}/ε_K = μ/(K+2)` exactly, by construction. The measured spacing follows it
        # to the same order — and at `μ = 10` that ratio exceeds one, which is the same
        # statement as the rising column above, read one rung at a time.
        for horizon in HORIZONS
            for index in 1:(length(DEGREES) - 1)
                K = taps(DEGREES[index])
                measured = errors[(DEGREES[index + 1], horizon)] /
                           errors[(DEGREES[index], horizon)]
                predicted = mu(horizon) / (K + 2)
                @test 0.1 < measured / predicted < 10
                # The sign of the claim, which is what the page's three verdicts print.
                @test (measured > 1) == (horizon == 10.0)
            end
        end
    end

    @testset "the reference is the exact flow, not an integrator" begin
        # One step of the closed form, checked against its own definition. If this drifts,
        # every error above is measured against the wrong thing and the whole page is a
        # comparison of two approximations.
        decay = exp(-LAMBDA * DT)
        gain = SIGMA * (1 - decay) / LAMBDA
        @test reference[1] == 0
        @test reference[2] ≈ gain * (increments[2, 1] / DT)
        @test reference[3] ≈ decay * reference[2] + gain * (increments[2, 2] / DT)
        # It decays: with the driving switched off the response would fall by `e^{-λ dt}`
        # per step, which is the only dynamics in the model.
        @test 0 < decay < 1
    end
end

end # module
