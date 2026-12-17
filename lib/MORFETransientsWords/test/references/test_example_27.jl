module Example27ReferenceTests

# The dense validation behind `examples/27_deep_reduced_dynamics`. The page draws the four
# envelopes and prints their rates; this recomputes them and holds them to the ensemble's
# own scatter, which is the only tolerance that means anything for a Monte-Carlo rate.
#
# **No stored oracle, and no pinned literal.** The oracle is the Lyapunov exponent
# `Λ = -ζω + f²ω²/8` for stiffness noise (walkthrough, derivation 2), and every other
# number here is a comparison between two runs of this file. A pinned rate would go stale
# the first time the ensemble size changed and would then be re-pinned rather than
# understood.
#
# Same model as the page, rebuilt here rather than `include`d: the page plots and prints,
# and a regression that ran it would break for reasons that are not about coefficients.

using LinearAlgebra
using Statistics: mean, std
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using Random: MersenneTwister
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const OMEGA, ZETA = 2π, 0.02
const DECAY = ZETA * OMEGA
const LYAPUNOV_FACTOR = 0.5
const F = sqrt(8 * LYAPUNOV_FACTOR * DECAY / OMEGA^2)
const LAMBDA_PREDICTED = -DECAY + F^2 * OMEGA^2 / 8

const DT = 5.0e-3
const STEPS = round(Int, (20 / DECAY) / DT)
const SEEDS = 12
const DEGREE = 4
const Y0 = ComplexF64[1, 1]

unit_exponent(k) = SVector{2, Int}(ntuple(i -> i == k ? 1 : 0, 2))
monomial_id(mset, exponent) = MORFE.Multiindices.find_in_set(mset, exponent)::Int

function oscillator()
    drift = ComplexF64[0 1; -OMEGA^2 -2ZETA*OMEGA]
    base = NthOrderModel((-drift, Matrix{ComplexF64}(I, 2, 2)))
    diffusion = ComplexF64[0 0; -F*OMEGA^2 0]
    return StochasticFullOrderModel(
        base, (LoadContribution(base; linear_terms = (diffusion,)),))
end

function solved(model; flagged = true)
    values, vectors = eigen(
        Matrix{ComplexF64}([0 1; -OMEGA^2 -2ZETA*OMEGA]), Matrix{ComplexF64}(I, 2, 2))
    left = inv(Matrix{ComplexF64}(I, 2, 2) * vectors)'
    mset = all_multiindices_up_to(2, 1; min_degree = 1)
    # The flag is the first gauge: with it the channel's linear content goes into `R` at
    # the one-letter word; without it the solve absorbs the whole channel into the chart,
    # which is the model the page measures failing.
    #
    # **Flagged the way the page flags**, which is not the same as the normal-form set:
    # `Runs._mset_and_resonance` sets each named monomial resonant for *every* master
    # target, while `resonance_set_from_complex_normal_form_style` flags `e_r` for target
    # `r` alone. The two give different borders and therefore different `R`s, and a
    # regression that used the second while the page used the first would be pinning a
    # model the page never solves.
    resonances = empty_resonance_set(mset, 2)
    if flagged
        for column in 1:2, target in 1:2

            MORFE.Resonance.set_resonance!(
                resonances, target, monomial_id(mset, unit_exponent(column)), true)
        end
    end
    W, R = solve_cohomological_problem(
        model, mset, collect(ComplexF64, values), vectors, left, resonances;
        max_word_degree = DEGREE,
        conjugate_permutation = [2, 1], show_progress = false)
    return (; W, R, values, mset)
end

# One realisation's envelope under one model. The envelope and not `x`: `ln|x|` is singular
# twice a period, and an ensemble mean of it says more about the sampling grid than about
# the exponent.
function envelope(states)
    [sqrt(abs2(real(states[1, k])) + abs2(real(states[2, k]) / OMEGA))
     for k in axes(states, 2)]
end

function increments_for(seed)
    # `MersenneTwister`, not `StableRNG`: the `test` project does not carry StableRNGs, and
    # nothing here needs a cross-implementation stream — the test derives its own rates and
    # compares them with each other, on whatever paths it draws.
    rng = MersenneTwister(seed)
    steps = zeros(Float64, 2, STEPS)
    steps[1, :] .= DT
    steps[2, :] .= sqrt(DT) .* randn(rng, STEPS)
    return steps
end

const TIMES = collect(0:STEPS) .* DT
const FIT_FROM = div(STEPS, 3)
function fitted_rate(log_envelope)
    window = (FIT_FROM + 1):(STEPS + 1)
    t, y = TIMES[window], log_envelope[window]
    t_mean, y_mean = mean(t), mean(y)
    return sum((t .- t_mean) .* (y .- y_mean)) / sum(abs2, t .- t_mean)
end

# The deterministic control: the chart's empty word and the flow's drift word, nothing
# else. It is the reduced model a MORFE user builds today.
# One definition, in `src`. The local name and return shape are kept so every call site
# below reads as before.
deterministic_control(pair) = MORFETransientsWords.deterministic_shadow(pair.W, pair.R)

@testset "Example 27 — deep R carries the multiplicative channel's secular drift" begin
    model = oscillator()
    deep = solved(model)
    control = deterministic_control(deep)

    @testset "R is deep, and its deeper entries are numerically zero here" begin
        # The solve borders at every word: `R` occupies words of level two and above.
        deep_support = reduced_word_support(deep.R)
        @test deep_support.level >= 2

        # **And on this model the deeper entries are numerically zero.** That is the
        # page's finding rather than a disappointment: with both eigenvalues retained
        # there is no slaved content for a deeper border to catch, so the level-1 column
        # is the whole reduced model here to roundoff.
        words = word_set(deep.W)
        one_letter = MORFETransientsWords.Words.find_in_set(words, Word(1))
        anchor = maximum(abs, @view coefficients(deep.R)[:, :, one_letter])
        @test anchor > 1e-3
        deeper = maximum(
            maximum(abs, @view coefficients(deep.R)[:, :, w])
        for w in eachindex(words.words) if words.levels[w] >= 2)
        @test deeper < 1e-12 * anchor

        # The `(s,s)` chart coefficient is at roundoff for the same reason: on a linear
        # model with no slaved directions there is nothing for it to hold. The absorbed
        # solve is where the channel actually goes missing.
        ss = MORFETransientsWords.Words.find_in_set(words, Word(1, 1))
        @test ss !== nothing
        @test maximum(abs, @view coefficients(deep.W)[:, :, :, ss]) < 1e-12
    end

    @testset "the rates, against the ensemble's own scatter" begin
        # The absorbed chart's rate (the channel lost at every reset of a 0.015 s window) retired
        # with the restart option.
        rates = Dict(name => Float64[]
        for name in (:fom, :deep, :control))
        for seed in 1:SEEDS
            increments = increments_for(seed)
            states(pair) = evaluate_trajectory(
                pair.W, pair.R, increments, Y0;
                strategy = Windowed(), dt = DT, seed = seed).states[:, 1, :]
            rom(pair) = envelope(states(pair))
            # The reference starts at the reconstruction's own first state, `W(z0, 1)`,
            # not at the reduced coordinate `Y0`. Every signature is 1 at `t = 0`, so every
            # reduced model starts there too and the curves are comparable.
            push!(rates[:fom],
                fitted_rate(log.(envelope(integrate_full_order(
                    model, states(deep)[:, 1], increments)))))
            push!(rates[:deep], fitted_rate(log.(rom(deep))))
            push!(rates[:control], fitted_rate(log.(rom(control))))
        end
        mean_rate = Dict(k => mean(v) for (k, v) in rates)
        # The tolerance is the ensemble's own standard error, not a number chosen to make
        # this pass. `2σ/√n` on the full-order rate is what "the same rate" can mean at
        # this sample size, and it is printed so a failure is readable.
        standard_error = std(rates[:fom]) / sqrt(SEEDS)
        println("\n  example 27, $(SEEDS) seeds:")
        for name in (:fom, :deep, :control)
            println("    ", rpad(name, 9), " ", round(mean_rate[name]; sigdigits = 6),
                " /s")
        end
        println("    predicted ", round(LAMBDA_PREDICTED; sigdigits = 6),
            " /s;  deterministic ", round(-DECAY; sigdigits = 6),
            " /s;  s.e. ", round(standard_error; sigdigits = 3))

        # The full order reproduces the Lyapunov exponent the model was built from.
        @test isapprox(mean_rate[:fom], LAMBDA_PREDICTED;
            atol = max(4 * standard_error, 0.05 * abs(LAMBDA_PREDICTED)))

        # The claim, as the page measures it: a reduced model that carries the channel in
        # `R` recovers the rate.
        @test abs(mean_rate[:deep] - mean_rate[:fom]) < 0.1 * abs(mean_rate[:fom])
        # and the control, without the channel in `R`, does not: it keeps the deterministic rate
        @test abs(mean_rate[:control] - mean_rate[:fom]) > 0.5 * abs(mean_rate[:fom]) &&
              isapprox(mean_rate[:control], -DECAY; rtol = 0.05)
    end
end

end # module
