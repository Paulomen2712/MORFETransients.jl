module Example05Tests

# The dense validation behind demo 05 — the gauge, isolated.
#
# Demo 05 is the **controlled flags-only comparison** the whole set cites: one model, one
# realisation, one monomial, and the resonance flag on it set either way. Examples 22, 23, 24
# and 25 all appeal to it when they say a gauge choice caused something, so what it prints
# is load-bearing for four other pages and was asserted nowhere.
#
# Two models, and the pair is the point: `σz` multiplicative and `σ` additive through the
# frozen external coordinate. They share `λ`, `σ`, the monomial set and the driver, so any
# difference is attributable to the diffusion field or to the flag and to nothing else.
#
# # The claim, in one sentence
#
# **The flag decides where the noise lands, and it is a *conservation*: whatever leaves `R`
# arrives in `W`.** That is asserted here as an exact identity rather than as two numbers
# that happen to look complementary.

using LinearAlgebra
using StaticArrays: SVector
using Test

using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const MI = MORFE.Multiindices
const RES = MORFE.Resonance
const WD = MORFETransientsWords.Words

const LAMBDA = -0.5
const SIGMA = 0.3

# The page's fixture, rebuilt here rather than imported: `examples/common/` needs Plots and
# HDF5, and this test needs neither.
function fixture(; multiplicative::Bool, flagged::Bool)
    mset = all_multiindices_up_to(2, 3; min_degree = 1)
    linear_id = MI.find_in_set(mset, SVector(1, 0))
    scale_id = MI.find_in_set(mset, SVector(0, 1))
    base = linear_model(
        (fill(ComplexF64(-LAMBDA), 1, 1), Matrix{ComplexF64}(I, 1, 1)),
        LOAD_SCALE_SYSTEM)
    noise = multiplicative ?
            LoadContribution(base;
        linear_terms = (fill(ComplexF64(SIGMA), 1, 1),)) :
            LoadContribution(base; nonlinear_terms = (
        load_scale_channel(ComplexF64[1]),))
    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[LAMBDA], 1.0e-10; external_eigenvalues = ComplexF64[0])
    target_id = multiplicative ? linear_id : scale_id
    RES.set_resonance!(resonance_set, 1, target_id, flagged)
    return (; model = StochasticFullOrderModel(base, (noise,)),
        mset, resonance_set, linear_id, scale_id,
        eigenvalues = SVector{1, ComplexF64}(LAMBDA),
        modes = reshape(ComplexF64[1], 1, 1),
        left_modes = reshape(ComplexF64[1], 1, 1))
end

function solve(; multiplicative::Bool, flagged::Bool, word_degree::Int = 8)
    parts = fixture(; multiplicative, flagged)
    W, R = solve_cohomological_problem(
        parts.model, parts.mset, parts.eigenvalues,
        parts.modes, parts.left_modes, parts.resonance_set;
        max_word_degree = word_degree, show_progress = false)
    return (; W, R, parts)
end

# The one-letter noise word, which is where the whole comparison lives.
noise_word(W) = WD.find_in_set(word_set(W), Word(1))

@testset "Example 05 — the gauge, on one flag" begin
    @testset "the flag moves the noise between R and W, and conserves it" begin
        for multiplicative in (true, false)
            flagged = solve(; multiplicative, flagged = true)
            bare = solve(; multiplicative, flagged = false)
            target = multiplicative ? flagged.parts.linear_id : flagged.parts.scale_id
            word = noise_word(flagged.W)

            r_flagged = coefficients(flagged.R)[1, target, word]
            w_flagged = coefficients(flagged.W)[1, 1, target, word]
            r_bare = coefficients(bare.R)[1, target, word]
            w_bare = coefficients(bare.W)[1, 1, target, word]

            # Flagged: the noise is in the flow and the chart is clean.
            @test abs(r_flagged) > 1.0e-12
            @test isapprox(w_flagged, 0; atol = 1.0e-12)
            # Bare: exactly the other way round.
            @test isapprox(r_bare, 0; atol = 1.0e-12)
            @test abs(w_bare) > 1.0e-12

            # **The conservation.** Whatever leaves `R` arrives in `W`, to roundoff. This
            # is the identity the page shows as two printed rows, asserted as one equation
            # so that "the flag moved it" cannot degrade into "the two numbers happen to
            # look complementary".
            @test r_flagged ≈ w_bare
            # And on the multiplicative model the quantity moved is `σ` itself.
            multiplicative && @test r_flagged ≈ SIGMA
        end
    end

    @testset "the two resonance choices are genuinely different objects" begin
        # A guard against the flag silently not being read: if `set_resonance!` were a
        # no-op the two solves would agree everywhere, and every claim above would be
        # comparing a thing with itself.
        for multiplicative in (true, false)
            flagged = solve(; multiplicative, flagged = true)
            bare = solve(; multiplicative, flagged = false)
            @test coefficients(flagged.R) != coefficients(bare.R)
            @test coefficients(flagged.W) != coefficients(bare.W)
        end
    end

    @testset "the additive channel needs the external coordinate to have a monomial" begin
        # `e_σ` is what gives an additive field something for a flag to attach to. Without
        # the frozen external coordinate there is no such monomial and the gauge question
        # does not arise — which is the thing example 22's prose got wrong for a while.
        parts = fixture(; multiplicative = false, flagged = true)
        @test !isnothing(parts.scale_id)
        @test parts.mset[parts.scale_id] == SVector(0, 1)
        # And it is a *pure external* monomial: no master content at all.
        @test parts.mset[parts.scale_id][1] == 0
    end

    @testset "the drift word carries the flow, and nothing the gauge decides" begin
        # `Word(0)` is the deterministic drift slot, and it is **not** empty: at the linear
        # monomial it holds `λ`, which is the reduced flow `dz = λz dt` itself. That is
        # what belongs there and it is the same under both gauges — the flag decides a
        # *noise* coefficient and must not touch the drift.
        for multiplicative in (true, false)
            flagged = solve(; multiplicative, flagged = true)
            bare = solve(; multiplicative, flagged = false)
            drift = WD.find_in_set(word_set(flagged.W), Word(0))
            linear = flagged.parts.linear_id
            @test coefficients(flagged.R)[1, linear, drift] ≈ LAMBDA
            @test coefficients(bare.R)[1, linear, drift] ≈ LAMBDA
        end

        # At the pure external monomial it **is** zero, under both gauges and both models.
        # A non-zero constant reduced coefficient there would not be a gauge choice — it
        # would say the deterministic origin is not a fixed point, which is a different and
        # much worse fact.
        for multiplicative in (true, false), flagged in (true, false)

            out = solve(; multiplicative, flagged)
            drift = WD.find_in_set(word_set(out.W), Word(0))
            @test isapprox(
                coefficients(out.R)[1, out.parts.scale_id, drift], 0; atol = 1.0e-12)
        end
    end

    @testset "the word truncation does not move the gauge" begin
        # The flag decides a one-letter coefficient, and one letter is retained at every
        # cap the page could run. So the comparison must be independent of `word_degree` —
        # if it were not, "the flag caused it" would be confounded with the truncation.
        reference = nothing
        for degree in (2, 4, 8)
            out = solve(; multiplicative = true, flagged = true, word_degree = degree)
            value = coefficients(out.R)[1, out.parts.linear_id, noise_word(out.W)]
            reference === nothing ? (reference = value) : (@test value ≈ reference)
        end
    end
end

end # module
