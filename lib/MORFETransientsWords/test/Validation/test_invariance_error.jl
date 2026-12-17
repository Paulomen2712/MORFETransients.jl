module StochasticInvarianceResidualTests

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# =============================================================================
# What this file is for
# =============================================================================
#
# `stochastic_invariance_error_residual` asks whether the solver's own `(W, R)`
# satisfy the stochastic invariance equation, with no Python reference
# involved. That matters because the solver's only other correctness signal is
# coefficient-by-coefficient comparison against the Python generators: when the
# two disagree and both are internally consistent, there is no third party to
# ask.
#
# Two things are asserted here, and the second matters as much as the first:
#
# 1. **The residual is truncation-limited.** `W` and `R` are truncated, so the
#    residual does not vanish -- it is `O(eps^k)` in the sampling amplitude,
#    where `k` is the first order the truncation fails to resolve. Raising the
#    truncation must raise `k` one-for-one. A coefficient that is wrong at
#    order `d` leaves an `O(eps^d)` residual no matter how fine the truncation,
#    so the rate stalls, and *where* it stalls names the order.
#
# 2. **The residual can fail.** A check that cannot fail is not a check. Every
#    negative control below breaks something specific and asserts that the rate
#    collapses.

const RATE_TOLERANCE = 0.75  # log-log fits on 30 samples are not exact

# --- scalar master, real eigenvalue -----------------------------------------
# The fixture from `test_stochastic_analytic_examples.jl`, whose every
# coefficient is checked there against a hand-derived recurrence. That makes it
# the control: whatever the residual says here, it is saying about coefficients
# already known to be right.
const S_LAMBDA, S_MU, S_C, S_RHO = -0.2, -0.7, 0.3, 1.5

function scalar_fixture(; max_word_degree = 5, max_poly = 2)
    A = ComplexF64[S_LAMBDA 0.0; 0.0 S_MU]
    base = linear_model(
        (-A, Matrix{ComplexF64}(I, 2, 2)), LOAD_SCALE_SYSTEM)
    quadratic_noise = MultilinearMap(
        (result, a, b) -> (result[2] += S_RHO * a[1] * b[1]),
        (2,); fully_asymmetric = false)
    noise = LoadContribution(base;
        nonlinear_terms = (
            load_scale_channel(ComplexF64[S_C, 0.0]), quadratic_noise))
    model = StochasticFullOrderModel(base, (noise,))

    mset = all_multiindices_up_to(2, max_poly; min_degree = 1)
    linear_index = monomial_id(mset, SVector(1, 0))
    modes = reshape(ComplexF64[1, 0], 2, 1)
    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[S_LAMBDA], 1.0e-12;
        external_eigenvalues = ComplexF64[0])
    RES.set_resonance!(resonance_set, 1, linear_index, true)

    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 2, 1, 1, ComplexF64)
    deterministic_W.poly.coefficients[1, 1, linear_index] = 1
    deterministic_R.poly.coefficients[1, linear_index] = S_LAMBDA

    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(S_LAMBDA), modes, copy(modes),
        resonance_set; max_word_degree,
        deterministic_solution = (deterministic_W, deterministic_R),
        show_progress = false)
    return (; model, W, R, mset)
end

# --- 2-D master with a genuine conjugate pair --------------------------------
#
#   dx1 = ( a x1 - w x2) dt + c o dB
#   dx2 = ( w x1 + a x2) dt
#   dx3 = mu x3          dt + rho x1^2 o dB
#
# plus an optional symmetric quadratic drift term, which is what makes the
# deterministic manifold genuinely curved.
#
# This is the combination nothing else in the suite has: `ROM = 2`,
# `conjugate_permutation = [2, 1, 3]`, complex eigenvalues, an additive noise
# channel (so `e_σ` carries a stochastic anchor) **and** a nonlinear stochastic
# term. The existing analytic fixture is scalar-master
# with a real eigenvalue and has no permutation to get wrong.
#
# All matrices and multilinear maps are real, which is the reality assumption
# the conjugate machinery documents. The 2x2 master block is normal, so the
# left modes are the right modes halved -- that is what makes `X* B Y = I`.
const C_A, C_OMEGA, C_MU, C_ADD, C_RHO = -0.2, 1.3, -0.7, 0.35, 1.5

function conjugate_pair_fixture(;
        max_word_degree = 5,
        max_poly = 2,
        conjugate_permutation = nothing,
        drift_nonlinear = false
)
    A = ComplexF64[C_A -C_OMEGA 0.0; C_OMEGA C_A 0.0; 0.0 0.0 C_MU]
    linear_terms = (-A, Matrix{ComplexF64}(I, 3, 3))
    # The one-argument form when there is nothing nonlinear: an empty
    # `nonlinear_terms` tuple leaves `ORD` unconstrained in the two-argument
    # constructor.
    base = if drift_nonlinear
        NthOrderModel(linear_terms,
            (MultilinearMap(
                (result, a, b) -> begin
                    result[2] += 0.8 * a[1] * b[1]
                    result[3] += 0.3 * (a[1] * b[2] + a[2] * b[1])
                end,
                (2,); fully_asymmetric = false),), LOAD_SCALE_SYSTEM)
    else
        linear_model(linear_terms, LOAD_SCALE_SYSTEM)
    end
    nonlinear_noise = MultilinearMap(
        (result, a, b) -> (result[3] += C_RHO * a[1] * b[1]),
        (2,); fully_asymmetric = false)
    noise = LoadContribution(base;
        nonlinear_terms = (
            load_scale_channel(ComplexF64[C_ADD, 0.0, 0.0]), nonlinear_noise))
    model = StochasticFullOrderModel(base, (noise,))

    mset = all_multiindices_up_to(3, max_poly; min_degree = 1)
    z1 = monomial_id(mset, SVector(1, 0, 0))
    z2 = monomial_id(mset, SVector(0, 1, 0))
    lambda = complex(C_A, C_OMEGA)
    modes = ComplexF64[1 1; -im im; 0 0]

    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[lambda, conj(lambda)], 1.0e-12;
        external_eigenvalues = ComplexF64[0])
    RES.set_resonance!(resonance_set, 1, z1, true)
    RES.set_resonance!(resonance_set, 2, z2, true)

    # The linear graph is the exact deterministic solution only when there is
    # no nonlinear drift term; otherwise let the deterministic solver run.
    # Seeding a curved manifold with a flat one is a real error and the
    # residual reports it as a stall, which is how this line got written.
    deterministic_solution = if drift_nonlinear
        nothing
    else
        dW, dR = create_parametrisation_method_objects(
            mset, 1, 3, 2, 1, ComplexF64)
        dW.poly.coefficients[:, 1, z1] .= modes[:, 1]
        dW.poly.coefficients[:, 1, z2] .= modes[:, 2]
        dR.poly.coefficients[1, z1] = lambda
        dR.poly.coefficients[2, z2] = conj(lambda)
        (dW, dR)
    end

    W, R = solve_cohomological_problem(
        model, mset, SVector{2, ComplexF64}(lambda, conj(lambda)),
        modes, modes ./ 2, resonance_set;
        max_word_degree, deterministic_solution, conjugate_permutation,
        show_progress = false)
    return (; model, W, R, mset, z1, z2)
end

function convergence(fixture; kwargs...)
    stochastic_invariance_error_convergence(
        fixture.model, fixture.W, fixture.R;
        amplitudes = [0.4, 0.2, 0.1, 0.05, 0.025],
        n_samples = 30, rng = MersenneTwister(99), kwargs...)
end

@testset "Stochastic invariance residual" begin
    @testset "the residual is truncation-limited, scalar master" begin
        # These fixtures truncate on word degree, not polynomial degree: the
        # nonlinearity is quadratic and `max_poly = 2` already resolves it, so
        # raising `max_poly` alone must change nothing. The additive channel now
        # carries one explicit factor of the external scale σ, so every residual
        # rate is one order higher than in the former constant-field formulation.
        for word_degree in (3, 5, 7)
            result = convergence(scalar_fixture(;
                max_word_degree = word_degree, max_poly = 2))
            @test result.rate ≈ word_degree + 1 atol = RATE_TOLERANCE
            @test result.by_channel_rate[1] ≈ word_degree + 1 atol = RATE_TOLERANCE
            @test result.by_channel_rate[2] ≈ word_degree + 2 atol = RATE_TOLERANCE
        end
        bound_by_words = convergence(
            scalar_fixture(; max_word_degree = 5, max_poly = 3))
        @test bound_by_words.rate ≈ 6 atol = RATE_TOLERANCE
    end

    @testset "the residual is truncation-limited, conjugate pair" begin
        # The same behaviour, on the fixture that has a genuine conjugate pair.
        # If the conjugate machinery corrupted the stochastic coefficients,
        # this is where it would appear -- as a rate that stops tracking.
        for word_degree in (3, 5, 7)
            result = convergence(conjugate_pair_fixture(;
                max_word_degree = word_degree, max_poly = 2))
            @test result.rate ≈ word_degree + 1 atol = RATE_TOLERANCE
            @test result.by_channel_rate[1] ≈ word_degree + 1 atol = RATE_TOLERANCE
            @test result.by_channel_rate[2] ≈ word_degree + 2 atol = RATE_TOLERANCE
        end
    end

    @testset "curved manifold: the polynomial truncation binds instead" begin
        # With a quadratic drift term the manifold is genuinely curved, so the
        # residual is limited by `max_poly` rather than by the word degree --
        # and the rate follows `max_poly + 1` on both channels.
        for poly_degree in (2, 3)
            result = convergence(conjugate_pair_fixture(;
                max_word_degree = 7, max_poly = poly_degree,
                drift_nonlinear = true))
            @test result.rate ≈ poly_degree + 1 atol = RATE_TOLERANCE
        end
    end

    @testset "the conjugate fill reproduces the direct solve" begin
        # `_fill_stochastic_conjugate!` writes half the monomials from the
        # other half instead of solving them. That is only sound if the
        # directly-solved answer is already conjugate-symmetric, so both halves
        # of that claim are asserted: the fill agrees with the direct solve,
        # and the direct solve satisfies the reality conditions on its own.
        for drift_nonlinear in (false, true)
            direct = conjugate_pair_fixture(;
                max_word_degree = 5, max_poly = 3,
                drift_nonlinear, conjugate_permutation = nothing)
            filled = conjugate_pair_fixture(;
                max_word_degree = 5, max_poly = 3,
                drift_nonlinear, conjugate_permutation = [2, 1, 3])

            scale = maximum(abs, direct.W.poly.coefficients)
            @test maximum(abs,
                direct.W.poly.coefficients .- filled.W.poly.coefficients) <
                  1.0e-12 * scale
            @test maximum(abs,
                direct.R.poly.coefficients .- filled.R.poly.coefficients) <
                  1.0e-12 * max(scale, 1.0)

            # W_{P.gamma, I} = conj(W_{gamma, I}) and
            # R_{r, P.gamma, I} = conj(R_{perm[r], gamma, I}), for the
            # *directly solved* coefficients.
            mset = direct.mset
            word_set = direct.W.poly.word_set
            worst_W = 0.0
            worst_R = 0.0
            for (monomial, exponent) in enumerate(mset.exponents)
                partner = monomial_id(
                    mset, SVector(exponent[2], exponent[1], exponent[3]))
                for word in eachindex(word_set)
                    worst_W = max(worst_W,
                        maximum(abs,
                            @views direct.W.poly.coefficients[:, :, partner, word] .-
                                   conj.(direct.W.poly.coefficients[:, :, monomial, word])))
                    for component in 1:2
                        worst_R = max(worst_R,
                            abs(
                                direct.R.poly.coefficients[component, partner, word] -
                                conj(direct.R.poly.coefficients[
                                3 - component, monomial, word])))
                    end
                end
            end
            @test worst_W < 1.0e-12 * scale
            @test worst_R < 1.0e-12 * max(scale, 1.0)
        end
    end

    @testset "negative controls — the residual must be able to fail" begin
        baseline = convergence(
            conjugate_pair_fixture(; max_word_degree = 5, max_poly = 2))
        @test baseline.rate > 4.0

        # 1. A single wrong stochastic coefficient — the failure this whole
        #    file exists to detect, injected deliberately so the tool's
        #    sensitivity to it is on the record rather than assumed.
        broken = conjugate_pair_fixture(; max_word_degree = 5, max_poly = 2)
        word = word_id(broken.W.poly.word_set, Word(1))
        broken.W.poly.coefficients[3, 1, broken.z1, word] += 1.0e-2
        @test convergence(broken).rate < baseline.rate - 1.5

        # 2. A wrong reduced-dynamics coefficient, so the failure is not only
        #    detected through `W`.
        broken_R = conjugate_pair_fixture(; max_word_degree = 5, max_poly = 2)
        broken_R.R.poly.coefficients[1, broken_R.z1, word] += 1.0e-2
        @test convergence(broken_R).rate < baseline.rate - 1.5

        # 3. Breaking the conjugate partner alone, which is the specific shape
        #    a `conjugate_permutation` defect would have.
        broken_pair = conjugate_pair_fixture(; max_word_degree = 5, max_poly = 2)
        broken_pair.W.poly.coefficients[3, 1, broken_pair.z2, word] += 1.0e-2
        @test convergence(broken_pair).rate < baseline.rate - 1.5

        # 4. The *deterministic* sector, which the three controls above leave
        #    untouched: they all perturb a stochastic word. The empty word is
        #    seeded from the deterministic solution and never revisited, so a
        #    residual that only assembled the stochastic words would agree with
        #    itself here and report nothing.
        broken_seed = conjugate_pair_fixture(; max_word_degree = 5, max_poly = 2)
        broken_seed.W.poly.coefficients[
            3, 1, broken_seed.z1, Int(WD.EMPTY_WORD_ID)] += 1.0e-2
        @test convergence(broken_seed).rate < baseline.rate - 1.5
    end

    @testset "the fit says how it was fitted" begin
        # A rate alone cannot say whether it came from five ladder points or from
        # the two that survived the roundoff floor, and those are different
        # claims: a fit scraped from two points is a number the tolerance above
        # cannot police. The diagnostics are asserted on the fixture whose rate
        # is already pinned, so a failure here is about the reporting and not
        # about the solve.
        ladder_points = 5   # the ladder `convergence` above passes
        result = convergence(scalar_fixture(; max_word_degree = 3, max_poly = 2))

        @test result.rate_points >= 2
        @test result.rate_points <= ladder_points
        @test isfinite(result.rate_fit_residual)
        @test result.rate_fit_residual >= 0
        # Deliberately loose: a log-log misfit of 1 is a factor of `e`, and what
        # the misfit actually is on this fixture was not measured. A power law
        # fitted through noise, or a ladder half of which sits on the floor,
        # exceeds it; a clean fit is orders below.
        @test result.rate_fit_residual < 1.0

        # One entry per Stratonovich channel, drift included: two here, because
        # these fixtures drive a single noise channel. The three diagnostics
        # share that shape, so none of them can be read against another by
        # mistake.
        @test length(result.by_channel_rate) == 2
        @test length(result.by_channel_rate_points) ==
              length(result.by_channel_rate)
        @test length(result.by_channel_fit_residual) ==
              length(result.by_channel_rate)
        @test all(points -> 2 <= points <= ladder_points,
            result.by_channel_rate_points)
        @test all(isfinite, result.by_channel_fit_residual)
    end

    # =========================================================================
    # Physical residual scales
    # =========================================================================
    #
    # `ResidualScales` names the two scales the sampler was previously taking from the
    # analytic fixtures: a time `window` and an amplitude ladder in the model's own `|z|`.
    # The assertions below are the whole contract, and the first is the load-bearing one:
    # **a `scales` that mirrors the defaults must not move a number**, or every page's
    # committed record moves with this change.

    @testset "ResidualScales validates what it is given" begin
        @test_throws ArgumentError ResidualScales(; window = 0.0, amplitudes = [0.5])
        @test_throws ArgumentError ResidualScales(; window = -1.0, amplitudes = [0.5])
        @test_throws ArgumentError ResidualScales(; window = 1.0, amplitudes = Float64[])
        @test_throws ArgumentError ResidualScales(;
            window = 1.0, amplitudes = [0.5, -0.25])

        scales = ResidualScales(; window = 0.01, amplitudes = [1.0e-3, 1.0e-4],
            label = "the ROM window")
        @test scales.window == 0.01
        @test scales.amplitudes == [1.0e-3, 1.0e-4]
        @test scales.label == "the ROM window"
        # The default label is empty rather than `nothing`, so a caller can always
        # interpolate it into a log line without a branch.
        @test ResidualScales(; window = 1.0, amplitudes = [0.5]).label == ""
    end

    @testset "the degree cut takes its ladder from `scales`" begin
        fixture = scalar_fixture(; max_word_degree = 3, max_poly = 2)
        ladder = [0.5, 0.25, 0.125, 0.0625, 0.03125]
        seed() = MersenneTwister(11)

        # The degree cut takes the ladder from `scales` and leaves the path scaling with
        # the point — that coupling is what makes it the degree cut rather than the
        # amplitude cut, so `window` deliberately has no effect here.
        same_ladder = ResidualScales(; window = 1.0, amplitudes = ladder)
        cut_before = stochastic_invariance_error_convergence(fixture.model, fixture.W, fixture.R;
            amplitudes = ladder, n_samples = 8, rng = seed())
        cut_after = stochastic_invariance_error_convergence(fixture.model, fixture.W, fixture.R;
            scales = same_ladder, n_samples = 8, rng = seed())
        @test cut_after.rms == cut_before.rms
        @test cut_after.rate == cut_before.rate
        # A different window, same ladder: still the degree cut, so still the same numbers.
        other_window = ResidualScales(; window = 1.0e-4, amplitudes = ladder)
        cut_other = stochastic_invariance_error_convergence(fixture.model, fixture.W, fixture.R;
            scales = other_window, n_samples = 8, rng = seed())
        @test cut_other.rms == cut_before.rms
    end

    @testset "a path named twice is refused" begin
        fixture = scalar_fixture(; max_word_degree = 3, max_poly = 2)
        ladder = [0.5, 0.25, 0.125, 0.0625, 0.03125]
        seed() = MersenneTwister(13)
        window = 0.04

        # Two names for one scale is a question with two answers; it is refused rather
        # than ranked.
        @test_throws ArgumentError stochastic_invariance_error_norms(
            fixture.model, fixture.W, fixture.R;
            scales = ResidualScales(; window = window, amplitudes = ladder),
            path_amplitude = 1.0, n_samples = 4, rng = seed())
    end

    @testset "a structurally zero channel is named, not left as NaN" begin
        # **The ex23-style additive channel.** Under the absorbed gauge the noise-scale
        # forcing is solved into `W`, so the channel's residual is not small — it is
        # exactly zero, at every amplitude. The fitted rate is `NaN` because there is
        # nothing to fit, which is a different statement from a fit that failed, and the
        # flag is what lets a printer tell them apart.
        absorbed = ou_solution(; max_word_degree = 3, order = 2, flag_resonance = false)
        cut = stochastic_invariance_error_convergence(absorbed.model, absorbed.W, absorbed.R;
            n_samples = 8, rng = MersenneTwister(17))

        @test length(cut.by_channel_structural_zero) == length(cut.by_channel_rate)
        @test cut.by_channel_structural_zero[2]
        @test isnan(cut.by_channel_rate[2])
        # The numeric field is unchanged, which is what makes this additive: an existing
        # caller reading `by_channel_rate` still reads `NaN`.
        @test all(iszero, @view cut.by_channel[2, :])

        # And the flag is not simply on for every channel: the drift channel of this
        # fixture carries a genuine truncation residual and a fitted rate.
        @test !cut.by_channel_structural_zero[1]
        @test isfinite(cut.by_channel_rate[1])
    end

    # One contraction kernel. The residual's `W(z, J)` is the evaluator's
    # `evaluate_with_signatures` to the bit, and its word fields are the reduced-field
    # evaluator's loop applied to `W`.
    @testset "one kernel: the residual's contractions are the evaluators', to the bit" begin
        fixture = conjugate_pair_fixture(; max_word_degree = 4, max_poly = 3,
            conjugate_permutation = [2, 1, 3], drift_nonlinear = true)
        W, R, model = fixture.W, fixture.R, fixture.model
        rng = MersenneTwister(2026)
        z = ComplexF64[0.1 + 0.05im, 0.1 - 0.05im, 0.3]
        plan = SignaturePlan(word_set(W))
        signatures = SIE._sample_signatures(plan, ChenCache(Float64, plan), 0.2, 16, rng)
        # W(z, J): the residual's contraction against the evaluator's.
        monomials = SIE._monomial_values(W, z)
        state = zeros(ComplexF64, size(coefficients(W), 1), 1)
        SIE._contract_words!(state, W, monomials, signatures)
        @test vec(state) == vec(evaluate_with_signatures(W.poly, z, signatures))
        # The word fields of W and of R go through the same loop; on R it is the
        # reduced-field evaluator, bit for bit.
        fields = zeros(ComplexF64, 3, 1, 2)
        SIE._word_fields!(fields, W, monomials, signatures)
        cache = PolynomialCache(ComplexF64, R.poly)
        rf = zeros(ComplexF64, 3, 2)
        MORFETransientsWords.WordParametrisationMethod.evaluate_with_signatures!(
            rf, R, z, signatures, cache)
        rf_kernel = zeros(ComplexF64, 3, 2)
        MORFETransientsWords.StratonovichPolynomials.word_fields!(rf_kernel, R.poly, monomials, signatures)
        @test rf == rf_kernel
    end
end

end # module StochasticInvarianceResidualTests
