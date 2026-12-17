module StochasticMultichannelValidationTests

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
# Every other end-to-end solve in this suite has **one** Brownian channel, and
# all but two are first order. Two consequences, and both are gaps rather than
# omissions:
#
# 1. The letter-to-channel dispatch -- `load_contribution(model, letter)`, the
#    per-letter linear-order plan, the per-letter nonlinear term caches -- is
#    only ever reached with `letter == 1`. A defect that indexed the wrong
#    channel would pass every existing test, because there is no second channel
#    for it to be wrong about. That is what the first half of this file exists
#    to close.
#
# 2. `_add_nonlinear_force!` is never reached on a companion-form (`ORD > 1`)
#    model: the two second-order solves that exist carry linear noise and an
#    additive constant and nothing else. The second half adds a Duffing cubic
#    and solves it.
#
# Three further testsets point the a-posteriori residual at solver
# configurations it has never been evaluated on: a non-identity master pairing,
# a non-uniform per-monomial word-degree cap, and a bounded-variation grading.
#
# Rates are asserted as *increments* rather than as absolute numbers wherever
# the absolute number was not measured. The offset between the fitted rate and
# the truncation order depends on which missing word first carries a nonzero
# force, which is a property of the individual fixture; the increment does not,
# so raising the truncation by two must raise the rate by two whatever the
# offset is. Where an absolute coefficient is asserted it was derived by hand
# from the invariance equation and is written as a literal.

const RATE_TOLERANCE = 0.6   # log-log fits on 30 samples are not exact

function convergence(model, W, R)
    stochastic_invariance_error_convergence(
        model, W, R;
        amplitudes = [0.4, 0.2, 0.1, 0.05, 0.025],
        n_samples = 30, rng = MersenneTwister(99))
end

convergence(fixture) = convergence(fixture.model, fixture.W, fixture.R)

# =============================================================================
# Two Brownian channels
# =============================================================================
#
#   dy1 = lam1 y1 dt + sig y1 o dB^1 + c      o dB^2
#   dy2 = lam2 y2 dt                 + rho y1^2 o dB^2
#   dy3 = mu   y3 dt + kap y1 o dB^1
#
# The two channels are deliberately **not interchangeable**, which is the whole
# point of the fixture: swapping two symmetric channels is invisible, so a
# transposed index would still pass. Channel 1 is a pure `linear_terms` block
# with no noise-scale term and no other nonlinear term, so its field has degree
# 1; channel 2 is a noise-scale channel plus a quadratic with no linear block at
# all, so its field has degree 2. They also carry different magnitudes and act on different rows.
#
# `y1` is the coordinate the two channels meet on -- channel 2 anchors it and
# channel 1 reads it -- which is what makes the cross words `(2,1)` and `(1,2)`
# say something. Two channels that never touched a common coordinate would give
# both of them zero and the word-order assertion would be vacuous.
#
# Channel 2 carries a quadratic and not a bare constant, and that is load-bearing
# rather than decoration. A channel whose field is state-independent has an
# identically-zero residual on its own Stratonovich row -- the anchor it writes
# at the pure external monomial is the whole of `Wfield`, and it cancels the forcing
# exactly -- so its fitted rate is `NaN` and says nothing about whether the
# channel was solved. The quadratic is what gives channel 2 a residual to
# converge.
#
# Cost driver: `max_word_degree`. A second channel widens the alphabet, so the
# retained word count grows as `a(d) = 2a(d-1) + a(d-2)` instead of the
# Fibonacci recurrence -- 20 words at degree 3 and 119 at degree 5, against 7
# and 20 for one channel. `max_poly = 2` is the smallest degree that carries the
# quadratic noise term, and `ROM = 2` the smallest that gives the master pairing
# a genuine 2x2 block.
const T_LAMBDA_1, T_LAMBDA_2, T_MU = -0.2, -0.5, -1.3
const T_SIGMA, T_KAPPA = 0.4, 0.9    # channel 1: multiplicative, on y1 and y3
const T_CONST, T_RHO = 1.7, 0.6      # channel 2: additive on y1, quadratic on y2

function two_channel_fixture(;
        max_word_degree = 5,
        max_poly = 2,
        left_mode_scaling = nothing,
        shared_resonance = false,
        word_degree_caps = nothing,
        letter_weights = nothing
)
    A = Matrix(Diagonal(ComplexF64[T_LAMBDA_1, T_LAMBDA_2, T_MU]))
    B = Matrix{ComplexF64}(I, 3, 3)
    # The one-argument form: an empty `nonlinear_terms` tuple in the two-argument
    # constructor logs on every construction, and this fixture is built many
    # times over.
    base = linear_model((-A, B), LOAD_SCALE_SYSTEM)

    multiplicative = ComplexF64[T_SIGMA 0 0
                                0 0 0
                                T_KAPPA 0 0]
    channel_1 = LoadContribution(base; linear_terms = (multiplicative,))
    quadratic = MultilinearMap(
        (result, a, b) -> (result[2] += T_RHO * a[1] * b[1]),
        (2,); fully_asymmetric = false)
    channel_2 = LoadContribution(
        base; nonlinear_terms = (
            load_scale_channel(ComplexF64[T_CONST, 0, 0]), quadratic))
    model = StochasticFullOrderModel(base, (channel_1, channel_2))

    mset = all_multiindices_up_to(3, max_poly; min_degree = 1)
    sigma_id = monomial_id(mset, SVector(0, 0, 1))
    z1_id = monomial_id(mset, SVector(1, 0, 0))
    z2_id = monomial_id(mset, SVector(0, 1, 0))
    z1_squared_id = monomial_id(mset, SVector(2, 0, 0))
    eigenvalues = SVector{2, ComplexF64}(T_LAMBDA_1, T_LAMBDA_2)
    modes = ComplexF64[1 0; 0 1; 0 0]
    # A per-column scaling, and only a per-column scaling. `X_S^H B Y_S` is
    # diagonal for *any* set of genuine left eigenmodes at distinct eigenvalues,
    # because biorthogonality forces `x_i^H B y_j = 0` off the diagonal, so a
    # diagonal-but-non-identity Gram is the most general one a valid left
    # eigenvector set admits. Mixing the columns would produce off-diagonal
    # entries and would leave the solve's answer unchanged -- the gauge
    # `X_S^H B W = 0` depends on the span of `X_S` and not on its basis -- but
    # the mixed columns would no longer be left eigenvectors, which the
    # deterministic layer does rely on.
    left_modes = left_mode_scaling === nothing ? copy(modes) :
                 modes * Diagonal(collect(ComplexF64, left_mode_scaling))

    # The drift is linear, so the deterministic manifold is the eigenspace and
    # the deterministic reduced dynamics is diagonal. Supplied rather than
    # solved, so that a perturbed left-mode set reaches only the stochastic
    # border and never the deterministic solver.
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 3, 2, 1, ComplexF64)
    deterministic_W.poly.coefficients[:, 1, z1_id] .= modes[:, 1]
    deterministic_W.poly.coefficients[:, 1, z2_id] .= modes[:, 2]
    deterministic_R.poly.coefficients[1, z1_id] = T_LAMBDA_1
    deterministic_R.poly.coefficients[2, z2_id] = T_LAMBDA_2

    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[T_LAMBDA_1, T_LAMBDA_2], 1.0e-12;
        external_eigenvalues = ComplexF64[0])
    if shared_resonance
        # Both master rows border on the *same* monomial, which is what makes
        # `master_border[targets, targets]` a 2x2 rather than two 1x1 solves.
        RES.set_resonance!(resonance_set, 1, z1_id, true)
        RES.set_resonance!(resonance_set, 2, z1_id, true)
    else
        RES.set_resonance!(resonance_set, 1, z1_id, true)
        RES.set_resonance!(resonance_set, 2, z2_id, true)
    end

    W, R = solve_cohomological_problem(
        model, mset, eigenvalues, modes, left_modes, resonance_set;
        max_word_degree, word_degree_caps, letter_weights,
        deterministic_solution = (deterministic_W, deterministic_R),
        show_progress = false)
    return (;
        model, B, W, R, mset, modes, left_modes,
        sigma_id, z1_id, z1_squared_id)
end

@testset "Two Brownian channels" begin
    @testset "the two channels are not interchangeable" begin
        # If the fixture's channels were symmetric, every assertion below could
        # pass with the two of them swapped. Stated here as a property of the
        # model so that a later edit cannot quietly make them symmetric and turn
        # the rest of this file into a test of nothing.
        fixture = two_channel_fixture(; max_word_degree = 3)
        @test load_count(fixture.model) == 2
        first_field = load_contribution(fixture.model, 1)
        second_field = load_contribution(fixture.model, 2)
        @test first_field !== second_field
        # Degree 1 against degree 2: a linear block with no constant, against a
        # constant with a quadratic and no linear block.
        @test first_field.max_degree == 1
        @test second_field.max_degree == 2
        @test isempty(first_field.nonlinear_terms)
        @test length(second_field.nonlinear_terms) == 2
    end

    @testset "the word axis is not a multiset" begin
        # `Word(1,2)` and `Word(2,1)` carry the same letters in the other order.
        # A store that keyed coefficients on the multiset of letters, or a
        # `differentiate` that peeled the first letter instead of the last,
        # would merge them; here they are structurally different, and one of the
        # two is exactly zero.
        #
        # Every number below is hand-derived. At the noise-scale monomial the
        # lower-order coupling transport is empty, and the reason is not that the
        # monomial has degree zero -- `e_sigma` has degree one. Its `beta` sum runs
        # over `0 < beta <= gamma`, and at `gamma = e_sigma` the only such `beta` is
        # `gamma` itself, which the current-word-pair guard excludes from the
        # degree-lowering transport because it lowers nothing. With `B = I` a slot's
        # coefficient is then exactly the force at its prefix.
        fixture = two_channel_fixture(; max_word_degree = 3)
        words = word_set(fixture.W)
        sigma_id = fixture.sigma_id
        anchor = w_coefficient(fixture.W, sigma_id, word_id(words, Word(2)))
        # `W_{e_sigma,(2)} = B^{-1} c`: channel 2's noise-scale amplitude, and
        # nothing else, because it is credited only at the empty prefix.
        @test anchor ≈ reshape(ComplexF64[T_CONST, 0, 0], 3, 1)

        # `W_{0,(2,1)} = L_1 W_{0,(2)}`: channel 1's linear block reads the
        # anchor channel 2 put on `y1` and propagates it onto `y1` and `y3`.
        forward = w_coefficient(fixture.W, sigma_id, word_id(words, Word(2, 1)))
        @test forward ≈ reshape(
            ComplexF64[T_SIGMA * T_CONST, 0, T_KAPPA * T_CONST], 3, 1)

        # The other order: channel 2's field has no state dependence to evaluate
        # at a nonempty prefix -- its constant is credited only at the empty one
        # and its quadratic reads `W_{0,empty} = 0` -- so nothing is propagated.
        backward = w_coefficient(fixture.W, sigma_id, word_id(words, Word(1, 2)))
        @test iszero(backward)
        @test !isapprox(vec(forward), vec(backward); atol = 1e-12)
    end

    @testset "a channel's pure word follows its own diffusion field" begin
        # The sharpest statement the two channels admit, because both branches
        # start from the *same* nonzero prefix `(2)`. Appending letter 1 reads
        # channel 1's linear block and propagates; appending letter 2 reads
        # channel 2's field, which is state-independent at this level, and
        # propagates nothing. A dispatch that fetched the wrong channel's
        # diffusion field would swap exactly these two outcomes.
        fixture = two_channel_fixture(; max_word_degree = 3)
        words = word_set(fixture.W)
        sigma_id = fixture.sigma_id
        @test !iszero(w_coefficient(fixture.W, sigma_id, word_id(words, Word(2, 1))))
        @test iszero(w_coefficient(fixture.W, sigma_id, word_id(words, Word(2, 2))))
        # Channel 1 has no constant, so it has nothing to anchor and nothing to
        # propagate from at the state-independent level. That is the reason the
        # `(1,1)` half of this statement is made at `(2,1)`/`(2,2)` instead.
        @test iszero(w_coefficient(fixture.W, sigma_id, word_id(words, Word(1))))
        @test iszero(w_coefficient(fixture.W, sigma_id, word_id(words, Word(1, 1))))
    end

    @testset "the multiplicative channel reaches the border" begin
        # The resonant slot, solved through `solve_stochastic_pair!` with a
        # nonempty target set: `q = L_1 Y_1 = [sig, 0, kap]`, the gauge
        # `X_1^H B W = 0` removes the master component, and what is removed is
        # exactly the reduced coefficient. This is the multiplicative normal
        # form `dz1 = lam1 z1 dt + sig z1 o dB^1`, written out as two literals.
        fixture = two_channel_fixture(; max_word_degree = 3)
        words = word_set(fixture.W)
        slot = word_id(words, Word(1))
        @test w_coefficient(fixture.W, fixture.z1_id, slot) ≈
              reshape(ComplexF64[0, 0, T_KAPPA], 3, 1)
        @test r_coefficient(fixture.R, fixture.z1_id, slot)[1] ≈ T_SIGMA
        @test r_coefficient(fixture.R, fixture.z1_id, slot)[2] ≈ 0 atol = 1e-14
    end

    @testset "the residual oracle resolves three channels" begin
        # `by_channel` is `[drift, noise 1, noise 2]`. Its length alone catches a
        # hardcoded 2, and a `NaN` on any entry catches a channel whose residual
        # is identically zero -- which is what an *unread* channel would look
        # like, since a channel the solve never consulted leaves nothing for the
        # residual to disagree with.
        #
        # The rates are asserted as an increment. Raising the word truncation by
        # two must raise every fitted rate by two, because the residual is
        # limited by the first word degree the truncation fails to resolve. The
        # absolute offset between rate and truncation order depends on which
        # missing word first carries a nonzero force and was deliberately not
        # hardcoded: it was reasoned about, not measured.
        low = convergence(two_channel_fixture(; max_word_degree = 3))
        high = convergence(two_channel_fixture(; max_word_degree = 5))

        @test length(low.by_channel_rate) == 3
        @test size(low.by_channel, 1) == 3
        @test all(isfinite, low.by_channel_rate)
        @test all(isfinite, high.by_channel_rate)
        @test isfinite(low.rate)
        @test low.rate > 1.0
        @test high.rate - low.rate ≈ 2 atol = RATE_TOLERANCE
        for channel in 1:3
            increment = high.by_channel_rate[channel] -
                        low.by_channel_rate[channel]
            @test increment ≈ 2 atol = RATE_TOLERANCE
        end
    end

    @testset "a wrong channel-2 coefficient collapses the rate" begin
        # Without this the file cannot tell "channel 2 is solved correctly" from
        # "channel 2 is never read". `Word(2)` is a channel-2-only word, and the
        # coefficient perturbed is the additive anchor asserted above, so the
        # residual has to see it on channel 2 specifically.
        baseline = two_channel_fixture(; max_word_degree = 5)
        clean = convergence(baseline)
        @test clean.rate > 2.0

        broken = two_channel_fixture(; max_word_degree = 5)
        anchor_word = word_id(word_set(broken.W), Word(2))
        broken.W.poly.coefficients[1, 1, broken.sigma_id, anchor_word] += 1.0e-2
        spoiled = convergence(broken)
        @test spoiled.rate < clean.rate - 1.5
        @test spoiled.by_channel_rate[3] < clean.by_channel_rate[3] - 1.5
    end

    @testset "a non-identity master pairing" begin
        # `X_S^H B Y_S` is the identity in every other end-to-end solve here, so
        # the `lu` of the master border and the `ldiv!` against it have only ever
        # been exercised on a matrix that made them no-ops. Scaling the supplied
        # left modes per column makes the Gram genuinely non-identity and
        # complex.
        #
        # The scaling must leave the answer *unchanged*: the gauge is
        # `X_S^H B W = 0`, which depends on the span of the left modes and not on
        # their scaling, and the border solve divides by the same factor it
        # multiplied the right-hand side by. A solve that assumed `G_S = I` and
        # skipped the division would return the reduced coefficient scaled by
        # `conj(zeta)` -- still satisfying the slot equation, so the residual
        # would not see it, but violating the gauge and disagreeing with the
        # unscaled solve. Both of those are asserted.
        scaling = ComplexF64[0.5 - 0.75im, -1.25 + 0.4im]
        plain = two_channel_fixture(; max_word_degree = 3, shared_resonance = true)
        scaled = two_channel_fixture(;
            max_word_degree = 3, shared_resonance = true,
            left_mode_scaling = scaling)

        gram = scaled.left_modes' * scaled.B * scaled.modes
        @test !isapprox(gram, Matrix{ComplexF64}(I, 2, 2); atol = 1e-8)
        @test gram ≈ Diagonal(conj.(scaling))

        scale = maximum(abs, coefficients(plain.W))
        @test maximum(abs, coefficients(scaled.W) .- coefficients(plain.W)) <
              1.0e-12 * scale
        @test maximum(abs, coefficients(scaled.R) .- coefficients(plain.R)) <
              1.0e-12 * max(scale, 1.0)

        # The gauge itself, at the one slot whose right-hand side is nonzero and
        # whose target set is nonempty. This is the assertion a skipped `ldiv!`
        # fails; the coefficient comparison above only fails because the *plain*
        # solve is right.
        slot = word_id(word_set(scaled.W), Word(1))
        state = scaled.B * vec(w_coefficient(scaled.W, scaled.z1_id, slot))
        for target in 1:2
            pairing = dot(scaled.left_modes[:, target], state)
            @test pairing ≈ 0 atol = 1e-12
        end

        # And the solve still satisfies invariance, measured rather than
        # inherited from the coefficient comparison.
        scaled_rate = convergence(scaled).rate
        plain_rate = convergence(plain).rate
        @test scaled_rate ≈ plain_rate atol = RATE_TOLERANCE
    end

    @testset "a non-uniform word-degree cap" begin
        # The cap's storage contract is asserted against a single-channel solve
        # elsewhere in the suite. What is new here is the *oracle*: the residual
        # has never been evaluated on a truncation whose retained set is not a
        # degree ball, and a coarser truncation must not converge faster than the
        # uniform one it was cut from.
        max_word_degree = 5
        uniform = two_channel_fixture(; max_word_degree)
        caps = caps_from_anchors(uniform.W.poly.multiindex_set, max_word_degree, Dict(
            1 =>
                3, 2 => 1))
        capped = two_channel_fixture(; max_word_degree, word_degree_caps = caps)
        words = word_set(capped.W)
        seeded = Set(Int[Int(WD.EMPTY_WORD_ID), word_id(words, Word(0))])

        # Excluded slots are exactly zero, not merely small: the coupling kernel
        # reads `R` without consulting the activity mask, so anything left in an
        # excluded slot would be replayed as if it had been solved.
        # One assertion over every excluded slot; the non-zero (monomial, word) listed.
        nonzero_slots = Tuple{Int, Int}[]
        for (monomial, exponent) in enumerate(capped.mset.exponents)
            cap = caps[monomial]          # one cap per monomial (caps_from_anchors), not per degree
            for id in eachindex(words)
                (degree(words, id) <= cap || id in seeded) && continue
                (iszero(w_coefficient(capped.W, monomial, id)) &&
                 iszero(r_coefficient(capped.R, monomial, id))) ||
                    push!(nonzero_slots, (monomial, id))
            end
        end
        @test isempty(nonzero_slots)

        # Two-sided: the cap must not have emptied the degree-2 monomials
        # outright. `W_{z1^2,(2)} = B^{-1} rho e_2` is the quadratic noise term
        # evaluated on the deterministic graph, at word degree 1 and so retained.
        @test w_coefficient(capped.W, capped.z1_squared_id,
            word_id(words, Word(2))) ≈ reshape(ComplexF64[0, T_RHO, 0], 3, 1)

        capped_rate = convergence(capped)
        @test isfinite(capped_rate.rate)
        @test capped_rate.rate > 0.5
        @test capped_rate.rate <= convergence(uniform).rate + RATE_TOLERANCE
    end

    @testset "bounded-variation letter weights retain the level ball" begin
        # Under an all-2s grading a word of `L` letters has degree `2L`, so a
        # degree cap of `2L` retains exactly the words of length at most `L` --
        # the truncation by degree and the truncation by level coincide. Over an
        # alphabet of `a` letters that is `(a^(L+1) - 1)/(a - 1)` words, which
        # for one channel is the `2^(L+1) - 1` the identity is usually quoted as
        # and here, with two channels and the drift letter, is `(3^(L+1) - 1)/2`.
        #
        # Counted rather than compared against the generator, which would make
        # the assertion a restatement of the code under test.
        level_cap = 2
        fixture = two_channel_fixture(;
            max_word_degree = 2 * level_cap,
            letter_weights = bounded_variation_letter_weights(2))
        words = word_set(fixture.W)
        @test words.letter_weights == fill(2, 3)
        # Theorem A drops the time-leading words of the top level (first letter
        # the drift, any letters after it: 3^(L - 1) of them) — no `x·u` fits under the cap.
        @test length(words) == div(3^(level_cap + 1) - 1, 2) - 3^(level_cap - 1)
        @test all(w -> level(w) <= level_cap, words)

        norms = stochastic_invariance_error_norms(
            fixture.model, fixture.W, fixture.R;
            n_samples = 20, amplitude = 0.2, rng = MersenneTwister(7))
        @test isfinite(norms.max)
        @test length(norms.by_channel) == 3
        @test norms.rms <= norms.max
        @test all(isfinite, norms.by_channel)
    end

    @testset "bounded-variation letter weights: the fitted rate" begin
        # Kept apart from the count identity above because it depends on the
        # sampler driving each channel at the grading the word set carries. The
        # bound is loose on purpose: what the rate *is* under a
        # bounded-variation grading was not measured, only that a rate exists and
        # is a convergence rate rather than a flat line.
        fixture = two_channel_fixture(;
            max_word_degree = 4,
            letter_weights = bounded_variation_letter_weights(2))
        result = convergence(fixture)
        @test isfinite(result.rate)
        @test result.rate > 1.0
    end
end

# =============================================================================
# Native second order with a genuine nonlinearity
# =============================================================================
#
#   m q'' + c q' + k q + kappa q^3 = sigma o B' ,
#   NthOrderModel((k, c, m), (cubic,))
#
# Mirrors the `scalar_duffing` fixture of the examples layer -- the same
# equation, the same `(stiffness, damping, mass)` ordering, the same negated
# restoring cubic, since a nonlinear term is a right-hand-side force -- rather
# than importing it. That module belongs to a layer whose test environment is
# declared separately from the package's, and this file runs in the package's.
#
# The pencil is overdamped, `m = 2, c = 3, k = 1`, so `m l^2 + c l + k = 0` has
# the real roots `-1` and `-1/2` and one real master eigenvalue needs no
# conjugate machinery. The published `scalar_duffing` parameters are underdamped
# and would force `ROM = 2` with a conjugate permutation, which is a different
# test. The pencil is the one the existing native-`p = 2` additive assertions use,
# so the hand-derived anchor below is comparable with theirs; the cubic and the
# noise amplitude are this fixture's own.
#
# Cost driver: `max_poly`. The cubic gives every monomial a factorisation into
# three factors, and the factorisation table is what grows. The word set is a
# single channel and stays at 7 words at degree 3 and 20 at degree 5.
const D_M, D_C, D_K = 2.0, 3.0, 1.0
const D_KAPPA, D_SIGMA = 0.6, 0.8
const D_LAMBDA = -1.0

function duffing_fixture(; max_word_degree = 5, max_poly = 5)
    # `(3, 0)`: three arguments drawn from the displacement slice and none from
    # the velocity slice. The trailing zero is what makes this an `ORD = 2` map.
    # `fully_asymmetric = false` is stated rather than defaulted, because the
    # unstated form logs on every construction and `q^3` really is symmetric.
    cubic = MultilinearMap(
        (result, a, b, cc) -> (result[1] -= D_KAPPA * a[1] * b[1] * cc[1]),
        (3, 0); fully_asymmetric = false)
    linear_terms = (
        fill(ComplexF64(D_K), 1, 1),
        fill(ComplexF64(D_C), 1, 1),
        fill(ComplexF64(D_M), 1, 1)
    )
    base = NthOrderModel(linear_terms, (cubic,), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base; nonlinear_terms = (
        load_scale_channel(ComplexF64[D_SIGMA]; order = 2),))
    model = StochasticFullOrderModel(base, (noise,))

    # MORFE-style total-degree truncation over the master and noise-scale coordinates.
    mset = all_multiindices_up_to(2, max_poly; min_degree = 1)
    eigenvalues = SVector{1, ComplexF64}(D_LAMBDA)
    modes = reshape(ComplexF64[1], 1, 1)
    mode_derivatives = reshape(ComplexF64[D_LAMBDA], 1, 1, 1)
    left_mode_derivatives = left_eigenmode_orders_from_slice(
        base.linear_terms, modes, eigenvalues)[:, 1:1, :]
    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[D_LAMBDA], 1.0e-12;
        external_eigenvalues = ComplexF64[0])

    # No `deterministic_solution`: the cubic curves the manifold, so the linear
    # graph is not the deterministic answer and seeding it would be an error the
    # residual would report as a stalled rate.
    W, R = solve_cohomological_problem(
        model, mset, eigenvalues, modes, modes, resonance_set;
        master_modes_derivatives = mode_derivatives,
        left_modes_derivatives = left_mode_derivatives,
        max_word_degree, show_progress = false)
    return (;
        model, base, W, R, mset, eigenvalues, modes,
        mode_derivatives, left_mode_derivatives, resonance_set,
        sigma_id = monomial_id(mset, SVector(0, 1)))
end

@testset "Native second order with a cubic" begin
    @testset "the empty-word sector is the deterministic solution" begin
        # Retention: the stochastic solve widens a deterministic one onto the
        # word axis and must not disturb it. At `ORD = 2` with a nonlinear drift
        # this has never been checked -- the existing retention test is a
        # first-order linear model -- and the failure it guards against is a
        # stochastic pass that writes back into the empty word or into `Word(0)`.
        fixture = duffing_fixture(; max_word_degree = 5, max_poly = 5)
        spectral = SpectralData(;
            diagonal = fixture.eigenvalues,
            right_modes = fixture.modes,
            left_modes = fixture.modes,
            right_derivatives = fixture.mode_derivatives,
            left_blocks = fixture.left_mode_derivatives)
        deterministic_W, deterministic_R = MORFE.solve_parametrisation(   # MORFE `main`
            fixture.base, fixture.mset, spectral, fixture.resonance_set;
            options = MORFE.ParametrisationOptions(show_progress = false))

        words = word_set(fixture.W)
        empty_id = Int(WD.EMPTY_WORD_ID)
        drift_id = word_id(words, Word(0))
        @test coefficients(fixture.W)[:, :, :, empty_id] ≈
              deterministic_W.poly.coefficients
        @test coefficients(fixture.R)[:, :, drift_id] ≈
              deterministic_R.poly.coefficients
        # The manifold is genuinely curved, so the comparison above is not two
        # copies of the linear graph. Stated over both derivative slices rather
        # than on the displacement alone, because which slice carries the cubic
        # correction is a fact about the pencil and not about the assertion.
        cubic_id = monomial_id(fixture.mset, SVector(3, 0))
        @test maximum(abs,
            deterministic_W.poly.coefficients[:, :, cubic_id]) > 1.0e-10
    end

    @testset "the additive anchor slices as the theory says" begin
        # The noise-scale sector of `m q'' + c q' + k q = sigma o B'`, written as
        # `NthOrderModel((k, c, m), ..., LOAD_SCALE_SYSTEM)`, reads
        #
        #   W^(0)_{e_sigma,Pa} = d_{a0} W^(1)_{e_sigma,P}
        #   m W^(1)_{e_sigma,Pa} + d_{a0} (k W^(0)_{e_sigma,P} + c W^(1)_{e_sigma,P})
        #       = F^a_{e_sigma,P}
        #
        # so the one-letter noise word puts nothing on the displacement slice and
        # `sigma/m` on the velocity slice, and one drift letter later the
        # displacement inherits that velocity while the velocity carries the
        # damping reaction `-c sigma / m^2`.
        #
        # The cubic contributes nothing here, and that is a claim rather than an
        # oversight: every cubic factorisation of the pure external monomial
        # carries physical-state factors that vanish at the empty word, where the
        # deterministic solution sits at the origin. Asserting the same numbers a
        # cubic-free model gives is therefore the statement that the nonlinear
        # force does not leak into the state-independent sector.
        fixture = duffing_fixture(; max_word_degree = 5, max_poly = 5)
        words = word_set(fixture.W)
        sigma_id = fixture.sigma_id
        anchor = reshape(ComplexF64[0.0, D_SIGMA / D_M], 1, 2)
        inherited = reshape(
            ComplexF64[D_SIGMA / D_M, -D_C * D_SIGMA / D_M ^ 2], 1, 2)
        @test w_coefficient(fixture.W, sigma_id, Int(WD.EMPTY_WORD_ID)) ≈
              zeros(ComplexF64, 1, 2) atol = 1e-14
        @test w_coefficient(fixture.W, sigma_id, word_id(words, Word(1))) ≈ anchor
        @test w_coefficient(fixture.W, sigma_id, word_id(words, Word(1, 0))) ≈
              inherited
        # Ordering: `Word(0,1)` appends the *noise* letter to the drift word, so
        # the kinematic row's `d_{a0}` is zero and it inherits nothing. A
        # displacement row that merely copied its own velocity would fill it.
        @test iszero(w_coefficient(fixture.W, sigma_id, word_id(words, Word(0, 1))))
    end

    @testset "the residual is truncation-limited with a cubic drift" begin
        # This is what exercises the nonlinear force assembly at `ORD > 1`: every
        # target word ending in the drift letter reaches `_add_nonlinear_force!`
        # on a companion-form model, over word factorisations of its prefix. A
        # cubic assembled wrongly there leaves an error at a fixed order, and the
        # rate stops tracking the truncation instead of following it.
        #
        # `max_poly = 5` is held above the word truncation on purpose, so that
        # what binds is the word degree and the increment is two. Absolute rates
        # were not measured and are not asserted.
        low = convergence(duffing_fixture(; max_word_degree = 3, max_poly = 5))
        high = convergence(duffing_fixture(; max_word_degree = 5, max_poly = 5))
        @test isfinite(low.rate)
        @test low.rate > 1.0
        @test high.rate - low.rate ≈ 2 atol = RATE_TOLERANCE
        # Two channels reported for one noise channel: drift and `dB^1`. Only
        # the drift rate is asserted finite. This channel's field is a pure
        # noise-scale term, so its own Stratonovich row cancels identically -- the
        # anchor at the noise-scale monomial is the whole of `Wfield` and it matches
        # the forcing exactly -- and a row that is zero at every amplitude has
        # no rate to fit. The word truncation is visible on the drift row, which
        # is where the cubic is assembled anyway.
        @test length(low.by_channel_rate) == 2
        @test isfinite(low.by_channel_rate[1])
        drift_increment = high.by_channel_rate[1] - low.by_channel_rate[1]
        @test drift_increment ≈ 2 atol = RATE_TOLERANCE
    end
end

# =============================================================================
# The row split, and the term scales it is reported beside
# =============================================================================
#
# The row split applies to every
# `NthOrderModel{ORD>1}` and wants a regression on a small dense second-order model.
# `duffing_fixture` is one: `ORD = 2`, one DOF, one noise channel, a genuinely curved
# manifold. The blade found `x` fitting 2.198 against `xdot`'s 3.497 with the norm over
# both fitting 2.381 — the norm reporting the SLOWER row — and that finding is a
# property of the metric, not of the blade, so it is asserted here where it costs
# milliseconds rather than a 2 699 s page.

@testset "Row split and term scales" begin
    fixture = duffing_fixture(; max_word_degree = 3, max_poly = 3)
    channels = load_count(fixture.model) + 1

    @testset "`scales` does not touch the residual" begin
        # Patch 01's whole claim: recording the denominator is additive. If this fails,
        # every absolute number downstream moved and nothing else in this file matters.
        rng = MersenneTwister(11)
        z = ComplexF64[complex(0.1randn(rng), 0.1randn(rng)) for _ in 1:2]
        path = SIE._sample_signatures(
            SignaturePlan(word_set(fixture.W)),
            ChenCache(Float64, SignaturePlan(word_set(fixture.W))),
            0.1, 16, MersenneTwister(12))
        plain = stochastic_invariance_error_residual(
            fixture.model, fixture.W, fixture.R, z, path)
        scales = zeros(Float64, channels)
        recorded = stochastic_invariance_error_residual(
            fixture.model, fixture.W, fixture.R, z, path; scales = scales)
        @test plain == recorded                      # bit-for-bit, not approx
        @test all(isfinite, scales)
        @test all(>=(0), scales)
        # The scale is the larger of the two sides, so it cannot be under the residual
        # by more than the factor two a difference of two comparable vectors allows.
        @test norm(plain) <= 2 * sqrt(sum(abs2, scales)) + eps()
    end

    @testset "`scales` rejects a wrong length" begin
        rng = MersenneTwister(13)
        z = ComplexF64[complex(0.1randn(rng), 0.1randn(rng)) for _ in 1:2]
        plan = SignaturePlan(word_set(fixture.W))
        path = SIE._sample_signatures(plan, ChenCache(Float64, plan), 0.1, 16,
            MersenneTwister(14))
        @test_throws ArgumentError stochastic_invariance_error_residual(
            fixture.model, fixture.W, fixture.R, z, path;
            scales = zeros(Float64, channels + 1))
    end

    @testset "`by_row` resolves the norm it is a split of" begin
        norms = stochastic_invariance_error_norms(
            fixture.model, fixture.W, fixture.R;
            n_samples = 24, amplitude = 0.15, rng = MersenneTwister(15))
        @test size(norms.by_row) == (2, channels)          # (ORD, channels)
        # The rows of a channel are a partition of that channel's entries, so their
        # squares sum to it. This is the identity that makes the split a split rather
        # than a second measurement.
        for c in 1:channels
            @test sqrt(sum(abs2, @view norms.by_row[:, c])) ≈ norms.by_channel[c]
        end
        @test sqrt(sum(abs2, norms.by_row)) ≈ norms.rms rtol = 1.0e-12
        # Additive: the fields the page already read are unchanged in meaning.
        @test norms.rms ≈ sqrt(sum(abs2, norms.pointwise) / length(norms.pointwise))
        @test norms.median <= norms.max
        @test length(norms.term_scale) == channels
    end

    @testset "first_unresolved_degree follows the model's term degrees (P15-3)" begin
        # The cubic-only Duffing fixture: odd degrees only.
        @test [first_unresolved_degree(fixture.model, D) for D in 1:5] == [3, 3, 5, 5, 7]
        # Every degree reachable (the two-channel fixture's quadratic term): D + 1 at every D.
        generic = two_channel_fixture(; max_word_degree = 3)
        @test [first_unresolved_degree(generic.model, D) for D in 1:5] == [2, 3, 4, 5, 6]
        # Cubic-only: odd degrees only, so at odd D the first unresolved degree is D + 2
        # — the parity that let page 11's `p + 1` gate pass at p = 3 (5 − 1 = 4).
        A = Matrix(Diagonal(ComplexF64[-0.5, -1.5]))
        B = Matrix{ComplexF64}(I, 2, 2)
        cubic = MultilinearMap((r, a, b, c) -> (r[2] -= 0.3 * a[1] * b[1] * c[1]), (3,);
            fully_asymmetric = false)
        base = NthOrderModel((-A, B), (cubic,), LOAD_SCALE_SYSTEM)
        model = StochasticFullOrderModel(base,
            (LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1, 0]),)),))
        @test [first_unresolved_degree(model, D) for D in 1:6] == [3, 3, 5, 5, 7, 7]
        # Quartic-only: 1, 4, 7, … are the degrees a chart can carry.
        quartic = MultilinearMap(
            (r, a, b, c, d) -> (r[2] -= 0.3 * a[1] * b[1] * c[1] * d[1]), (4,);
            fully_asymmetric = false)
        base4 = NthOrderModel((-A, B), (quartic,), LOAD_SCALE_SYSTEM)
        model4 = StochasticFullOrderModel(base4,
            (LoadContribution(base4; nonlinear_terms = (load_scale_channel(ComplexF64[1, 0]),)),))
        @test [first_unresolved_degree(model4, D) for D in 1:7] == [4, 4, 4, 7, 7, 7, 10]
        # A multiplicative linear channel on the cubic model adds degree 1 (a step of 0):
        # the parity is unchanged.
        Kp = zeros(ComplexF64, 2, 2)
        Kp[2, 1] = -0.1
        model_m = StochasticFullOrderModel(base,
            (
                LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1, 0]),)),
                LoadContribution(base; linear_terms = (Kp,))))
        @test first_unresolved_degree(model_m, 3) == 5
        # A linear model: nothing is unresolved; the generic bound is returned.
        linear = StochasticFullOrderModel(linear_model((-A, B), LOAD_SCALE_SYSTEM),
            (LoadContribution(linear_model((-A, B), LOAD_SCALE_SYSTEM);
                nonlinear_terms = (load_scale_channel(ComplexF64[1, 0]),)),))
        @test first_unresolved_degree(linear, 3) == 4
        @test_throws ArgumentError first_unresolved_degree(model, 0)
    end

    @testset "`_safe_relative` keeps a structural zero a zero" begin
        # The blade's §7.1 absorbed-gauge control is exactly the zero-over-zero case:
        # the gust channel contributes no term at all, so dividing must not produce a
        # NaN and report the page's one clean positive control as a failure.
        @test SIE._safe_relative(0.0, 0.0) == 0.0
        @test SIE._safe_relative(1.0e-17, 0.0) == Inf   # violated an empty equation
        @test SIE._safe_relative(2.0, 4.0) == 0.5
        @test SIE._safe_relative(0.0, 4.0) == 0.0
    end
end

end # module StochasticMultichannelValidationTests
