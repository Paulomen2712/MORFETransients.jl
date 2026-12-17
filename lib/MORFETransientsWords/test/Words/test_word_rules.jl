module WordRuleTests

using LinearAlgebra
using Random: MersenneTwister
using StaticArrays: SVector
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# =============================================================================
# What this file is for
# =============================================================================
#
# `words_up_to_degree`'s `word_rule` keyword: `:all` and the one rule that restricts,
# `:input` (the empty word, `(0)`, and every drift-free word over the input letters — the
# bundle chart's set). The restriction is a *modelling* decision, so the tests below are
# about the two things a modelling decision must not break:
#
# 1. that the set it produces is exactly the set the rule names, and is closed under
#    subsequences, which is what `WordSet`'s child table, `SignaturePlan` and the solver's
#    traversal assume; and
# 2. that the solver, both evaluators and the residual sampler do not notice. The
#    strongest form of (2) is the bit-identity in `test 3`: for every word the rule
#    keeps, the coefficient is the *same floating-point number* as the unrestricted
#    solve at the same caps produces. That can only hold if the recurrence for an
#    admissible word never reads an inadmissible one, which is the closure argument in
#    `is_input_admissible`'s docstring — so a failure there is a statement about the
#    recurrence and not about the rule.
#
# The file lives in `test/Words/` because `word_rule` is a `Words` feature, even
# though its third and fourth testsets run a solve: what they assert is that nothing
# outside `Words` has to change.

const RULE_CHANNELS = 2
const RULE_CAP = 5

# =============================================================================
# 1. Enumeration
# =============================================================================

"""
The input set at two channels, parabolic weights, degree cap 5, written out by hand.

Deliberately a literal and not a filter of the generated set: a filter would be the
implementation's own predicate checking the implementation, and would pass if
`is_input_admissible` and the enumerator were wrong in the same way. Every word over the
two input letters of length ≤ 5 (a noise letter weighs 1), plus the two seeds.
"""
function expected_input_words()
    words = Word[empty_word(), time_word()]
    for k in 1:RULE_CAP, code in 0:(2 ^ k - 1)

        push!(words, Word(ntuple(i -> 1 + ((code >> (i - 1)) & 1), k)))
    end
    return words
end

@testset "the input rule enumerates exactly its own set" begin
    expected = expected_input_words()
    # 1 empty + 1 drift + (2 + 4 + 8 + 16 + 32) = 64.
    @test length(expected) == 64
    @test length(Set(expected)) == length(expected)

    set = words_up_to_degree(RULE_CHANNELS, RULE_CAP; word_rule = :input)
    @test Set(set.words) == Set(expected)
    @test length(set) == length(expected)

    # The rule restricts and does not reorder: the storage order is still
    # `(degree, level, lexicographic)`, so the set is a subsequence of the
    # unrestricted set's storage. The solver's degree traversal and the shuffle
    # plan's sort both read that order, so it is asserted rather than assumed.
    unrestricted = words_up_to_degree(RULE_CHANNELS, RULE_CAP)
    kept_ids = [WD.find_in_set(unrestricted, word)::Int for word in set.words]
    @test issorted(kept_ids)
    # what the rule is a restriction of: 119 words by the caps, 107 after Theorem A drops the 12
    # time-leading words no `x·u` needs
    @test length(unrestricted) == 107

    # `is_input_admissible` and the enumerator agree — the check the literal above
    # exists to make non-circular, now that the literal has already passed.
    @test Set(set.words) == Set(filter(is_input_admissible, unrestricted.words))

    @testset "the words the rule excludes, named" begin
        for excluded in (Word(1, 0), Word(0, 1), Word(0, 0), Word(1, 0, 2), Word(2, 2, 0))
            @test !is_input_admissible(excluded)
            @test WD.find_in_set(set, excluded) === nothing
        end
        # ... and the ones it keeps, the cross-channel words and the two seeds included.
        for kept in (empty_word(), time_word(), Word(1), Word(2), Word(1, 2), Word(2, 1),
            Word(1, 1, 1, 1, 1), Word(2, 1, 2))
            @test is_input_admissible(kept)
            @test WD.find_in_set(set, kept) isa Int
        end
    end

    @testset "the keyword's spellings" begin
        @test words_up_to_degree(RULE_CHANNELS, RULE_CAP; word_rule = :all) ==
              unrestricted
        # Two rules and nothing else: an unknown symbol names both, a predicate is not a rule.
        @test_throws ArgumentError words_up_to_degree(
            RULE_CHANNELS, RULE_CAP; word_rule = :blade)
        @test_throws TypeError words_up_to_degree(
            RULE_CHANNELS, RULE_CAP; word_rule = is_input_admissible)

        # `required_dt` still forces `Word(0)` in below its own weight, and the rule
        # admits it, so the two features compose rather than fight.
        forced = words_up_to_degree(
            RULE_CHANNELS, 1; required_dt = true, word_rule = :input)
        @test WD.find_in_set(forced, time_word()) isa Int
        @test Set(forced.words) ==
              Set([empty_word(), Word(1), Word(2), time_word()])

        # The level-capped generator takes the same keyword.
        by_level = words_up_to_level(RULE_CHANNELS, 2; word_rule = :input)
        @test Set(by_level.words) == Set([
            empty_word(), Word(1), Word(2), time_word(),
            Word(1, 1), Word(1, 2), Word(2, 1), Word(2, 2)])
    end
end

# =============================================================================
# 2. Closure
# =============================================================================

@testset "the input set is closed under subsequences" begin
    # Prefix closure is what `WordSet` construction requires and what the
    # enumerator's slot pruning is sound under; substring closure is what
    # `SignaturePlan` requires for Chen's identity; and subsequence closure — the
    # docstring's actual claim — implies both, plus the shuffle-factor closure the
    # solver's transport needs.
    for cap in 1:6, channels in 1:3

        set = words_up_to_degree(channels, cap; word_rule = :input)
        letters_of(word) = collect(Int.(letters(word)))

        # (a) prefixes, asserted over the whole enumerated set.
        @test isempty(findall(
            id -> WD.find_in_set(set, prefix(set[id])) === nothing,
            findall(id -> !isempty(set[id]), eachindex(set))))
        # `_build_prefix_data` would have thrown on construction; this is the same
        # property read off the built set, so a future constructor that stopped
        # checking would still fail here.
        @test all(id -> id == 1 || set.prefix_ids[id] != 0, eachindex(set))

        # (b) contiguous substrings. One assertion over every (word, i, j);
        # the missing substrings, if any, are listed in the failure.
        missing_substrings = [(word, i, j) for word in set.words for i in 1:length(word)
                              for j in i:length(word)
                              if !(WD.find_in_set(set, word[i:j]) isa Int)]
        @test isempty(missing_substrings)

        # (c) every subsequence, which is the claim (b) and (a) are corollaries of (one assertion over every (word, mask)).
        missing_subsequences = Tuple{Word, Int}[]
        for word in set.words
            n = length(word)
            n <= 5 || continue                     # 2^n subsets
            all_letters = letters_of(word)
            for mask in 0:(2 ^ n - 1)
                kept = [all_letters[i] for i in 1:n if (mask >> (i - 1)) & 1 == 1]
                WD.find_in_set(set, Word(kept)) isa Int ||
                    push!(missing_subsequences, (word, mask))
            end
        end
        @test isempty(missing_subsequences)
    end
end

# =============================================================================
# The fixture the two solve testsets share
# =============================================================================
#
# One multiplicative channel and one additive channel on a three-coordinate diagonal
# drift, which is the smallest model that gives the rule something to be a restriction
# of: channel 1 is a `linear_terms` block, so its field has a derivative and words
# ending in `1` propagate; channel 2 is a noise-scale constant plus a quadratic, so it
# anchors `y1` and reads it back. `y1` is the coordinate they meet on, which is what
# makes the drift-tail words `(1,0)` and `(2,0)` — words the rule removes — carry something
# in the unrestricted solve.

const F_LAMBDA_1, F_LAMBDA_2, F_MU = -0.2, -0.5, -1.3
const F_SIGMA, F_KAPPA = 0.4, 0.9    # channel 1, multiplicative on y1 and y3
const F_CONST, F_RHO = 1.7, 0.6      # channel 2, additive on y1, quadratic on y2

function rule_fixture(; max_poly = 2)
    A = Matrix(Diagonal(ComplexF64[F_LAMBDA_1, F_LAMBDA_2, F_MU]))
    B = Matrix{ComplexF64}(I, 3, 3)
    base = linear_model((-A, B), LOAD_SCALE_SYSTEM)

    multiplicative = ComplexF64[F_SIGMA 0 0
                                0 0 0
                                F_KAPPA 0 0]
    channel_1 = LoadContribution(base; linear_terms = (multiplicative,))
    quadratic = MultilinearMap(
        (result, a, b) -> (result[2] += F_RHO * a[1] * b[1]),
        (2,); fully_asymmetric = false)
    channel_2 = LoadContribution(
        base; nonlinear_terms = (
            load_scale_channel(ComplexF64[F_CONST, 0, 0]), quadratic))
    model = StochasticFullOrderModel(base, (channel_1, channel_2))

    mset = all_multiindices_up_to(3, max_poly; min_degree = 1)
    z1_id = monomial_id(mset, SVector(1, 0, 0))
    z2_id = monomial_id(mset, SVector(0, 1, 0))
    eigenvalues = SVector{2, ComplexF64}(F_LAMBDA_1, F_LAMBDA_2)
    modes = ComplexF64[1 0; 0 1; 0 0]

    # The drift is linear, so the deterministic manifold is the eigenspace and the
    # deterministic reduced dynamics is diagonal. Supplied rather than solved, so the
    # two solves below share one seed bit for bit.
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 3, 2, 1, ComplexF64)
    deterministic_W.poly.coefficients[:, 1, z1_id] .= modes[:, 1]
    deterministic_W.poly.coefficients[:, 1, z2_id] .= modes[:, 2]
    deterministic_R.poly.coefficients[1, z1_id] = F_LAMBDA_1
    deterministic_R.poly.coefficients[2, z2_id] = F_LAMBDA_2

    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[F_LAMBDA_1, F_LAMBDA_2], 1.0e-12;
        external_eigenvalues = ComplexF64[0])
    RES.set_resonance!(resonance_set, 1, z1_id, true)
    RES.set_resonance!(resonance_set, 2, z2_id, true)

    return (; model, mset, eigenvalues, modes, left_modes = copy(modes),
        resonance_set, deterministic_W, deterministic_R)
end

"""
Solve on a **supplied** word set, through the same three calls
`_extend_deterministic_solution` makes.

`solve_cohomological_problem` builds its own set from `max_word_degree`,
`letter_weights` and `word_rule`, so this helper exists to drive a **supplied** set —
which is what lets the restricted and unrestricted solves below share one seed and one
cache path and differ in nothing but the word set. Two nested testsets keep the
substitution honest in both directions: the helper reproduces the public entry on the
unrestricted set, and the public entry with `word_rule = :input` reproduces the helper on
the restricted one.
"""
function solve_on_word_set(fixture, word_set; max_word_degree)
    W, R = create_parametrisation_method_objects(
        fixture.deterministic_W, fixture.deterministic_R, word_set)
    resolved = SPM._monomial_word_degree_caps(
        W.poly.multiindex_set, max_word_degree, nothing)
    cache = SPM._build_stochastic_solve_cache(
        fixture.model, W, R, fixture.left_modes, nothing,
        fixture.resonance_set;
        word_degree_caps = nothing,
        max_word_degree = max_word_degree,
        resolved_word_degree_caps = resolved)
    return SPM.solve_stochastic_coefficients!(
        W, R, fixture.model, cache;
        max_word_degree = max_word_degree,
        conjugate_permutation = nothing,
        show_progress = false)
end

# `===`, not `≈` and not `==`: the claim is bit-identity, so `-0.0` against `0.0` is a
# difference and two `NaN`s are not. Returns the first differing slot, so a failure
# names a `(coefficient, order, monomial, word)` rather than reporting `false`.
function first_difference(restricted, unrestricted, restricted_set, unrestricted_set)
    a = coefficients(restricted)
    b = coefficients(unrestricted)
    for (restricted_word_id, word) in enumerate(restricted_set.words)
        unrestricted_word_id = WD.find_in_set(unrestricted_set, word)::Int
        left = selectdim(a, ndims(a), restricted_word_id)
        right = selectdim(b, ndims(b), unrestricted_word_id)
        for slot in CartesianIndices(left)
            left[slot] === right[slot] && continue
            return (; word, slot = Tuple(slot),
                restricted = left[slot], unrestricted = right[slot])
        end
    end
    return nothing
end

# =============================================================================
# 3. The solve does not notice
# =============================================================================

@testset "restricted coefficients are bit-identical to unrestricted ones" begin
    fixture = rule_fixture()
    unrestricted_set = words_up_to_degree(
        RULE_CHANNELS, RULE_CAP; required_dt = true)
    restricted_set = words_up_to_degree(
        RULE_CHANNELS, RULE_CAP; required_dt = true, word_rule = :input)
    @test length(restricted_set) == 64
    @test length(unrestricted_set) == 107     # 119 by the caps, Theorem A drops 12

    W_full, R_full = solve_on_word_set(
        fixture, unrestricted_set; max_word_degree = RULE_CAP)
    W_input, R_input = solve_on_word_set(
        fixture, restricted_set; max_word_degree = RULE_CAP)

    # The fixture must actually exercise the words the rule keeps, or the comparison
    # below is a comparison of zeros. `(2)` is channel 2's anchor, and at least one of the
    # cross-channel words `(2,1)`, `(1,2)` the input rule keeps is live.
    live(word) = any(!iszero, coefficients(W_input)[:, :, :, word_id(restricted_set, word)])
    @test live(Word(2)) && live(Word(1))
    @test live(Word(2, 1)) || live(Word(1, 2))

    W_difference = first_difference(
        W_input, W_full, restricted_set, unrestricted_set)
    @test W_difference === nothing
    R_difference = first_difference(
        R_input, R_full, restricted_set, unrestricted_set)
    @test R_difference === nothing
    # A failure of either is a finding about the recurrence, not about the rule, so
    # say so where it is read rather than in a log.
    if W_difference !== nothing || R_difference !== nothing
        @info """
        The restricted solve moved a coefficient the rule keeps. The recurrence for
        an admissible word read an inadmissible one; see `is_input_admissible`'s
        closure argument.
        """ W_difference R_difference
    end

    # The unrestricted set does carry the words the rule removes, and they are not
    # all zero — so the two solves are genuinely different objects and the identity
    # above is a statement rather than an accident of an empty difference.
    @test any(!iszero, coefficients(W_full)[
        :, :, :, word_id(unrestricted_set, Word(1, 0))])

    @testset "the helper is the public solve path" begin
        W_public, R_public = solve_cohomological_problem(
            fixture.model, fixture.mset, fixture.eigenvalues, fixture.modes,
            fixture.left_modes, fixture.resonance_set;
            max_word_degree = RULE_CAP,
            deterministic_solution = (
                fixture.deterministic_W, fixture.deterministic_R),
            show_progress = false)
        @test W_public.poly.word_set == unrestricted_set
        @test all(coefficients(W_public) .=== coefficients(W_full))
        @test all(coefficients(R_public) .=== coefficients(R_full))
    end

    # The other direction: the public entry builds the restricted set itself.
    @testset "the public entry takes word_rule = :input" begin
        W_public, R_public = solve_cohomological_problem(
            fixture.model, fixture.mset, fixture.eigenvalues, fixture.modes,
            fixture.left_modes, fixture.resonance_set;
            max_word_degree = RULE_CAP,
            word_rule = :input,
            deterministic_solution = (
                fixture.deterministic_W, fixture.deterministic_R),
            show_progress = false)
        @test length(W_public.poly.word_set) == 64
        @test W_public.poly.word_set == restricted_set
        @test all(coefficients(W_public) .=== coefficients(W_input))
        @test all(coefficients(R_public) .=== coefficients(R_input))
    end

    # `:all` is the default, so the keyword cannot have moved what every other page and
    # test in the suite gets. Asserted rather than assumed: this is the line that would
    # fail if threading `word_rule` had changed the unrestricted set by one word.
    @testset "word_rule defaults to :all" begin
        W_default, _ = solve_cohomological_problem(
            fixture.model, fixture.mset, fixture.eigenvalues, fixture.modes,
            fixture.left_modes, fixture.resonance_set;
            max_word_degree = RULE_CAP,
            word_rule = :all,
            deterministic_solution = (
                fixture.deterministic_W, fixture.deterministic_R),
            show_progress = false)
        @test W_default.poly.word_set == unrestricted_set
        @test all(coefficients(W_default) .=== coefficients(W_full))
    end
end

# =============================================================================
# 4. The consumers do not notice
# =============================================================================

@testset "evaluators and the residual sampler run on the restricted pair" begin
    fixture = rule_fixture()
    restricted_set = words_up_to_degree(
        RULE_CHANNELS, RULE_CAP; required_dt = true, word_rule = :input)
    W, R = solve_on_word_set(
        fixture, restricted_set; max_word_degree = RULE_CAP)

    # Chen's identity on the restricted set: `SignaturePlan` throws naming the
    # missing factor if the set is not substring-closed, so constructing one is
    # itself the assertion.
    plan = SignaturePlan(restricted_set)
    @test plan.word_set === restricted_set

    # A three-row path: the drift row and one row per channel, in the
    # `(channel, sample)` layout every entry point here uses.
    rng = MersenneTwister(11)
    dt, n_steps = 0.01, 8
    increments = zeros(Float64, RULE_CHANNELS + 1, n_steps)
    increments[1, :] .= dt
    increments[2:end, :] .= sqrt(dt) .* randn(rng, RULE_CHANNELS, n_steps)
    path = hcat(zeros(RULE_CHANNELS + 1), cumsum(increments; dims = 2))

    signatures = iterated_stratonovich_integrals(
        path, plan, ChenCache(ComplexF64, plan))
    @test length(signatures) == length(restricted_set)
    @test all(isfinite, signatures)
    @test signatures[1] == 1                     # the empty word integrates to 1

    z = ComplexF64[0.11, -0.07, 0.3]             # two masters and the noise scale

    # Evaluator 1: the parametrisation's polynomial, `sum_I W_I(z) J_I`, which
    # returns the embedded state in the `(dimension, order)` layout.
    embedded = evaluate_with_signatures(W.poly, z, signatures)
    @test size(embedded) == (3, 1)
    @test all(isfinite, embedded)

    # Evaluator 2: the reduced dynamics, which splits its words by last letter into
    # one column per channel. A word whose child in the set is missing contributes
    # nothing — the restricted set is exactly a set with many such words, and this
    # is the evaluator that walks that transition.
    fields = evaluate_with_signatures(R, z, signatures)
    @test size(fields) == (3, RULE_CHANNELS + 1)
    @test all(isfinite, fields)

    # The residual sampler, which draws its own paths from the set's grading.
    norms = stochastic_invariance_error_norms(
        fixture.model, W, R;
        n_samples = 24, amplitude = 0.05,
        rng = MersenneTwister(2026))
    @test isfinite(norms.rms)
    @test isfinite(norms.relative)
    @test norms.rms >= 0
    @test length(norms.by_channel) == RULE_CHANNELS + 1
    @test all(isfinite, norms.by_channel)
end

# =============================================================================
# 5. The `:input` rule's named words and S6's regularity grading
# =============================================================================
#
# Testset (d) of the retired tail rule's tests, kept here: it never read the tail.

@testset "(d) the :input word rule and S6's regularity grading" begin
    set = words_up_to_degree(
        2, 4; include_dt = true, required_dt = true, word_rule = :input)
    @test WD.find_in_set(set, Word(1, 2)) !== nothing           # cross-channel kept
    @test WD.find_in_set(set, Word(2, 1, 1)) !== nothing
    @test WD.find_in_set(set, Word(1, 0)) === nothing           # no drift letter on an input word
    @test WD.find_in_set(set, Word(0, 1)) === nothing           # leading drift: zero by Theorem A
    @test WD.find_in_set(set, Word(0)) !== nothing
    @test all(w -> isempty(w) || w == Word(0) || all(!iszero, WD.letters(w)), set.words)
    @test is_input_admissible(Word(1, 2)) && !is_input_admissible(Word(1, 0))
    # every drift-free word of the :all set is in the :input set
    all_set = words_up_to_degree(2, 4; include_dt = true, required_dt = true)
    @test Set(w for w in all_set.words if !(0 in WD.letters(w)) || w == Word(0)) ==
          Set(set.words)
    # S6: the regularity grading; the old names unchanged
    @test default_letter_weights(3) == [2, 1, 1, 1]
    @test bounded_variation_letter_weights(2) == [2, 2, 2]
    @test default_letter_weights(0) == [2]
    @test regularity_letter_weights([0.5, 1.0]) == [2, 1, 2]
    @test regularity_letter_weights(fill(0.5, 2)) == default_letter_weights(2)
    @test_throws ArgumentError regularity_letter_weights([1.5])
end

end # module
