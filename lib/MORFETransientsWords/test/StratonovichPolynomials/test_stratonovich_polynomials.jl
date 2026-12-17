module StratonovichPolynomialTests

using Test
using Random: MersenneTwister
using StaticArrays: SVector
import MORFE
import MORFETransients
import MORFETransientsWords
using MORFE.Multiindices: all_multiindices_up_to, find_in_set
using MORFETransientsWords.StratonovichPolynomials
using MORFETransients.Drivers:
                                    brownian_increments, stored_increments, path_increments,
                                    force_increments, harmonic_force_increments,
                                    step_force_increments, gaussian_force_increments,
                                    rectangular_force_increments,
                                    triangular_force_increments
using MORFETransientsWords.Words:
                                  Word, WordSet, empty_word, words_up_to_degree

function _term_ids(polynomial, exponent, word)
    monomial_id = find_in_set(multiindex_set(polynomial), exponent)
    word_id = MORFETransientsWords.Words.find_in_set(word_set(polynomial), word)
    monomial_id === nothing && throw(KeyError(exponent))
    word_id === nothing && throw(KeyError(word))
    return Int(monomial_id), Int(word_id)
end

function _coefficient_block(polynomial, monomial_id::Int, word_id::Int)
    coefficient_array = coefficients(polynomial)
    if ndims(coefficient_array) == 2
        return coefficient_array[monomial_id, word_id]
    end
    leading_indices = ntuple(_ -> Colon(), ndims(coefficient_array) - 2)
    return @view coefficient_array[
        leading_indices..., monomial_id, word_id]
end

function _coefficient(polynomial, exponent, word)
    monomial_id, word_id = _term_ids(polynomial, exponent, word)
    return _coefficient_block(polynomial, monomial_id, word_id)
end

function _set_coefficient!(polynomial, exponent, word, value)
    monomial_id, word_id = _term_ids(polynomial, exponent, word)
    coefficient_array = coefficients(polynomial)
    if ndims(coefficient_array) == 2
        coefficient_array[monomial_id, word_id] = value
    else
        _coefficient_block(polynomial, monomial_id, word_id) .= value
    end
    return polynomial
end

function _nonzero_terms(polynomial)
    mset = multiindex_set(polynomial)
    wset = word_set(polynomial)
    return (
        (mset[monomial_id], wset[word_id],
            _coefficient_block(polynomial, monomial_id, word_id))
    for word_id in 1:n_words(polynomial)
    for monomial_id in 1:nmonomials(polynomial)
    if !iszero(_coefficient_block(
        polynomial, monomial_id, word_id))
    )
end

function _fixture_from_pairs(pairs)
    isempty(pairs) && throw(ArgumentError(
        "Cannot infer bases from an empty pair list."))
    exponents = [Int.(pair.first[1]) for pair in pairs]
    words = [pair.first[2] for pair in pairs]
    mset = MORFE.Multiindices.MultiindexSet(exponents)
    wset = WordSet(words)
    T = promote_type((typeof(pair.second) for pair in pairs)...)
    polynomial = zero(DenseStratonovichPolynomial{T}, mset, wset)
    for pair in pairs
        monomial_id, word_id = _term_ids(polynomial, pair.first[1], pair.first[2])
        polynomial.coefficients[monomial_id, word_id] += pair.second
    end
    return polynomial
end

@testset "StratonovichPolynomials module" begin
    @testset "Scalar storage" begin
        mset = all_multiindices_up_to(2, 1)
        wset = words_up_to_degree(1, 2; include_dt = false)
        p = zero(DenseStratonovichPolynomial{Float64}, mset, wset)

        @test coeff_shape(p) == ()
        @test nmonomials(p) == length(mset)
        @test n_words(p) == length(wset)
        @test size(coefficients(p)) == (length(mset), length(wset))

        mi = find_in_set(mset, [1, 0])::Int
        wi = MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int
        p.coefficients[mi, wi] = 3.5

        @test _term_ids(p, (1, 0), Word(1)) == (mi, wi)
        @test _term_ids(p, [1, 0], Word(1)) == (mi, wi)
        @test p[Word(1)].multiindex_set === mset
        @test parent(p[Word(1)].coefficients) === p.coefficients
        @test p[Word(1)].coefficients[mi] == p.coefficients[mi, wi]
        @test p[wi].coefficients[mi] == p.coefficients[mi, wi]
        p[Word(1)].coefficients[mi] = 3.75
        @test p.coefficients[mi, wi] == 3.75
        p.coefficients[mi, wi] = 3.5
        @test _coefficient(p, [1, 0], Word(1)) == 3.5
        @test _coefficient(p, (1, 0), Word(1)) == 3.5
        @test _coefficient_block(p, mi, wi) == 3.5
        @test find_in_set(mset, [2, 0]) === nothing
        _set_coefficient!(p, [1, 0], Word(1), 4.5)
        @test p.coefficients[mi, wi] == 4.5

        terms = collect(_nonzero_terms(p))
        @test length(terms) == 1
        @test terms[1] == (mset[mi], wset[wi], 4.5)
    end

    @testset "On-demand polynomial views" begin
        mset = MORFE.Multiindices.MultiindexSet(
            [[0, 0], [2, 0], [0, 3], [1, 1]])
        wset = words_up_to_degree(1, 2; include_dt = false)
        p = zero(DenseStratonovichPolynomial{Float64}, (2,), mset, wset)

        @test !(:polynomials in fieldnames(typeof(p)))
        @test fieldtype(typeof(p), :word_set) === typeof(wset)
        @test p.word_set === wset
        # The per-variable maxima are cached on the stochastic polynomial, not on the
        # multiindex set: `MultiindexSet` is MORFE's, is serialised inside every saved
        # ROM, and would pay an O(L*NVAR) reduce on every construction for a field only
        # this package reads. Grlex sorts by total degree, so `[0, 3]` is not last and
        # the maxima cannot be read off the final exponent.
        @test p.max_exponents == SVector(2, 3)

        wi = MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int
        mi = find_in_set(mset, [1, 1])::Int
        first_view = word_polynomial(p, wi)
        second_view = word_polynomial(p, wi)
        @test parent(first_view.coefficients) === p.coefficients
        @test parent(second_view.coefficients) === p.coefficients
        @test first_view.multiindex_set === mset
        @test first_view.max_exponents == p.max_exponents
        @test second_view.max_exponents == p.max_exponents
        first_view.coefficients[:, mi] .= [3.0, -4.0]
        @test p.coefficients[:, mi, wi] == [3.0, -4.0]
    end

    @testset "Vector-valued storage" begin
        mset = all_multiindices_up_to(2, 1)
        wset = words_up_to_degree(1, 1; include_dt = false)
        p = zero(DenseStratonovichPolynomial{Float64}, (2,), mset, wset)

        @test coeff_shape(p) == (2,)
        @test size(coefficients(p)) == (2, length(mset), length(wset))

        mi = find_in_set(mset, [0, 1])::Int
        wi = MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int
        p.coefficients[:, mi, wi] = [1.0, -2.0]
        @test collect(p[Word(1)].coefficients[:, mi]) == [1.0, -2.0]
        _set_coefficient!(p, [0, 1], Word(1), [1.5, -2.5])

        c = _coefficient(p, [0, 1], Word(1))
        @test collect(c) == [1.5, -2.5]
        @test collect(_coefficient_block(p, mi, wi)) == [1.5, -2.5]
        c[1] = 4.0
        @test p.coefficients[1, mi, wi] == 4.0
    end

    @testset "Tensor-valued storage" begin
        mset = all_multiindices_up_to(1, 1)
        wset = words_up_to_degree(1, 1; include_dt = false)
        p = zero(DenseStratonovichPolynomial{Float64}, (2, 2), mset, wset)
        mi = find_in_set(mset, [1])::Int
        wi = MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int
        value = [1.0 2.0; 3.0 4.0]

        _set_coefficient!(p, [1], Word(1), value)
        @test find_in_set(mset, [2]) === nothing
        @test _coefficient_block(p, mi, wi) == value
        block = _coefficient(p, [1], Word(1))
        block[1, 1] = -1.0
        @test p.coefficients[1, 1, mi, wi] == -1.0

        signatures = zeros(length(wset))
        signatures[wi] = 0.5
        @test evaluate_with_signatures(p, [2.0], signatures) ==
              [-1.0 2.0; 3.0 4.0]
    end

    @testset "Construction from pairs" begin
        pairs = [
            ([1, 0], Word(1)) => 2.0,
            ([0, 1], empty_word()) => -1.0,
            ([1, 0], Word(1)) => 3.0
        ]
        p = _fixture_from_pairs(pairs)

        @test _coefficient(p, [1, 0], Word(1)) == 5.0
        @test _coefficient(p, [0, 1], empty_word()) == -1.0
        @test length(collect(_nonzero_terms(p))) == 2
    end

    @testset "Chen evaluation" begin
        mset = all_multiindices_up_to(1, 1)
        wset = words_up_to_degree(1, 4)
        X = [0.0 1.0 2.0;
             0.0 0.5 1.5]

        sig = iterated_stratonovich_integrals(X, wset)
        plan = SignaturePlan(wset)
        @test fieldnames(SignaturePlan) == (
            :word_set, :levels, :split_offsets,
            :split_prefix_ids, :split_suffix_ids)
        @test plan.word_set === wset
        @test plan.levels == length.(wset.words)
        for (word_id, word) in enumerate(plan.word_set)
            first_split = plan.split_offsets[word_id]
            last_split = plan.split_offsets[word_id + 1] - 1
            split_ids = first_split:last_split
            expected_prefix_ids = Int[plan.word_set.index[word[1:split]]
                                      for split in 0:length(word)]
            expected_suffix_ids = Int[plan.word_set.index[word[(split + 1):end]]
                                      for split in 0:length(word)]
            @test plan.split_prefix_ids[split_ids] == expected_prefix_ids
            @test plan.split_suffix_ids[split_ids] == expected_suffix_ids
        end
        cache = ChenCache(Float64, plan)
        cached_sig = fill(NaN, length(wset))
        signature_storage = cache.signatures
        next_storage = cache.next_signatures
        iterated_stratonovich_integrals!(cached_sig, X, plan, cache)
        @test cached_sig ≈ sig

        streamed_sig = fill(NaN, length(wset))
        generator! = function (increments, step)
            @inbounds for channel in eachindex(increments)
                increments[channel] = X[channel, step + 1] - X[channel, step]
            end
            return nothing
        end
        iterated_stratonovich_integrals!(
            streamed_sig, generator!, size(X, 2) - 1, plan, cache)
        @test streamed_sig == cached_sig
        @test_throws ArgumentError iterated_stratonovich_integrals!(
            streamed_sig, generator!, -1, plan, cache)

        X_second = [0.0 0.25 1.0;
                    0.0 -0.5 0.25]
        expected_second = iterated_stratonovich_integrals(X_second, wset)
        iterated_stratonovich_integrals!(
            cached_sig, X_second, plan, cache)
        @test cached_sig ≈ expected_second
        @test cache.signatures === signature_storage
        @test cache.next_signatures === next_storage
        @test sig[MORFETransientsWords.Words.find_in_set(wset, empty_word())::Int] == 1.0
        @test sig[MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int] ≈ 1.5
        @test sig[MORFETransientsWords.Words.find_in_set(wset, Word(1, 1))::Int] ≈
              0.5 * 1.5^2
        @test sig[MORFETransientsWords.Words.find_in_set(wset, Word(1, 1, 1, 1))::Int] ≈
              1.5^4 / factorial(4)
        @test sig[MORFETransientsWords.Words.find_in_set(wset, Word(0))::Int] ≈ 2.0

        # A word set that is prefix-closed but not substring-closed is
        # rejected while the plan is built, rather than silently closed over.
        # `Word(1, 0)` splits into `Word(1)` and `Word(0)`, and `Word(0)` is
        # absent.
        incomplete = WordSet(
            Word[empty_word(), Word(1), Word(1, 0), Word(1, 0, 1)];
            noise_count = 1
        )
        @test_throws ArgumentError SignaturePlan(incomplete)
        missing_factor_error = try
            SignaturePlan(incomplete)
            nothing
        catch err
            err
        end
        @test occursin("Word(0)", missing_factor_error.msg)
        @test occursin("Word(1, 0)", missing_factor_error.msg)

        # The mathematical content of the closure that used to be built
        # automatically: supplying the missing substrings by hand reproduces
        # the same signature as the full degree-bounded set. That is what the
        # caller is now asked to do, so it must still hold.
        completed = WordSet(
            Word[empty_word(), Word(0), Word(1), Word(0, 1), Word(1, 0),
                Word(1, 0, 1)];
            noise_count = 1
        )
        completed_plan = SignaturePlan(completed)
        completed_sig = iterated_stratonovich_integrals(
            X, completed_plan, ChenCache(Float64, completed_plan))
        @test completed_sig[
            MORFETransientsWords.Words.find_in_set(completed, Word(1, 0, 1))::Int] ≈
              sig[MORFETransientsWords.Words.find_in_set(wset, Word(1, 0, 1))::Int]

        p = zero(DenseStratonovichPolynomial{Float64}, mset, wset)
        _set_coefficient!(p, [0], empty_word(), 2.0)
        _set_coefficient!(p, [1], Word(1), 3.0)
        @test evaluate(p, [2.0], X) ≈ 2.0 + 3.0 * 2.0 * 1.5

        wi1 = MORFETransientsWords.Words.find_in_set(wset, Word(1))::Int
        @test word_polynomial(p, wi1) isa MORFE.Polynomials.DensePolynomial
        # Word IDs are accepted as `Integer`, not `Int`: `IDT` is a storage
        # width, so a caller holding an ID out of a narrow `WordSet` must not
        # hit a `MethodError`.
        @test word_polynomial(p, UInt32(wi1)).coefficients ==
              word_polynomial(p, wi1).coefficients
        @test p[UInt32(wi1)].coefficients == p[wi1].coefficients
        word_polynomial(p, wi1).coefficients .= 0.0
        @test evaluate(p, [2.0], X) ≈ 2.0
        @test iterated_stratonovich_integrals(X, wset)[MORFETransientsWords.Words.find_in_set(
            wset, Word(1))::Int] ≈
              1.5

        _set_coefficient!(p, [1], Word(1), 3.0)
        evaluation_cache = PolynomialCache(Float64, p)
        monomial_storage = evaluation_cache.monomials
        power_storage = copy(evaluation_cache.powers)
        scalar_result = Ref(NaN)
        evaluate_with_signatures!(
            scalar_result, p, [2.0], sig, evaluation_cache)
        @test scalar_result[] ≈
              evaluate_with_signatures(p, [2.0], sig)
        evaluate_with_signatures!(
            scalar_result, p, [0.0], zeros(length(sig)), evaluation_cache)
        @test iszero(scalar_result[])
        @test evaluation_cache.monomials === monomial_storage
        @test all(
            evaluation_cache.powers[i] === power_storage[i]
        for i in eachindex(power_storage))

        q = zero(DenseStratonovichPolynomial{Float64}, (2,), mset, wset)
        _set_coefficient!(q, [0], empty_word(), [1.0, 2.0])
        _set_coefficient!(q, [1], Word(1), [2.0, -1.0])
        vector_cache = PolynomialCache(Float64, q)
        vector_result = fill(NaN, 2)
        evaluate_with_signatures!(
            vector_result, q, [3.0], sig, vector_cache)
        @test vector_result ≈
              evaluate_with_signatures(q, [3.0], sig)
        evaluate_with_signatures!(
            vector_result, q, [0.0], zeros(length(sig)), vector_cache)
        @test all(iszero, vector_result)
        @test collect(evaluate(q, [3.0], X)) ≈ [1.0, 2.0] + 1.5 .* [6.0, -3.0]
    end

    # Chen composition **across a split**: compute two window signatures
    # independently and combine them by the plan's Chen product.
    #
    # The "Chen evaluation" testset above is thorough about the *plan*, but both
    # sides of every comparison in it stream the same segmentation of the same
    # path — nothing there composes two independently computed windows. Its
    # closed forms are repeated-letter words too, where J_(1,1) = ΔX²/2 holds for
    # any segmentation, so they pass whether or not composition is right.
    #
    # The discriminating case is a *mixed* word: J_(1,0) ≠ J_(0,1), and their
    # split sums differ term by term.
    @testset "Chen composition across a split" begin
        # Degree 4, so `Word(1, 0, 1)` (1 + 2 + 1) is in the set.
        wset = words_up_to_degree(2, 4)
        plan = SignaturePlan(wset)
        word_index_of(word) = MORFETransientsWords.Words.find_in_set(wset, word)::Int

        # Row 1 is time; rows 2 and 3 are noise letters 1 and 2. Deliberately
        # irregular, so no accidental symmetry lets the two orderings agree.
        X = [0.0 0.4 0.9 1.7 2.0
             0.0 0.3 -0.2 0.6 1.1
             0.0 -0.5 0.4 0.1 -0.3]
        split_step = 3   # interior: two increments either side

        full = iterated_stratonovich_integrals(X, wset)
        first_window = iterated_stratonovich_integrals(
            X[:, 1:split_step], wset)
        second_window = iterated_stratonovich_integrals(
            X[:, split_step:end], wset)

        # J_I[t0, t2] = Σ_{I = U·V} J_U[t0, t1] · J_V[t1, t2].
        function compose(; drop = 0)
            composed = zeros(Float64, length(wset))
            for index in 1:length(wset)
                for split in plan.split_offsets[index]:(
                        plan.split_offsets[index + 1] - 1)
                    split == drop && continue
                    composed[index] += first_window[plan.split_prefix_ids[split]] *
                                       second_window[plan.split_suffix_ids[split]]
                end
            end
            return composed
        end

        @test compose() ≈ full

        # The windows are genuinely independent halves: neither alone is the
        # whole, so the agreement above is not two names for one computation.
        @test !isapprox(first_window, full)
        @test !isapprox(second_window, full)

        composed = compose()
        for word in (
            Word(1, 0), Word(0, 1), Word(1, 2), Word(2, 1), Word(1, 0, 1))
            @test composed[word_index_of(word)] ≈ full[word_index_of(word)]
        end

        # …and the mixed pairs really do differ, so matching them means
        # something. A repeated-letter word could not tell a correct Chen
        # product from several wrong ones.
        @test !isapprox(
            full[word_index_of(Word(1, 0))], full[word_index_of(Word(0, 1))])
        @test !isapprox(
            full[word_index_of(Word(1, 2))], full[word_index_of(Word(2, 1))])

        # Negative control, kept in the suite rather than run once by hand:
        # dropping the interior split of `Word(1, 0)` — its J_(1)·J_(0) cross
        # term — must break the identity it is part of.
        interior = plan.split_offsets[word_index_of(Word(1, 0))] + 1
        @test plan.split_prefix_ids[interior] == word_index_of(Word(1))
        @test plan.split_suffix_ids[interior] == word_index_of(Word(0))
        @test !isapprox(
            compose(; drop = interior)[word_index_of(Word(1, 0))],
            full[word_index_of(Word(1, 0))])
    end

    @testset "Separate Chen and polynomial caches" begin
        # Locks in the cache split: a `PolynomialCache` must not be accepted
        # where a `ChenCache` is required. One combined type made that a valid
        # value and an invalid argument, which only runtime checks could catch;
        # split, it is a MethodError at dispatch.
        mset = all_multiindices_up_to(1, 1)
        wset = words_up_to_degree(1, 3)
        plan = SignaturePlan(wset)
        p = zero(DenseStratonovichPolynomial{Float64}, mset, wset)
        X = [0.0 1.0; 0.0 0.5]

        @test !isdefined(MORFETransientsWords.StratonovichPolynomials, :SignatureCache)
        @test fieldnames(ChenCache) == (
            :signatures, :next_signatures, :local_signatures, :increments)
        @test fieldnames(PolynomialCache) == (:monomials, :powers)

        chen_cache = ChenCache(Float64, plan)
        polynomial_cache = PolynomialCache(Float64, p)
        @test all(!isempty,
            (
                chen_cache.signatures,
                chen_cache.next_signatures,
                chen_cache.local_signatures,
                chen_cache.increments
            ))
        @test !isempty(polynomial_cache.monomials)
        @test !isempty(polynomial_cache.powers)

        signatures = fill(NaN, length(wset))
        @test_throws MethodError iterated_stratonovich_integrals!(
            signatures, X, plan, polynomial_cache)
        iterated_stratonovich_integrals!(signatures, X, plan, chen_cache)
        @test_throws MethodError evaluate_with_signatures!(
            Ref(NaN), p, [1.0], signatures, chen_cache)
    end

    @testset "Driving-path generators" begin
        wset = words_up_to_degree(2, 3)
        plan = SignaturePlan(wset)
        channels = wset.noise_count + 1
        dt = 0.05
        n_steps = 6

        # `stored_increments` against the matrix entry point. The path matrix
        # is the running sum of the same increments, so the two entry points
        # must agree -- to tolerance, not bitwise: the matrix method recovers
        # each increment as a difference of accumulated sums, and that
        # subtraction is not exact in floating point.
        drawn = randn(MersenneTwister(11), channels, n_steps)
        drawn[1, :] .= dt
        path = hcat(zeros(channels), cumsum(drawn; dims = 2))

        from_matrix = iterated_stratonovich_integrals(
            path, plan, ChenCache(Float64, plan))
        from_stored = fill(NaN, length(wset))
        iterated_stratonovich_integrals!(
            from_stored,
            stored_increments(drawn),
            n_steps,
            plan,
            ChenCache(Float64, plan)
        )
        @test from_stored ≈ from_matrix

        # Feeding the increments back through a matrix of *exactly* those
        # partial sums is what makes the two paths bit-identical: the same
        # generator, reached through both entry points.
        replayed = fill(NaN, length(wset))
        iterated_stratonovich_integrals!(
            replayed,
            (increments, step) -> begin
                @inbounds for channel in eachindex(increments)
                    increments[channel] = path[channel, step + 1] - path[channel, step]
                end
                return nothing
            end,
            n_steps,
            plan,
            ChenCache(Float64, plan)
        )
        @test replayed == from_matrix

        # `brownian_increments` puts `dt` on the drift channel exactly, and
        # `sqrt(dt) * N(0,1)` on each noise channel.
        buffer = fill(NaN, channels)
        generator = brownian_increments(dt; rng = MersenneTwister(3))
        generator(buffer, 1)
        @test buffer[1] === dt
        reference = sqrt(dt) .* randn(MersenneTwister(3), channels - 1)
        @test buffer[2:end] == reference

        # Seeded reproducibility: the demos validate against stored references,
        # so identical seeds must give identical trajectories.
        first_run = fill(NaN, length(wset))
        second_run = fill(NaN, length(wset))
        for (result, seed_rng) in (
            (first_run, MersenneTwister(23)),
            (second_run, MersenneTwister(23))
        )
            iterated_stratonovich_integrals!(
                result,
                brownian_increments(dt; rng = seed_rng),
                n_steps,
                plan,
                ChenCache(Float64, plan)
            )
        end
        @test first_run == second_run
        @test first_run[MORFETransientsWords.Words.EMPTY_WORD_ID] == 1.0
        # Total elapsed time is the drift letter's signature, and it is exact.
        @test first_run[MORFETransientsWords.Words.find_in_set(wset, Word(0))::Int] ≈
              n_steps * dt

        @test_throws ArgumentError brownian_increments(-1.0)

        # `stored_increments` reads under `@inbounds`, so both guards stand in
        # front of an out-of-bounds read of arbitrary memory -- the failure
        # mode is silently wrong signatures, not an exception.
        short = randn(MersenneTwister(5), channels - 1, n_steps)
        @test_throws DimensionMismatch stored_increments(short)(buffer, 1)
        replay = stored_increments(drawn)
        @test_throws BoundsError replay(buffer, 0)
        @test_throws BoundsError replay(buffer, n_steps + 1)
    end

    @testset "Prescribed paths and deterministic forces" begin
        wset = words_up_to_degree(2, 3)
        channels = wset.noise_count + 1
        dt = 0.05
        n_steps = 6
        buffer = fill(NaN, channels)

        # A constant force reproduces `f * dt` on its channel and leaves every
        # other noise channel at zero; index 1 always carries `dt`.
        force_increments(dt, t -> 3.0; channel = 2)(buffer, 4)
        @test buffer[1] === dt
        @test buffer[2] == 0.0
        @test buffer[3] ≈ 3.0 * dt

        # The two semantics differ by an evaluation point, which is the whole
        # reason they are separate entry points: a force is sampled at the step
        # midpoint, a path is differenced at the endpoints.
        force_increments(dt, identity; channel = 1)(buffer, 4)
        @test buffer[2] ≈ (4 - 0.5) * dt * dt
        path_increments(dt, identity; channel = 1)(buffer, 4)
        @test buffer[2] ≈ dt

        # `path_increments` against the matrix entry point, on the same sampled
        # path. The matrix method differences the samples itself, so agreement
        # here is what makes the pairing testable.
        plan = SignaturePlan(wset)
        path(t) = sinpi(2 * t) + 0.5 * t^2
        samples = zeros(channels, n_steps + 1)
        samples[1, :] .= (0:n_steps) .* dt
        samples[2, :] .= path.((0:n_steps) .* dt)
        from_matrix = iterated_stratonovich_integrals(
            samples, plan, ChenCache(Float64, plan))
        from_path = fill(NaN, length(wset))
        iterated_stratonovich_integrals!(
            from_path,
            path_increments(dt, path; channel = 1),
            n_steps,
            plan,
            ChenCache(Float64, plan)
        )
        @test from_path ≈ from_matrix

        # The named force sources are wrappers around `force_increments`,
        # so each is checked against the midpoint rule applied to its own
        # closed form rather than re-deriving the quadrature.
        midpoint = (4 - 0.5) * dt
        harmonic_force_increments(
            dt, 2.0, 3.0; phase = 0.25, channel = 2)(buffer, 4)
        @test buffer[3] ≈ 2.0 * sin(3.0 * midpoint + 0.25) * dt

        step_force_increments(dt, 7.0; onset = 0.1, channel = 1)(buffer, 4)
        @test buffer[2] ≈ 7.0 * dt
        step_force_increments(dt, 7.0; onset = 10.0, channel = 1)(buffer, 4)
        @test buffer[2] == 0.0

        gaussian = gaussian_force_increments(
            dt, 2.0, midpoint, 0.2; channel = 2)
        gaussian(buffer, 4)
        @test buffer[1] === dt
        @test buffer[2] == 0.0
        @test buffer[3] ≈ 2.0 * dt

        rectangle = rectangular_force_increments(
            dt, 4.0, midpoint, 2dt; channel = 2)
        rectangle(buffer, 4)
        @test buffer[1] === dt
        @test buffer[2] == 0.0
        @test buffer[3] ≈ 4.0 * dt
        # The end is excluded: step 6 has midpoint `midpoint + 2dt`.
        rectangle(buffer, 6)
        @test buffer[3] == 0.0

        gaussian_reference = force_increments(
            dt,
            t -> 1.7 * exp(-0.5 * ((t - 0.13) / 0.08)^2)
        )
        gaussian_wrapper = gaussian_force_increments(
            dt, 1.7, 0.13, 0.08)
        reference_buffer = similar(buffer)
        wrapper_buffer = similar(buffer)
        for step in 1:n_steps
            gaussian_reference(reference_buffer, step)
            gaussian_wrapper(wrapper_buffer, step)
            @test wrapper_buffer ≈ reference_buffer
        end

        # Zero-mean triangle: zero at t = 0, peak at a quarter period, back
        # through zero at half a period.
        period = 8 * dt
        triangle = triangular_force_increments(
            dt, 5.0, period; channel = 1)
        sampled_at(t) = begin
            triangle(buffer, (t / dt) + 0.5)
            buffer[2] / dt
        end
        @test sampled_at(0.0) ≈ 0.0 atol = 1.0e-12
        @test sampled_at(period / 4) ≈ 5.0
        @test sampled_at(period / 2) ≈ 0.0 atol = 1.0e-12
        @test sampled_at(3 * period / 4) ≈ -5.0

        @test_throws ArgumentError force_increments(dt, identity; channel = 0)
        @test_throws ArgumentError path_increments(-1.0, identity)
        @test_throws ArgumentError gaussian_force_increments(
            dt, 1.0, 0.0, 0.0)
        @test_throws ArgumentError rectangular_force_increments(
            dt, 1.0, 0.0, 0.0)
        @test_throws ArgumentError triangular_force_increments(dt, 1.0, 0.0)

        # Both write under `@inbounds`, so an unchecked `channel` above the
        # plan's `noise_count` is an out-of-bounds *write* rather than an
        # exception -- strictly worse than the read `stored_increments`
        # guards, and silent every step. The buffer comes from a real
        # `ChenCache` so the test exercises the length the recurrence
        # actually supplies.
        recurrence_buffer = fill!(ChenCache(Float64, plan).increments, NaN)
        @test length(recurrence_buffer) == channels
        above_bound = wset.noise_count + 1
        @test_throws DimensionMismatch force_increments(
            dt, identity; channel = above_bound)(recurrence_buffer, 1)
        @test_throws DimensionMismatch path_increments(
            dt, identity; channel = above_bound)(recurrence_buffer, 1)
        # The named wrappers forward `channel`, so they inherit it.
        @test_throws DimensionMismatch harmonic_force_increments(
            dt, 1.0, 1.0; channel = above_bound)(recurrence_buffer, 1)
        @test_throws DimensionMismatch step_force_increments(
            dt, 1.0; channel = above_bound)(recurrence_buffer, 1)
        @test_throws DimensionMismatch gaussian_force_increments(
            dt, 1.0, 0.0, 1.0;
            channel = above_bound)(recurrence_buffer, 1)
        @test_throws DimensionMismatch rectangular_force_increments(
            dt, 1.0, 0.0, 1.0;
            channel = above_bound)(recurrence_buffer, 1)
        @test_throws DimensionMismatch triangular_force_increments(
            dt, 1.0, 1.0; channel = above_bound)(recurrence_buffer, 1)
        # The check stands in front of the buffer, not behind it: a rejected
        # call leaves no partial write for the caller to mistake for a step.
        @test all(isnan, recurrence_buffer)
        # The last in-bounds channel still works, so the guard is not off by one.
        force_increments(
            dt, t -> 2.0; channel = wset.noise_count)(recurrence_buffer, 1)
        @test recurrence_buffer[end] ≈ 2.0 * dt
    end
end

end # module StratonovichPolynomialTests
