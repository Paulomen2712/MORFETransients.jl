module WordTests

using Test
import MORFE
import MORFETransients
import MORFETransientsWords
using MORFETransientsWords.Words

# The Ito grading, spelled out here rather than taken from `Words`, so that the
# generator and its degree tables are checked against arithmetic this file owns
# instead of against their own.
ito_degree(word) = sum(
    letter -> iszero(letter) ? 2 : 1, letters(word); init = 0)

function reference_words(
        noise_count::Int,
        max_level::Int,
        max_degree::Int;
        include_dt::Bool,
        degree_of = ito_degree,
        theorem_a::Bool = false
)
    alphabet = include_dt ? collect(0:noise_count) : collect(1:noise_count)
    result = Word[empty_word()]

    function extend!(word_letters::Tuple, remaining_level::Int)
        remaining_level == 0 && return nothing
        for letter in alphabet
            child_letters = (word_letters..., letter)
            child = Word(child_letters)
            degree_of(child) <= max_degree || continue
            push!(result, child)
            extend!(child_letters, remaining_level - 1)
        end
        return nothing
    end

    extend!((), max_level)
    reference_key(word) = (degree_of(word), length(word), letters(word))
    sort!(result; by = reference_key)
    # Theorem A, restated here: a time-leading word (starts with the
    # drift letter, longer than `(0)`) stays only while some noise letter x has x·u in the set.
    if theorem_a
        members = Set(result)
        filter!(
            w -> !(length(w) >= 2 && iszero(letters(w)[1])) ||
                 any(x -> Word((x, letters(w)...)) in members, 1:noise_count),
            result)
    end
    return result
end

function test_generated_invariants(
        set::WordSet,
        expected::Vector{Word};
        degree_of = ito_degree
)
    # One assertion per generated set: every property below is checked as before, and the
    # assertion names the ones that fail (`failed`), so a failure still says which invariant broke.
    failed = String[]
    check(name, ok) = (ok || push!(failed, name); ok)
    reference_key(word) = (degree_of(word), length(word), letters(word))
    check("words", set.words == expected)
    check("distinct", length(Set(set.words)) == length(set))
    check("lookup", isempty(findall(i -> find_in_set(set, set[i]) != i, eachindex(set))))
    check("order",
        isempty(findall(
            i -> i > 1 &&
                 !(reference_key(set[i - 1]) < reference_key(set[i])), eachindex(set))))

    # The set's own table must agree with the grading, word by word.
    check("degrees", set.degrees == [degree_of(word) for word in set.words])
    check("degree", isempty(findall(i -> degree(set, i) != degree_of(set[i]), eachindex(set))))

    highest_degree = degree_of(set[end])
    check("offsets length", length(set.degree_offsets) == highest_degree + 2)
    check("offsets",
        set.degree_offsets == [count(word -> degree_of(word) < threshold, set)
         for threshold in 0:(highest_degree + 1)])
    check("ids at degree",
        all(collect(word_ids_at_degree(set, target_degree)) ==
            findall(word -> degree_of(word) == target_degree, set.words)
        for target_degree in -1:(highest_degree + 1)))

    empty_id = find_in_set(set, empty_word())::Int
    check("empty id", MORFETransientsWords.Words.EMPTY_WORD_ID == empty_id)
    check("empty word", set[MORFETransientsWords.Words.EMPTY_WORD_ID] == empty_word())
    check("empty prefix", set.prefix_ids[empty_id] == zero(eltype(set.prefix_ids)))

    # The prefix tree: every non-empty word's prefix is in the set, comes earlier, is the stored prefix, and the
    # differentiate / child_id maps agree with it.
    non_empty = [i for i in eachindex(set) if !isempty(set[i])]
    prefix_ids = [find_in_set(set, prefix(set[i])) for i in non_empty]
    if check("prefixes present", all(!isnothing, prefix_ids))
        check("prefix earlier", all(prefix_ids[k] < non_empty[k]
        for k in eachindex(non_empty)))
        check("prefix stored", all(set.prefix_ids[non_empty[k]] == prefix_ids[k]
        for k in eachindex(non_empty)))
        check("differentiate",
            all(differentiate(set, non_empty[k]) ==
                (prefix_ids[k], last_letter(set[non_empty[k]]))
            for k in eachindex(non_empty)))
        check("child_id",
            all(child_id(set, prefix_ids[k], last_letter(set[non_empty[k]])) == non_empty[k]
            for k in eachindex(non_empty)))
    end
    @test isempty(failed)
    return nothing
end

@testset "Words module" begin
    @testset "Word basics" begin
        w = Word(1, 0, 2)
        @test letters(w) == (UInt8(1), UInt8(0), UInt8(2))
        @test Word([1, 0, 2]) == w
        @test Word((Int8(1), UInt16(0), Int32(2))) == w
        @test Word(()) == empty_word()
        @test length(w) == 3
        @test level(w) == 3
        @test load_letter_count(w) == 2
        @test time_letter_count(w) == 1
        @test load_letter_count(w) == 2   # was noise_count, the alias of noise_level (line above): one new name for both
        @test time_letter_count(w) == 1
        @test word_degree(w, default_letter_weights(2)) == 4
        # The same letters, graded differently.
        @test word_degree(w, bounded_variation_letter_weights(2)) == 6
        @test word_degree(w, [2, 1, 3]) == 6
        @test w[1] == UInt8(1)
        @test firstindex(w) == 1
        @test lastindex(w) == 3
        @test w[begin:2] == Word(1, 0)
        @test w[2:end] == Word(0, 2)
        @test word_degree(w[2:end], default_letter_weights(2)) == 3
        @test w[1:0] == empty_word()
        @test w[4:end] == empty_word()
        @test empty_word()[begin:end] == empty_word()
        @test_throws BoundsError w[0:1]
        @test_throws BoundsError w[1:4]

        p, last = differentiate(w)
        @test p == Word(1, 0)
        @test last == UInt8(2)
        @test append_letter(p, last) == w
        @test Word((Word(1).letters..., Word(0, 2).letters...)) == w

        # Slicing, prefixing and concatenation all stay `Word`s at the one letter width.
        big = Word(200, 0)
        @test letters(big) ==
              (MORFETransientsWords.Words.Letter(200), MORFETransientsWords.Words.Letter(0))
        @test typeof(big[1:1]) === Word
        @test typeof(big[1:0]) === Word
        @test prefix(big) == Word(200)
        @test append_letter(prefix(big), 0) == big
        @test Word((Word(200).letters..., Word(1).letters...)) == Word(200, 1)
        # A letter the fixed width cannot hold is rejected at construction rather than
        # stored in a wider word. `_validate_generation_arguments` rejects the same request
        # one level up, so no generator can reach this.
        @test_throws InexactError Word(300)
        @test prefix(empty_word()) == empty_word()
        @test_throws AssertionError differentiate(empty_word())
    end

    @testset "Deconcatenation splits recompose" begin
        # `_chen_splits` cuts every word at all `length(w) + 1` split points and
        # feeds both halves back through the ordinary constructor. Drift-only,
        # noise-only and mixed words are separate cases because the drift letter
        # is the one whose weight differs; the empty word is the zero-letter
        # boundary of all three.
        spread = [
            empty_word(),
            time_word(), Word(0, 0),
            Word(1), Word(2, 1),
            Word(1, 0, 2), Word(0, 2, 0, 1)
        ]

        for w in spread
            r = length(w)
            for p in 0:r
                @test Word((w[1:p].letters..., w[(p + 1):r].letters...)) == w
                @test ito_degree(w[1:p]) + ito_degree(w[(p + 1):r]) ==
                      ito_degree(w)
            end
        end
    end

    @testset "WordSet generation and lookup" begin
        full = words_up_to_level(2, 2)
        @test length(full) == 1 + 3 + 9
        @test !isempty(full)
        @test firstindex(full) == 1
        @test lastindex(full) == length(full)
        @test eachindex(full) == Base.OneTo(length(full))
        @test eltype(typeof(full)) === Word
        @test collect(full) == full.words
        @test full.noise_count == 2
        @test full.children isa Matrix{MORFETransientsWords.Words.WordID}
        @test MORFETransientsWords.Words.find_in_set === MORFE.Multiindices.find_in_set
        @test find_in_set(full, Word(2, 1)) isa Int

        degrees = [degree(full, i) for i in eachindex(full)]
        @test degrees == sort(degrees)
        @test degrees == ito_degree.(full)
        @test full.letter_weights == default_letter_weights(2)
        @test collect(word_ids_at_degree(full, -1)) == Int[]
        @test collect(word_ids_at_degree(full, 100)) == Int[]
        @test MORFETransientsWords.Words.EMPTY_WORD_ID ==
              find_in_set(full, empty_word())

        stationary = words_up_to_level(2, 2; include_dt = false)
        @test length(stationary) == 1 + 2 + 4
        @test all(w -> time_letter_count(w) == 0, stationary)
        @test isnothing(find_in_set(stationary, time_word()))

        degree_bounded = words_up_to_degree(2, 2)
        @test degree_bounded.words == Word[
            empty_word(), Word(1), Word(2), time_word(),
            Word(1, 1), Word(1, 2), Word(2, 1), Word(2, 2)]
        @test all(w -> ito_degree(w) <= 2, degree_bounded)
        @test !isnothing(find_in_set(degree_bounded, time_word()))
        @test !isnothing(find_in_set(degree_bounded, Word(1, 2)))
        @test isnothing(find_in_set(degree_bounded, Word(0, 1)))

        degree_bounded_no_dt = words_up_to_degree(2, 2; include_dt = false)
        @test degree_bounded_no_dt == stationary

        # The letter width is fixed, so a letter that does not fit is now an `InexactError`
        # at word construction rather than a wider `Word` the set has to reject.
        @test_throws InexactError Word(300)
        @test_throws ArgumentError WordSet(Word[])
        @test WordSet(
            Word[empty_word()]; noise_count = 255).noise_count == 255
        # A letter the alphabet does not cover is still rejected: it is the
        # guard on `_build_child_table`'s `@inbounds` column write.
        @test_throws ArgumentError WordSet(
            Word[empty_word(), Word(200)]; noise_count = 199)
        # A `noise_count` merely *wider* than the letter type is accepted. It
        # buys an oversized child table and nothing worse —
        # every letter that can be stored is still in range.
        @test WordSet(
            Word[empty_word()]; noise_count = 256).noise_count == 256

        raw_words = Word[empty_word(), Word(1)]
        raw_index = Dict{Word, Int}(
            empty_word() => 1, Word(1) => 2)
        raw_offsets = Int[0, 1, 2]
        adopted = WordSet(
            raw_words, raw_index, raw_offsets, 1)
        @test adopted.words === raw_words
        @test adopted.index === raw_index
        @test adopted.degree_offsets === raw_offsets
        @test adopted.prefix_ids == MORFETransientsWords.Words.WordID[0, 1]
        # A degree table that does not match the words is refused, whether an entry or its length is wrong.
        @test_throws ArgumentError WordSet(raw_words, raw_index, Int[0, 2, 2], 1)
        @test_throws ArgumentError WordSet(raw_words, raw_index, Int[0, 1], 1)
        @test_throws ArgumentError WordSet(
            raw_words, raw_index, Int[0, 1, 2], 1; letter_weights = [2, 2])
        @test MORFETransientsWords.Words.EMPTY_WORD_ID == 1

        # The scar this once guarded: when `EMPTY_WORD_ID` carried a concrete ID type,
        # `build_shuffle_plan` threw a `MethodError` on every set whose ID width was not
        # the default. The set now has exactly one ID width, so the mismatch it recorded is
        # unreachable by construction -- but `EMPTY_WORD_ID` being an untyped `Int` is what
        # makes it unreachable, and *that* is still assertable.
        @test MORFETransientsWords.Words.EMPTY_WORD_ID isa Int
        graded = MORFETransientsWords.Words._build_graded_word_set(2, 3, 3)
        rebuilt = WordSet(
            copy(graded.words),
            copy(graded.index),
            copy(graded.degree_offsets),
            2
        )
        @test rebuilt.words == graded.words
        @test rebuilt.prefix_ids isa Vector{MORFETransientsWords.Words.WordID}
        @test rebuilt.children isa Matrix{MORFETransientsWords.Words.WordID}
        @test rebuilt[MORFETransientsWords.Words.EMPTY_WORD_ID] == empty_word()
        for q in 0:2
            plan = MORFETransientsWords.Words.build_shuffle_plan(rebuilt, q)
            @test plan isa MORFETransientsWords.Words.ShufflePlan{q, UInt64}
        end

        # This constructor checks only the invariants whose violation would be
        # *silent*. A mismatched index is still caught, because
        # `parent_id < word_id` fails — which is what stops the child table
        # growing a self-loop.
        @test_throws ArgumentError WordSet(
            raw_words,
            Dict{Word, Int}(empty_word() => 2, Word(1) => 1),
            raw_offsets,
            1
        )
        # The constructor trusts `degree_offsets`. The right table for the words (empty), (1) is [0, 1, 2].
        @test WordSet(
            raw_words, raw_index, Int[0, 1, 2], 1).degree_offsets ==
              Int[0, 1, 2]
        @test_throws ArgumentError WordSet(
            reverse(raw_words),
            Dict{Word, Int}(Word(1) => 1, empty_word() => 2),
            raw_offsets,
            1
        )
        @test_throws ArgumentError WordSet(
            Word[empty_word(), empty_word()],
            Dict{Word, Int}(empty_word() => 1),
            Int[0, 2],
            0
        )
        @test_throws ArgumentError WordSet(
            reverse(raw_words); noise_count = 1, presorted_unique = true)

        finite_time = words_up_to_level(1, 3; include_dt = true)
        expected_finite_time_words = Set(Word[
            empty_word(),
            Word(0), Word(1),
            Word(0, 0), Word(0, 1), Word(1, 0), Word(1, 1),
            Word(0, 0, 0), Word(0, 0, 1), Word(0, 1, 0), Word(0, 1, 1),
            Word(1, 0, 0), Word(1, 0, 1), Word(1, 1, 0), Word(1, 1, 1)
        ])
        @test length(finite_time) == 1 + 2 + 4 + 8
        @test Set(finite_time) == expected_finite_time_words
        for word in finite_time
            isempty(word) && continue
            parent, final_letter = differentiate(word)
            @test find_in_set(finite_time, parent) !== nothing
            @test final_letter in UInt8(0):UInt8(1)
            @test append_letter(parent, final_letter) == word
        end

        empty_id = find_in_set(finite_time, empty_word())::Int
        word_id = find_in_set(finite_time, Word(1, 0))::Int
        parent_id = find_in_set(finite_time, Word(1))::Int
        @test finite_time.prefix_ids[empty_id] == 0
        @test_throws ArgumentError differentiate(finite_time, empty_id)
        @test differentiate(finite_time, word_id) ==
              (parent_id, UInt8(0))

        @test_throws ArgumentError WordSet(
            Word[Word(1, 2)]; noise_count = 2)
        @test_throws ArgumentError WordSet(
            Word[empty_word(), Word(1, 2)]; noise_count = 2)
    end

    @testset "Child topology" begin
        source = words_up_to_level(2, 3)
        set = WordSet(copy(source.words); noise_count = source.noise_count)
        @test set.children isa Matrix{UInt32}
        @test set == source
        @test set.prefix_ids == source.prefix_ids
        @test set[MORFETransientsWords.Words.EMPTY_WORD_ID] == empty_word()   # the constant indexes the empty word

        # `child_id` / `foreach_child` semantics, which is what the old
        # dense-versus-sparse equivalence block was really asserting.
        edges = Tuple{Int, UInt8, UInt32}[]
        for parent_id in eachindex(source)
            children = Tuple{UInt8, UInt32}[]
            foreach_child(set, parent_id) do letter, child
                push!(children, (letter, child))
                push!(edges, (parent_id, letter, child))
            end
            @test issorted(first.(children))
        end
        @test length(edges) == length(source) - 1
        @test sort([Int(child) for (_, _, child) in edges]) ==
              sort(setdiff(collect(eachindex(source)), [MORFETransientsWords.Words.EMPTY_WORD_ID]))
        for (parent_id, letter, child) in edges
            @test set.prefix_ids[Int(child)] == parent_id
            @test last_letter(set[Int(child)]) == letter
            @test child_id(set, parent_id, letter) == child
        end

        empty_id = MORFETransientsWords.Words.EMPTY_WORD_ID
        @test child_id(set, 0, 1) == 0
        @test child_id(set, length(set) + 1, 1) == 0
        @test child_id(set, empty_id, -1) == 0
        @test child_id(set, empty_id, source.noise_count + 1) == 0
        # A negative signed parent_id, and one too large to be an Int, both
        # take the sentinel rather than throwing: an unguarded conversion
        # inside child_id would raise an InexactError instead.
        @test child_id(set, -1, 1) == 0
        @test child_id(set, typemax(UInt64), 1) == 0
        @test child_id(set, big(typemax(Int)) + 1, 1) == 0
        @test_throws BoundsError foreach_child(identity, set, 0)

        # Capacity: zero is the reserved sentinel, so a set with more words than
        # `typemax(WordID)` would alias a real ID onto it. The width is fixed now, so the
        # guard that matters is the one in `WordGeneration`, which refuses to build such a
        # set and names the count and the width rather than surfacing an `InexactError`
        # out of a table build.
        @test_throws ArgumentError MORFETransientsWords.Words._build_graded_word_set(
            2, Int(typemax(MORFETransientsWords.Words.WordID)), typemax(Int))
    end

    @testset "Generation at branch boundaries" begin
        cases = (
            # empty alphabet without dt
            (0, 5, 3, false),
            # no-dt degree bound truncates the geometric count
            (2, 3, 1, false),
            # zero bounds
            (2, 0, 0, true),
            # level-bounded, degree-bounded, and genuinely mixed dt cases
            (2, 2, 4, true),
            (2, 4, 2, true),
            (2, 2, 3, true),
            # mixed branch with drift as the only letter
            (0, 2, 3, true)
        )

        for (noise_count, max_level, max_degree, include_dt) in cases
            generated = MORFETransientsWords.Words._build_graded_word_set(
                noise_count,
                max_level,
                max_degree;
                include_dt
            )
            expected = reference_words(
                noise_count,
                max_level,
                max_degree;
                include_dt,
                theorem_a = true
            )
            @test length(generated) == length(expected)
            @test generated.words == expected
        end
    end

    @testset "Required drift seed below the truncation" begin
        # `Word(0)` carries degree 2, so `max_degree < 2` is the whole regime in
        # which the solver's bookkeeping slot has to be appended after generation.
        cases = (
            (0, Word[empty_word(), time_word()]),
            (1, Word[empty_word(), Word(1), Word(2), time_word()]),
            # At degree 2 the drift word is generated in the ordinary way and the
            # append must not duplicate it.
            (2, words_up_to_degree(2, 2).words)
        )

        for (max_degree, expected) in cases
            generated = MORFETransientsWords.Words.words_up_to_degree(
                2, max_degree; include_dt = true, required_dt = true)
            @test generated.words == expected
            @test count(==(time_word()), generated) == 1

            empty_id = MORFETransientsWords.Words.EMPTY_WORD_ID
            drift_id = find_in_set(generated, time_word())::Int
            @test generated.prefix_ids[drift_id] == empty_id
            @test child_id(generated, empty_id, 0) == drift_id
            # The appended word has to land in its own degree bucket, not merely
            # in the vector: `word_ids_at_degree` is what the solve traverses.
            @test generated.degrees[drift_id] == 2
            @test drift_id in word_ids_at_degree(generated, 2)
        end

        # A forced set is a subset of the ordinary set one degree wider -- the
        # append produces words, not a differently-shaped object.
        forced = MORFETransientsWords.Words.words_up_to_degree(
            2, 1; required_dt = true)
        @test issubset(forced.words, words_up_to_degree(2, 2).words)
    end

    @testset "Exhaustive graded generation" begin
        for noise_count in 0:3, bound in 0:5, include_dt in (false, true)
            level_bound = include_dt ? 2bound : bound
            expected_by_level = reference_words(
                noise_count, bound, level_bound; include_dt = include_dt)
            generated_by_level = words_up_to_level(
                noise_count, bound; include_dt = include_dt)
            test_generated_invariants(
                generated_by_level, expected_by_level)

            expected_by_degree = reference_words(
                noise_count, bound, bound; include_dt = include_dt, theorem_a = true)
            generated_by_degree = words_up_to_degree(
                noise_count, bound; include_dt = include_dt)
            test_generated_invariants(
                generated_by_degree, expected_by_degree)
        end

        mixed = MORFETransientsWords.Words._build_graded_word_set(
            2, 2, 3; include_dt = true)
        mixed_expected = reference_words(2, 2, 3; include_dt = true, theorem_a = true)
        test_generated_invariants(mixed, mixed_expected)
    end

    @testset "Bounds, alphabets, and solver seed" begin
        @test words_up_to_level(0, 0) == WordSet(Word[empty_word()])
        @test words_up_to_degree(0, 0) == WordSet(Word[empty_word()])
        @test words_up_to_level(0, 5; include_dt = false).words ==
              Word[empty_word()]
        @test words_up_to_degree(0, 5; include_dt = false).words ==
              Word[empty_word()]
        @test words_up_to_level(
            0, typemax(Int); include_dt = false).words == Word[empty_word()]
        @test words_up_to_degree(
            0, typemax(Int); include_dt = false).words == Word[empty_word()]
        @test words_up_to_level(0, 3).words ==
              Word[empty_word(), Word(0), Word(0, 0), Word(0, 0, 0)]
        @test words_up_to_degree(0, 5).words ==
              Word[empty_word(), Word(0)]          # (0, 0) is time-leading (Theorem A)

        by_level = words_up_to_level(1, 2)
        by_degree = words_up_to_degree(1, 2)
        @test !isnothing(find_in_set(by_level, Word(0, 0)))
        @test isnothing(find_in_set(by_degree, Word(0, 0)))
        @test maximum(ito_degree, by_level) == 4
        @test maximum(ito_degree, by_degree) == 2

        seeded_zero = MORFETransientsWords.Words.words_up_to_degree(
            2, 0; required_dt = true)
        @test seeded_zero.words == Word[empty_word(), time_word()]
        test_generated_invariants(
            seeded_zero, Word[empty_word(), time_word()])

        seeded_one = MORFETransientsWords.Words.words_up_to_degree(
            2, 1; required_dt = true)
        @test seeded_one.words ==
              Word[empty_word(), Word(1), Word(2), time_word()]
        test_generated_invariants(
            seeded_one, Word[empty_word(), Word(1), Word(2), time_word()])

        @test MORFETransientsWords.Words.words_up_to_degree(
            2, 2; required_dt = true) == words_up_to_degree(2, 2)
        @test_throws ArgumentError MORFETransientsWords.Words.words_up_to_degree(
            1, 1; include_dt = false, required_dt = true)
    end

    @testset "Generation validation" begin
        @test_throws ArgumentError words_up_to_level(-1, 2)
        @test_throws ArgumentError words_up_to_degree(-1, 2)
        @test_throws ArgumentError words_up_to_level(1, -1)
        @test_throws ArgumentError words_up_to_degree(1, -1)
        @test_throws ArgumentError words_up_to_level(256, 1)
        @test_throws ArgumentError words_up_to_degree(256, 1)
        @test_throws OverflowError words_up_to_level(255, 8)
        @test_throws OverflowError words_up_to_level(1, typemax(Int))
        @test !isdefined(MORFETransientsWords.Words, :all_words_up_to)
        @test !isdefined(MORFETransientsWords.Words, :stationary_words_up_to)

        # A grading must name one weight per letter, and every weight must be
        # positive -- a zero weight would let a word carry no more degree than its
        # own prefix, and a degree-capped set would stop being prefix-closed.
        @test_throws ArgumentError words_up_to_degree(
            2, 3; letter_weights = [2, 1])
        @test_throws ArgumentError words_up_to_degree(
            2, 3; letter_weights = [2, 1, 1, 1])
        @test_throws ArgumentError words_up_to_degree(
            2, 3; letter_weights = [2, 0, 1])
        @test_throws ArgumentError words_up_to_degree(
            2, 3; letter_weights = [2, -1, 1])
        @test_throws ArgumentError WordSet(
            Word[empty_word(), Word(1)]; noise_count = 1,
            letter_weights = [2, 0])
    end

    @testset "Per-channel letter weights" begin
        # 1. The default grading reproduces the sets built before gradings were an
        #    argument at all. This is the no-regression gate for the whole change.
        # (one assertion over the 48 cases; the failing (noise, cap, include_dt) listed)
        off = Tuple{Int, Int, Bool}[]
        for noise in 0:3, cap in 0:5, include_dt in (false, true)
            implicit = words_up_to_degree(noise, cap; include_dt = include_dt)
            explicit = words_up_to_degree(
                noise, cap;
                include_dt = include_dt,
                letter_weights = default_letter_weights(noise)
            )
            (implicit == explicit &&
             implicit.words ==
             reference_words(noise, cap, cap; include_dt = include_dt, theorem_a = true)) ||
                push!(off, (noise, cap, include_dt))
        end
        @test isempty(off)

        # 2. Weighing every channel like the drift letter makes degree truncation
        #    and level truncation the same truncation -- the same words, in an order
        #    that now sorts by level because degree is twice it.
        for noise in 1:3, cap in 0:3

            bv_weights = bounded_variation_letter_weights(noise)
            by_weight = words_up_to_degree(
                noise, 2cap; letter_weights = bv_weights)
            by_level = words_up_to_level(noise, cap)
            # the degree builder applies Theorem A, the level builder does not
            @test Set(by_weight.words) == Set(drop_time_leading_words(by_level).words)
            @test by_weight.degrees == 2 .* by_weight.levels
            test_generated_invariants(
                by_weight,
                reference_words(
                    noise, cap, 2cap;
                    include_dt = true,
                    degree_of = w -> 2length(w),
                    theorem_a = true
                );
                degree_of = w -> 2length(w)
            )
        end

        # 3. A mixed set: channel 1 is Wiener and weighs 1, channel 2 is of bounded
        #    variation and weighs 2, alongside the drift letter's 2. Hand-enumerated
        #    rather than derived, so the generator is checked against a list.
        mixed_weights = [2, 1, 2]
        mixed = words_up_to_degree(2, 3; letter_weights = mixed_weights)
        # `(0, 1)` is time-leading and no `x·(0, 1)` fits under the cap: Theorem A drops it.
        @test mixed.words == Word[
            empty_word(),
            Word(1),
            Word(0), Word(2), Word(1, 1),
            Word(1, 0), Word(1, 2), Word(2, 1), Word(1, 1, 1)
        ]
        @test mixed.degrees == [0, 1, 2, 2, 2, 3, 3, 3, 3]
        @test mixed.letter_weights == mixed_weights
        @test collect(word_ids_at_degree(mixed, 2)) == [3, 4, 5]
        # The drift letter and the bounded-variation channel are interchangeable in
        # cost, so the caps' set is symmetric under swapping letters 0 and 2; Theorem A
        # then singles out the time letter.
        swap(w) = Word(map(l -> l == 0 ? 2 : l == 2 ? 0 : l, letters(w)))
        caps_set = MORFETransientsWords.Words._build_graded_word_set(
            2, 3, 3; letter_weights = mixed_weights, theorem_a = false)
        @test Set(swap.(caps_set.words)) == Set(caps_set.words)
        @test mixed == drop_time_leading_words(caps_set)

        # 4. Prefix closure survives any positive grading -- it is exactly what
        #    positivity buys, and the child table is a total function only because
        #    of it.
        for weights in ([2, 1, 1], [2, 2, 2], [2, 1, 3], [1, 1, 1], [3, 1, 2])
            set = words_up_to_degree(2, 5; letter_weights = weights)
            @test all(
                isempty(w) || find_in_set(set, prefix(w)) !== nothing
            for w in set.words)
            @test all(
                degree(set, i) == word_degree(set[i], weights)
            for i in eachindex(set))
            @test issorted(set.degrees)
        end

        # 5. The grading is part of the set's identity. Two sets holding the very
        #    same words are still different truncation objects when they disagree
        #    about what those words cost.
        trivial = words_up_to_degree(2, 0)
        regraded = words_up_to_degree(2, 0; letter_weights = [7, 5, 3])
        @test trivial.words == regraded.words
        @test trivial != regraded
        @test words_up_to_degree(1, 2) !=
              words_up_to_degree(1, 2; letter_weights = [1, 1])

        # 6. The solver's drift seed is forced by the grading, not by a literal 2:
        #    with a drift letter weighing 3, degree 2 no longer admits it.
        heavy = MORFETransientsWords.Words.words_up_to_degree(
            1, 2; required_dt = true, letter_weights = [3, 1])
        @test find_in_set(heavy, time_word()) !== nothing
        @test heavy.words == Word[
            empty_word(), Word(1), Word(1, 1), time_word()]
        light = MORFETransientsWords.Words.words_up_to_degree(
            1, 2; required_dt = true, letter_weights = [1, 1])
        @test count(==(time_word()), light.words) == 1
    end
end

end # module WordTests
