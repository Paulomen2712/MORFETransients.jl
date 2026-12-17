# ---------------------------------------------------------------------------
# A stored, indexed collection of words
# ---------------------------------------------------------------------------
#
# How a set of words is stored and addressed, as against `WordGeneration.jl`'s which
# words to build in the first place. Everything here takes the words as given and
# answers questions about them in O(1): which ID a word has, which words carry a given
# degree, and which word a parent extends to under one more letter.
#
# The prefix and child tables are what make the set more than a sorted vector. Both are
# built once at construction, from invariants checked there and trusted everywhere
# after, so no consumer re-derives a parent by hashing a freshly built word.

const EMPTY_WORD_ID = 1

"""
    WordSet(words; noise_count = nothing, presorted_unique = false, letter_weights = nothing)

A prefix-closed, degree-sorted collection of `Word`s with O(1) child lookup. Word IDs are
one-based positions into `words`; zero is the reserved "no such word" sentinel, used both
by [`child_id`](@ref) for a missing transition and by `prefix_ids` for the empty word's
absent parent.

# The word-ID convention

**`WordID` is a storage width, not an interface type.** It exists so that `prefix_ids`,
`children` and the `NTuple{Q, WordID}` factorisation states are compact; it is not a
contract about what callers may pass.

- **Store** word IDs as `WordID`.
- **Accept** them as `::Integer`. Every function here and in
  `ShuffleFactorisation.jl` that takes a word ID does so, and they index Julia
  arrays natively -- no `Int` conversion is needed at the boundary.
- **Convert** to `Int` only where the value feeds arithmetic that could wrap in
  the narrow type, or a struct field declared `Int`. Not to index.

Do not tighten an interface to `::WordID` to document intent -- the storage width is not
the argument contract, and the one site that was annotated that way is the one site that
broke.

Construction rejects any set with more words than `typemax(WordID)`, which would otherwise
alias a real ID onto the zero sentinel. Widening the width is a source change in
`Words.jl`; it was a type parameter and nothing outside `test/` ever gave it a second
value.

# The grading

`letter_weights[k + 1]` is what letter `k` costs, and the set's whole notion of degree
-- storage order, `degree_offsets`, `word_ids_at_degree`, the truncation test -- is
that vector applied to the letters. It defaults to
[`default_letter_weights`](@ref) and may be any vector of **positive** integers of
length `noise_count + 1`. Positivity is what makes a degree-capped set automatically
prefix-closed: dropping a letter cannot raise the degree, so every prefix of a
retained word is retained.

That argument covers the caps and nothing else. A generated set may additionally be
restricted by a *word rule* (`words_up_to_degree`'s `word_rule` keyword), and then
prefix closure is the cap's positivity **and** the rule's own closure under prefixes.
The rules shipped in `WordGeneration.jl` are closed under subsequences, which gives
prefix closure, the substring closure `SignaturePlan` needs and the shuffle-factor
closure the solver's transport needs. `_build_prefix_data` below checks the property
rather than trusting either argument, so a rule that breaks it fails here, naming the
missing prefix.

The rule is not a field. A `WordSet` is its words, and two sets holding the same words
under the same grading are the same truncation object however each was generated.

Two sets over the same words with different weights are different truncation objects
and compare unequal.

# Keyword arguments
- `noise_count = nothing`: the number of load letters (`nothing`: the largest letter among `words`); a letter above it is
  refused;
- `presorted_unique = false`: `true` declares `words` already unique and in storage order, and skips the sort;
- `letter_weights = nothing`: the grading, `letter_weights[k + 1]` for letter `k` (`nothing`: [`default_letter_weights`](@ref)).

# Fields
- `words`, `index`: the words in storage order and the map from a word to its ID;
- `degree_offsets`: `degree_offsets[d + 1]` is the number of words of degree below `d`;
- `prefix_ids`, `last_letters`: each word's prefix (its ID; `0` for the empty word) and last letter;
- `children`: `children[id, ℓ + 1]` is the ID of the word `id·ℓ`, `0` when it is not in the set;
- `noise_count`, `letter_weights`: the alphabet and the grading;
- `degrees`, `levels`, `max_level`: each word's degree and letter count, and the largest letter count.
"""
struct WordSet
    words::Vector{Word}
    index::Dict{Word, Int}
    degree_offsets::Vector{Int}
    prefix_ids::Vector{WordID}
    last_letters::Vector{Letter}
    children::Matrix{WordID}
    noise_count::Int
    letter_weights::Vector{Int}
    # Per-word scalars, denormalised out of `words` deliberately.
    #
    # `Word` stores `letters::Tuple{Vararg{Letter}}`, which is not a concrete
    # fixed-size type, so `Word` is not `isbits` and `words` is a vector of boxed
    # pointers. Walking a word's letters inside a per-slot loop is a pointer chase
    # followed by a loop; a flat `Vector{Int}` is one load. Both tables are pure
    # functions of `words` and `letter_weights`, so they are built once here and read
    # by every consumer rather than rebuilt by each.
    #
    # `degrees[id]` is the word's degree under `letter_weights`; `levels[id]` is its
    # letter count. They are different numbers and both are hot: the truncation test
    # reads `degrees`, the Chen local-signature recurrence divides by `levels`.
    degrees::Vector{Int}
    levels::Vector{Int}
    max_level::Int

    function WordSet(
            words::Vector{Word},
            index::Dict{Word, Int},
            degree_offsets::Vector{Int},
            prefix_ids::Vector{WordID},
            last_letters::Vector{Letter},
            children::Matrix{WordID},
            noise_count::Int,
            letter_weights::Vector{Int},
            ::Val{:validated}
    )
        degrees = Int[word_degree(word, letter_weights) for word in words]
        levels = Int[length(word) for word in words]
        return new(
            words,
            index,
            degree_offsets,
            prefix_ids,
            last_letters,
            children,
            noise_count,
            letter_weights,
            degrees,
            levels,
            maximum(levels; init = 0)
        )
    end
end

"""
    degree(set::WordSet, word_id) -> Int
    degree(set::WordSet, w::Word) -> Int

The degree of a word under `set`'s grading. By ID this is one load from the
tabulated `degrees`; by `Word` it walks the letters, so prefer the ID form on any
path that runs per word.
"""
@inline degree(set::WordSet, word_id::Integer) = @inbounds set.degrees[word_id]
@inline function degree(set::WordSet, w::Word)
    word_degree(w, set.letter_weights)
end

"""
Check a supplied grading against the channel count it is meant to grade.

Positivity is the load-bearing half: a zero or negative weight would let a longer
word carry no more degree than its own prefix, and then a degree-capped set is no
longer prefix-closed and the child table stops being a total function.
"""
function _validate_letter_weights(letter_weights::Vector{Int}, noise_count::Int)
    length(letter_weights) == noise_count + 1 || throw(ArgumentError(
        "letter_weights has length $(length(letter_weights)); expected " *
        "$(noise_count + 1), one weight for the drift letter and one per " *
        "noise channel."))
    all(>(0), letter_weights) || throw(ArgumentError(
        "letter_weights must be strictly positive; got $letter_weights."))
    return letter_weights
end

"""
    differentiate(set::WordSet, word_id)

Return `(prefix_id, last_letter)` for a nonempty word stored in `set`.
The empty word has prefix ID zero, which is also the missing-transition
sentinel.
"""
@inline function differentiate(set::WordSet, word_id::Integer)
    word_id == EMPTY_WORD_ID && throw(ArgumentError(
        "Cannot differentiate the empty word in a WordSet."))
    return set.prefix_ids[word_id], @inbounds set.last_letters[word_id]
end

# ---------------------------------------------------------------------------
# WordSet construction and lookup
# ---------------------------------------------------------------------------

function _build_index(words::AbstractVector{Word})
    index = Dict{Word, Int}()
    sizehint!(index, length(words))
    for (i, w) in enumerate(words)
        index[w] = i
    end
    return index
end

function _build_degree_offsets(degrees::AbstractVector{Int})
    isempty(degrees) && throw(ArgumentError(
        "A WordSet must contain exactly one empty word."))
    max_degree = degrees[end]
    offset_count = max_degree + 2
    offsets = Vector{Int}(undef, offset_count)
    offsets[1] = 0
    cur = 1
    for target_degree in 0:max_degree
        while cur <= length(degrees) && degrees[cur] <= target_degree
            cur += 1
        end
        offsets[target_degree + 2] = cur - 1
    end
    return offsets
end

function _build_degree_offsets(
        words::AbstractVector{<:Word},
        letter_weights::Vector{Int}
)
    return _build_degree_offsets(
        Int[word_degree(word, letter_weights) for word in words])
end

"""
    word_ids_at_degree(set, target_degree)

Return the stored word IDs having exactly `target_degree`. `degree_offsets`
keeps its cumulative-end convention:
`degree_offsets[d + 1]` is the number of words of degree strictly below `d`.
"""
@inline function word_ids_at_degree(
        set::WordSet,
        target_degree::Int
)
    if target_degree < 0 ||
       target_degree > length(set.degree_offsets) - 2
        return 1:0
    end
    first_id = set.degree_offsets[target_degree + 1] + 1
    last_id = set.degree_offsets[target_degree + 2]
    return first_id:last_id
end

"""
Build `prefix_ids` and `last_letters`.

Only invariants whose violation would be silent are checked: strict sortedness,
prefix closure, `parent_id < word_id`, `noise_count >= largest_letter` (a larger
letter is an out-of-bounds write in `_build_child_table`), and the empty word
sitting at `EMPTY_WORD_ID`.
"""
function _build_prefix_data(
        words::Vector{Word},
        index::Dict{Word, Int},
        noise_count::Int,
        letter_weights::Vector{Int}
)
    prefix_ids = zeros(WordID, length(words))
    last_letters = zeros(Letter, length(words))
    largest_letter = 0
    previous_word = nothing
    for (word_id, word) in enumerate(words)
        previous_word === nothing ||
            word_precede(previous_word, word, letter_weights) ||
            throw(ArgumentError(
                "WordSet storage must be sorted and contain unique words."))
        previous_word = word
        for letter in word.letters
            largest_letter = max(largest_letter, Int(letter))
        end
        isempty(word) && continue
        parent_id = get(index, prefix(word), 0)
        iszero(parent_id) && throw(ArgumentError(
            "WordSet must be prefix-closed; $(word) is missing prefix " *
            "$(prefix(word))."))
        parent_id < word_id || throw(ArgumentError(
            "A word prefix must precede its child in WordSet storage."))
        prefix_ids[word_id] = WordID(parent_id)
        last_letters[word_id] = last_letter(word)
    end

    noise_count >= largest_letter || throw(ArgumentError(
        "noise_count $noise_count is smaller than the largest positive " *
        "letter $largest_letter"))
    isempty(words[EMPTY_WORD_ID]) || throw(ArgumentError(
        "The empty word must be the first word in a WordSet."))
    return prefix_ids, last_letters
end

function _build_child_table(
        prefix_ids::Vector{WordID},
        last_letters::Vector{Letter},
        noise_count::Int
)
    table = zeros(WordID, length(prefix_ids), noise_count + 1)
    @inbounds for child_index in eachindex(prefix_ids, last_letters)
        parent_id = prefix_ids[child_index]
        iszero(parent_id) && continue
        column = Int(last_letters[child_index]) + 1
        table[parent_id, column] = WordID(child_index)
    end
    return table
end

function _construct_word_set(
        words::Vector{Word},
        index::Dict{Word, Int},
        degree_offsets::Vector{Int},
        noise_count::Int,
        letter_weights::Vector{Int};
        check_offsets::Bool = false
)
    _validate_letter_weights(letter_weights, noise_count)
    prefix_ids, last_letters = _build_prefix_data(
        words, index, noise_count, letter_weights)
    # a supplied table is checked once the letters are known to be in range (word_degree reads the weights @inbounds)
    check_offsets && _check_degree_offsets(degree_offsets, words, letter_weights)
    children = _build_child_table(prefix_ids, last_letters, noise_count)
    return WordSet(
        words,
        index,
        degree_offsets,
        prefix_ids,
        last_letters,
        children,
        noise_count,
        letter_weights,
        Val(:validated)
    )
end

# The degree table a caller supplies must be the one the words give: `word_ids_at_degree` reads it without looking at the words.
function _check_degree_offsets(degree_offsets::Vector{Int}, words::Vector{Word}, letter_weights::Vector{Int})
    expected = _build_degree_offsets(words, letter_weights)
    degree_offsets == expected && return nothing
    i = findfirst(
        k -> k > length(degree_offsets) || k > length(expected) ||
             degree_offsets[k] != expected[k],
        1:max(length(degree_offsets), length(expected)))
    throw(ArgumentError("The degree table does not match the words: entry $i is " *
                        (i <= length(degree_offsets) ? string(degree_offsets[i]) :
                         "missing") * ", the words under `letter_weights` give " *
                        (i <= length(expected) ? string(expected[i]) : "no entry") *
                        " (length $(length(degree_offsets)), expected $(length(expected)))."))
end

function WordSet(
        words::Vector{Word},
        index::Dict{Word, Int},
        degree_offsets::Vector{Int},
        noise_count::Int;
        letter_weights::Vector{Int} = default_letter_weights(noise_count)
)
    # `find_in_set` reads the index, so it must give every word its own position
    length(index) == length(words) || throw(ArgumentError(
        "the index has $(length(index)) entries for $(length(words)) words"))
    for (i, w) in enumerate(words)
        get(index, w, 0) == i || throw(ArgumentError(
            "the index does not match the words: word $i is $(w), the index gives it $(get(index, w, "no entry"))"))
    end
    return _construct_word_set(
        words, index, degree_offsets, noise_count, letter_weights; check_offsets = true)
end

function WordSet(
        words::AbstractVector{<:Word};
        noise_count::Union{Nothing, Int} = nothing,
        presorted_unique::Bool = false,
        letter_weights::Union{Nothing, Vector{Int}} = nothing
)
    isempty(words) && throw(ArgumentError(
        "A WordSet must contain exactly one empty word."))
    sorted_words = Vector{Word}(undef, length(words))
    inferred_noise_count = 0
    for (word_id, word) in enumerate(words)
        sorted_words[word_id] = word
        for letter in word.letters
            inferred_noise_count = max(inferred_noise_count, Int(letter))
        end
    end
    actual_noise_count = isnothing(noise_count) ? inferred_noise_count : noise_count
    # Checked here, before any grading is applied, and not only in `_build_prefix_data`.
    # `word_degree` indexes `weights[letter + 1]` under `@inbounds`, so a letter above
    # the alphabet reads past the end of a `noise_count + 1` weight vector. That read is
    # undefined behaviour, not an error: the garbage it returns becomes `max_degree` in
    # `_build_degree_offsets` and is then handed to `Vector{Int}(undef, max_degree + 2)`,
    # which throws `ArgumentError` on negative garbage, exhausts memory on large positive
    # garbage, and raises `BoundsError` under `--check-bounds=yes`. The later check in
    # `_build_prefix_data` is correct but unreachable — every path to it runs the grading
    # first. `inferred_noise_count` is the largest letter present and is already in hand.
    actual_noise_count >= inferred_noise_count || throw(ArgumentError(
        "noise_count $actual_noise_count is smaller than the largest positive " *
        "letter $inferred_noise_count"))
    weights = isnothing(letter_weights) ?
              default_letter_weights(actual_noise_count) : letter_weights
    _validate_letter_weights(weights, actual_noise_count)
    if !presorted_unique
        sort!(sorted_words; lt = (a, b) -> word_precede(a, b, weights))
        unique!(sorted_words)
    end
    return _construct_word_set(
        sorted_words,
        _build_index(sorted_words),
        _build_degree_offsets(sorted_words, weights),
        actual_noise_count,
        weights
    )
end

Base.length(S::WordSet) = length(S.words)
Base.eltype(::Type{WordSet}) = Word
Base.isempty(S::WordSet) = isempty(S.words)
Base.firstindex(::WordSet) = 1
Base.lastindex(S::WordSet) = length(S)
Base.eachindex(S::WordSet) = Base.OneTo(length(S))
Base.getindex(S::WordSet, i::Integer) = S.words[Int(i)]
function Base.iterate(S::WordSet, state = 1)
    state > length(S) ? nothing : (S.words[state], state + 1)
end
function Base.:(==)(a::WordSet, b::WordSet)
    return a.noise_count == b.noise_count &&
           a.letter_weights == b.letter_weights &&
           a.words == b.words
end

"""
    find_in_set(set::WordSet, w) -> Int or nothing

The ID of `w` in `set`, or `nothing` when it is absent. `w` is a [`Word`](@ref) or a
tuple/vector of letters.

`nothing` rather than `0`: a missing word here is usually a caller error worth a
`MethodError` downstream, whereas [`child_id`](@ref)'s `0` is an ordinary result on a
traversal that walks off the set. Extends `MORFE.Multiindices.find_in_set`, so one
generic function covers both the monomial and the word axis.
"""
find_in_set(set::WordSet, w::Word) = get(set.index, w, nothing)
function find_in_set(set::WordSet, letters::Union{Tuple, AbstractVector})
    find_in_set(set, Word(letters))
end

"""
    child_id(set::WordSet, parent_id, letter) -> WordID

The ID of `parent` extended by `letter`, or **zero** when that word is not in `set`.

O(1): a lookup in the precomputed child table, not a hash of a freshly built word.
Out-of-range `parent_id` and `letter` return zero rather than throwing, so a
traversal can walk off the end of the set without a bounds check of its own — this is
the hot path in the coupling replay, where most extensions are absent.
"""
@inline function child_id(set::WordSet, parent_id::Integer, letter::Integer)
    (parent_id >= 1) & (parent_id <= length(set)) || return zero(WordID)
    parent_index = Int(parent_id) # provably in range now
    (letter >= zero(letter)) & (letter <= set.noise_count) || return zero(WordID)
    return @inbounds set.children[parent_index, Int(Letter(letter)) + 1]
end

"""
    foreach_child(f, set, parent_id)

Call `f(letter, child_id)` for each existing child of `parent_id`, in
ascending letter order.
"""
@inline function foreach_child(f::F, set::WordSet, parent_id::Integer) where {F}
    checkbounds(set.words, parent_id)
    for column in axes(set.children, 2)
        child = @inbounds set.children[parent_id, column]
        iszero(child) && continue
        f(Letter(column - 1), child)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# The truncation boundary — which invariance equations a solve does NOT form
# ---------------------------------------------------------------------------

"""
    truncation_boundary(set::WordSet) -> Vector{Vector{Int}}

Per channel `ℓ = 0` (drift), `1 … noise_count`: the ids of the retained words `P` whose
child `P·ℓ` is **not** in `set` — the boundary of the truncation, one list per channel,
in the set's own order.

Why this is worth a function: the stochastic solve enumerates target words *in the set*
only. The invariance equation of channel `ℓ` at the word `P` — the coefficient of
`z^γ J_P ∘ dZ^ℓ` in the invariance identity — is the equation *for* the word `P·ℓ`, so
when `P·ℓ` is outside the set that equation is never formed, never asserted and never
warned about (`SolveTraversal.jl`, `solve_stochastic_coefficients!`). Under `:all` this
happens only at the degree cap; under the input rule `:input` it happens at **every**
letter word on the drift channel, because `P·0` is excluded by construction — the drift
equation there is carried by the masters' reduced flow, not by a word,
and the residual at each letter word is exactly the term `A·W_{γ,P} − B·∂_zW_{γ,P}·R_0 + …`
that the absent child would have cancelled. The list is what lets a solve *say*
which equations it does not satisfy instead of leaving that to an a-posteriori residual.

The empty word and the pure-drift word `(0)` are seeded, not solved, and appear here
like any other retained word. Under `:input`, `(0)`'s drift child `(0,0)` is absent by
construction; under `:all` it is present whenever the degree cap admits it.
"""
function truncation_boundary(set::WordSet)
    channels = set.noise_count + 1
    boundary = [Int[] for _ in 1:channels]
    for id in eachindex(set)
        for letter in 0:(channels - 1)
            iszero(child_id(set, id, letter)) && push!(boundary[letter + 1], Int(id))
        end
    end
    return boundary
end

"""
    truncation_boundary_report(set::WordSet; io = stdout, limit = 12,
                               max_word_degree = nothing) -> boundary

Print [`truncation_boundary`](@ref) as a reader-facing report — per channel, how many
retained words have no child there, which ones (up to `limit`, lowest degree first), and
the sentence that says what it means — and return the boundary. With `max_word_degree`
given, the words at that degree are counted separately as "at the cap" (expected under
any rule) from those below it (a rule's own exclusion, which is the case that matters).
"""
function truncation_boundary_report(set::WordSet; io::IO = stdout, limit::Integer = 12,
        max_word_degree::Union{Nothing, Integer} = nothing)
    boundary = truncation_boundary(set)
    channels = set.noise_count + 1
    println(io, "truncation boundary — invariance equations this word set does NOT form")
    println(io,
        "  (the equation of channel ℓ at word P is the equation FOR the word P·ℓ; " *
        "P·ℓ absent ⇒ never formed)")
    for letter in 0:(channels - 1)
        ids = boundary[letter + 1]
        label = letter == 0 ? "drift channel (ℓ = 0)" : "noise channel ℓ = $(letter)"
        if max_word_degree === nothing
            println(io, "  ", label, ": ", length(ids), " retained word(s) without a child")
        else
            # "At the cap" is a statement about the CHILD: `P·ℓ` costs `degree(P)` plus the
            # letter's own weight, so under `[2, 2, 1]` a degree-4 word has no drift child
            # at cap 5 whatever the rule says.
            weight = Int(set.letter_weights[letter + 1])
            at_cap = count(id -> degree(set, id) + weight > max_word_degree, ids)
            println(
                io, "  ", label, ": ", length(ids), " retained word(s) without a child — ",
                at_cap, " because the child would exceed the degree cap ", max_word_degree,
                " (expected), ", length(ids) - at_cap, " excluded by the word rule")
        end
        shown = first(sort(ids; by = id -> (degree(set, id), id)), limit)
        isempty(shown) || println(io, "      ",
            join((string(set[id]) for id in shown), " "),
            length(ids) > limit ? "  … (+$(length(ids) - limit))" : "")
    end
    drift_below = max_word_degree === nothing ? length(boundary[1]) :
                  count(
        id -> degree(set, id) + Int(set.letter_weights[1]) <= max_word_degree,
        boundary[1])
    if drift_below > 0
        println(io, "  ⇒ the chart is invariant under the noise channels only at ",
            drift_below, " word(s): their drift-channel residual is the term the absent ",
            "drift child would have cancelled (`A·W_P − B·∂_zW_P·R_0 + …`).")
    end
    return boundary
end
