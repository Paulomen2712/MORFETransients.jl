# ---------------------------------------------------------------------------
# Chen dependency plan and the numerical workspace it sizes
# ---------------------------------------------------------------------------
# There is no automatic Chen closure. `_chen_splits` asks for exactly the
# prefixes and suffixes Chen's identity needs, so a missing dependency is
# detected once, while the plan is built; evaluation then trusts the plan.

function _chen_splits(words::Vector{Word}, index::Dict{Word, Int})
    total_splits = 0
    for w in words
        total_splits += length(w) + 1
    end

    offsets = Vector{Int}(undef, length(words) + 1)
    prefix_ids = Vector{Int}(undef, total_splits)
    suffix_ids = Vector{Int}(undef, total_splits)
    cursor = 1
    for (i, w) in enumerate(words)
        offsets[i] = cursor
        r = length(w)
        for p in 0:r
            prefix_ids[cursor] = _required_split_id(index, w[1:p], w)
            suffix_ids[cursor] = _required_split_id(index, w[(p + 1):r], w)
            cursor += 1
        end
    end
    offsets[length(words) + 1] = cursor
    return offsets, prefix_ids, suffix_ids
end

@inline function _required_split_id(
        index::Dict{Word, Int},
        factor::Word,
        target::Word
)
    word_id = get(index, factor, 0)
    iszero(word_id) && throw(ArgumentError(
        "Chen's identity splits $target into factors that must themselves " *
        "be in the word set, but $factor is missing. Include it and rebuild " *
        "the WordSet; `words_up_to_degree` and `words_up_to_level` always " *
        "produce sets that are closed under taking substrings."))
    return word_id
end

"""
    SignaturePlan(wordset)

Dependency data for Chen signature evaluation: the CSR-encoded deconcatenation
splits, derived once from `wordset` and reusable across many paths. This
algorithm-specific metadata intentionally lives outside `WordSet`.

The per-word signature levels do not. They are `length(word)` and nothing else — a
property of the word set, not of Chen's identity — so they are a `WordSet` field and
this plan aliases the vector rather than building a second copy of it.

`wordset` must be closed under taking substrings -- the constructor throws an
`ArgumentError` naming the missing factor otherwise -- so that evaluation can
run unchecked. The splits are those of Chen's relation (Appendix D of the thesis).

# Fields
- `word_set`, `levels`: the words and their letter counts (the set's own vector);
- `split_offsets`, `split_prefix_ids`, `split_suffix_ids`: the deconcatenations of each word in CSR form, word `w`'s splits at
  `split_offsets[w] : split_offsets[w + 1] - 1`.
"""
struct SignaturePlan
    word_set::WordSet
    levels::Vector{Int}
    split_offsets::Vector{Int}
    split_prefix_ids::Vector{Int}
    split_suffix_ids::Vector{Int}
end

function SignaturePlan(wordset::WordSet)
    split_offsets, split_prefix_ids, split_suffix_ids = _chen_splits(
        wordset.words, wordset.index)
    return SignaturePlan(
        wordset,
        wordset.levels,
        split_offsets,
        split_prefix_ids,
        split_suffix_ids
    )
end

"""
    ChenCache(T, plan::SignaturePlan)

Reusable numerical workspace for Chen signature updates, of element type `T`, sized by `plan`.

# Fields
- `signatures`, `next_signatures`, `local_signatures`: three vectors of one entry per word;
- `increments`: one entry per letter, the time letter included.
"""
struct ChenCache{T <: Number}
    signatures::Vector{T}
    next_signatures::Vector{T}
    local_signatures::Vector{T}
    increments::Vector{T}
end

Base.eltype(::ChenCache{T}) where {T} = T

function ChenCache(
        ::Type{T},
        plan::SignaturePlan
) where {T <: Number}
    word_count = length(plan.word_set)
    channel_count = plan.word_set.noise_count + 1
    return ChenCache{T}(
        Vector{T}(undef, word_count),
        Vector{T}(undef, word_count),
        Vector{T}(undef, word_count),
        Vector{T}(undef, channel_count)
    )
end
