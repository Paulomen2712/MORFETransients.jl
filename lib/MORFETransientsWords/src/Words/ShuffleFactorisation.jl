# ---------------------------------------------------------------------------
# Inverse shuffle factorisations
# ---------------------------------------------------------------------------
#
# Given a target word, which tuples of factor words shuffle to it and with what
# multiplicity -- as against `WordSet.jl`'s concatenation tables, which answer the
# opposite question of what one word extends to. `concat` builds the word for
# `integral J_a o dJ_b`; the pointwise product `J_a * J_b` is what expands into the
# sum this file enumerates.
#
# Two entry points on the same machinery, split by the banner further down. The first
# half answers one target at a time (`shuffle_factorisations_asymmetric` — reached by no
# solver path, kept because its reference test `test/references/test_example_03.jl` of this library
# is its consumer); the second
# half answers every target in a `WordSet` at once, walking the target prefix tree so
# that a shared prefix is factorised once (`build_shuffle_plan`). They stay in one file
# because they share `WordFactorisationEntry` and `ShufflePlan`, which is what the plan
# is a container of.
"""
    WordFactorisationEntry

One result from an inverse shuffle factorisation. `factor_indices` contains
one `WordSet` ID per labelled factor slot, and `multiplier` is the number of
order-preserving assignments producing the target word.
"""
struct WordFactorisationEntry{Q, MT <: Integer}
    factor_indices::NTuple{Q, WordID}
    multiplier::MT
end

"""
    ShufflePlan

Counted inverse shuffle factorisations for every target in a `WordSet`.
Target slices are addressed independently of the order in which the target
prefix tree was traversed while constructing the plan.
"""
struct ShufflePlan{Q, MT <: Integer}
    starts::Vector{Int}
    lengths::Vector{Int}
    entries::Vector{WordFactorisationEntry{Q, MT}}
end

function Base.:(==)(a::WordFactorisationEntry, b::WordFactorisationEntry)
    a.factor_indices == b.factor_indices && a.multiplier == b.multiplier
end
Base.length(entry::WordFactorisationEntry) = length(entry.factor_indices)
Base.getindex(entry::WordFactorisationEntry, slot::Int) = entry.factor_indices[slot]

function entries_for(plan::ShufflePlan, target_word_id::Integer)
    @assert 1 <= target_word_id <= length(plan.starts) "target word id out of bounds"
    first_entry = @inbounds plan.starts[target_word_id]
    count = @inbounds plan.lengths[target_word_id]
    iszero(count) &&
        return @view plan.entries[first_entry:(first_entry - 1)]
    return @view plan.entries[first_entry:(first_entry + count - 1)]
end

# ---------------------------------------------------------------------------
# Counted asymmetric inverse shuffle
# ---------------------------------------------------------------------------

@inline _transition_is_reachable(
    ::Nothing,
    slot::Int,
    child_word_id::Integer
) = true

@inline _transition_is_reachable(
    reachable_masks::NTuple{Q, BitVector},
    slot::Int,
    child_word_id::Integer
) where {Q} = @inbounds reachable_masks[slot][child_word_id]

"""
    advance!(destination, parent, letter, set[, reachable_masks])

Advance a counted inverse-shuffle frontier across one target letter. Frontier
states are tuples of actual `WordSet` IDs. The parent is read-only and must not
alias the reusable destination workspace.
"""
function advance!(
        destination::Dict{NTuple{Q, WordID}, MT},
        parent::Dict{NTuple{Q, WordID}, MT},
        letter::Integer,
        set::WordSet,
        reachable_masks::Union{Nothing, NTuple{Q, BitVector}} = nothing;
        prune_time_leading::Bool = false
) where {Q, MT <: Integer}
    empty!(destination)

    for (state, count) in parent
        for slot in 1:Q
            # Theorem A: a factor whose first letter is the time letter is `(0)` or time-leading — its coefficient is zero
            # (`is_time_leading`), and appending letters keeps it so; the whole subtree is a product with a zero factor.
            prune_time_leading && iszero(letter) && state[slot] == EMPTY_WORD_ID && continue
            next_word_id = child_id(set, state[slot], letter)
            iszero(next_word_id) && continue
            _transition_is_reachable(
                reachable_masks, slot, next_word_id) || continue

            next_state = Base.setindex(state, next_word_id, slot)
            destination[next_state] = Base.Checked.checked_add(
                get(destination, next_state, zero(MT)),
                count
            )
        end
    end
    return destination
end

function _candidate_masks(
        set::WordSet,
        candidate_indices::AbstractVector{Int}
)
    terminal_mask = falses(length(set))
    reachable_mask = falses(length(set))

    for candidate_index in candidate_indices
        1 <= candidate_index <= length(set) || throw(ArgumentError(
            "candidate word id $candidate_index is out of bounds"))
        terminal_mask[candidate_index] = true

        word_id = WordID(candidate_index)
        while !iszero(word_id)
            reachable_mask[word_id] = true
            word_id = @inbounds set.prefix_ids[word_id]
        end
    end
    return terminal_mask, reachable_mask
end

function _slot_candidate_masks(
        set::WordSet,
        slot_candidate_indices::NTuple{Q, AbstractVector{<:Integer}}
) where {Q}
    masks = ntuple(Val(Q)) do slot
        _candidate_masks(set, slot_candidate_indices[slot])
    end
    terminal_masks = ntuple(slot -> masks[slot][1], Val(Q))
    reachable_masks = ntuple(slot -> masks[slot][2], Val(Q))
    return terminal_masks, reachable_masks
end

@inline function _is_terminal_state(
        state::NTuple{Q, WordID},
        terminal_masks::NTuple{Q, BitVector}
) where {Q}
    for slot in 1:Q
        @inbounds terminal_masks[slot][state[slot]] || return false
    end
    return true
end

function _sort_entry_slice!(
        entries::Vector{WordFactorisationEntry{Q, MT}},
        first_entry::Int
) where {Q, MT <: Integer}
    last_entry = length(entries)
    first_entry < last_entry && sort!(
        @view(entries[first_entry:last_entry]);
        by = entry -> entry.factor_indices
    )
    return entries
end

function _append_terminal_entries!(
        entries::Vector{WordFactorisationEntry{Q, MT}},
        frontier::Dict{NTuple{Q, WordID}, MT},
        terminal_masks::NTuple{Q, BitVector}
) where {Q, MT <: Integer}
    first_entry = length(entries) + 1
    for (state, count) in frontier
        _is_terminal_state(state, terminal_masks) || continue
        push!(entries, WordFactorisationEntry{Q, MT}(state, count))
    end
    _sort_entry_slice!(entries, first_entry)
    return entries
end

function _factorisations_with_masks(
        set::WordSet,
        target::Word,
        terminal_masks::NTuple{Q, BitVector},
        reachable_masks::NTuple{Q, BitVector},
        ::Type{MT}
) where {Q, MT <: Integer}
    State = NTuple{Q, WordID}
    parent = Dict{State, MT}()
    destination = Dict{State, MT}()
    # `one(WordID)`, not `EMPTY_WORD_ID`: the state must be a `State` exactly, or
    # every lookup converts the key.
    root_state = ntuple(_ -> one(WordID), Val(Q))
    parent[root_state] = one(MT)

    for letter in target
        advance!(
            destination,
            parent,
            letter,
            set,
            reachable_masks
        )
        parent, destination = destination, parent
        isempty(parent) && break
    end

    entries = WordFactorisationEntry{Q, MT}[]
    sizehint!(entries, length(parent))
    _append_terminal_entries!(entries, parent, terminal_masks)
    return entries
end

function _zero_factor_entries(
        set::WordSet,
        target::Word,
        ::Type{MT}
) where {MT <: Integer}
    Entry = WordFactorisationEntry{0, MT}
    return isempty(target) ? Entry[Entry((), one(MT))] : Entry[]
end

"""
    shuffle_factorisations_asymmetric(
        set, target, num_factors, candidate_indices=1:length(set); MT=Int)

Return every counted labelled factor-word tuple whose shuffle produces
`target`, restricted to `candidate_indices`. Candidate reachability is stored
only in temporary masks for this convenience operation.
"""
function shuffle_factorisations_asymmetric(
        set::WordSet,
        target::Word,
        num_factors::Int,
        candidate_indices::AbstractVector{Int} = 1:length(set);
        MT::Type{<:Integer} = Int
)
    num_factors >= 0 ||
        throw(ArgumentError("num_factors must be non-negative"))
    num_factors == 0 && return _zero_factor_entries(set, target, MT)

    terminal_mask, reachable_mask = _candidate_masks(set, candidate_indices)
    terminal_masks = ntuple(_ -> terminal_mask, Val(num_factors))
    reachable_masks = ntuple(_ -> reachable_mask, Val(num_factors))
    return _factorisations_with_masks(
        set,
        target,
        terminal_masks,
        reachable_masks,
        MT
    )
end

"""
    shuffle_factorisations_asymmetric(
        set, target, slot_candidate_indices; MT=Int)

As above, with independent admissible candidates for every labelled slot.
"""
function shuffle_factorisations_asymmetric(
        set::WordSet,
        target::Word,
        slot_candidate_indices::NTuple{Q, AbstractVector{Int}};
        MT::Type{<:Integer} = Int
) where {Q}
    Q == 0 && return _zero_factor_entries(set, target, MT)
    terminal_masks, reachable_masks = _slot_candidate_masks(set, slot_candidate_indices)
    return _factorisations_with_masks(
        set,
        target,
        terminal_masks,
        reachable_masks,
        MT
    )
end

# ---------------------------------------------------------------------------
# Prefix-reusing inverse shuffle plans
# ---------------------------------------------------------------------------

function _append_plan_entries!(
        starts::Vector{Int},
        lengths::Vector{Int},
        entries::Vector{WordFactorisationEntry{Q, MT}},
        target_word_id::Integer,
        frontier::Dict{NTuple{Q, WordID}, MT}
) where {Q, MT <: Integer}
    first_entry = length(entries) + 1
    @inbounds starts[target_word_id] = first_entry

    for (state, count) in frontier
        push!(entries, WordFactorisationEntry{Q, MT}(state, count))
    end
    _sort_entry_slice!(entries, first_entry)
    @inbounds lengths[target_word_id] = length(entries) - first_entry + 1
    return entries
end

function _traverse_target_prefixes!(
        starts::Vector{Int},
        lengths::Vector{Int},
        entries::Vector{WordFactorisationEntry{Q, MT}},
        set::WordSet,
        target_word_id::Integer,
        depth::Int,
        frontiers::Vector{Dict{NTuple{Q, WordID}, MT}},
        prune_time_leading::Bool = false
) where {Q, MT <: Integer}
    parent_frontier = @inbounds frontiers[depth + 1]
    _append_plan_entries!(
        starts,
        lengths,
        entries,
        target_word_id,
        parent_frontier
    )

    foreach_child(set, target_word_id) do letter, child_target_id
        child_frontier = @inbounds frontiers[depth + 2]
        advance!(child_frontier, parent_frontier, letter, set; prune_time_leading)
        _traverse_target_prefixes!(
            starts,
            lengths,
            entries,
            set,
            child_target_id,
            depth + 1,
            frontiers,
            prune_time_leading
        )
    end
    return entries
end

function _build_positive_arity_shuffle_plan(
        set::WordSet,
        ::Val{Q},
        ::Type{MT},
        prune_time_leading::Bool = false
) where {Q, MT <: Integer}
    starts = Vector{Int}(undef, length(set))
    lengths = Vector{Int}(undef, length(set))
    entries = WordFactorisationEntry{Q, MT}[]
    sizehint!(entries, length(set))

    State = NTuple{Q, WordID}
    frontiers = [Dict{State, MT}() for _ in 0:(set.max_level)]
    root_state = ntuple(_ -> one(WordID), Val(Q))
    frontiers[1][root_state] = one(MT)

    _traverse_target_prefixes!(
        starts,
        lengths,
        entries,
        set,
        EMPTY_WORD_ID,
        0,
        frontiers,
        prune_time_leading
    )
    return ShufflePlan{Q, MT}(starts, lengths, entries)
end

function _build_zero_arity_shuffle_plan(
        set::WordSet,
        ::Type{MT}
) where {MT <: Integer}
    starts = Vector{Int}(undef, length(set))
    lengths = zeros(Int, length(set))
    entries = WordFactorisationEntry{0, MT}[]
    sizehint!(entries, 1)

    for target_word_id in eachindex(set)
        @inbounds starts[target_word_id] = length(entries) + 1
        if target_word_id == EMPTY_WORD_ID
            push!(
                entries,
                WordFactorisationEntry{0, MT}((), one(MT))
            )
            @inbounds lengths[target_word_id] = 1
        end
    end
    return ShufflePlan{0, MT}(starts, lengths, entries)
end

"""
    shuffle_counter_type(set, Val(Q)) -> Type

The narrowest of `Int`, `Int128` and `BigInt` that holds every multiplicity a `Q`-ary shuffle plan of `set` counts.
A labelled `Q`-tuple's count — and every partial count `advance!` accumulates on the way — is at most
the multinomial of its lengths, so the largest is the balanced multinomial `n!/(k₁!…k_Q!)` of the set's longest word
(`n` letters, every `k_i ∈ {⌊n/Q⌋, ⌈n/Q⌉}`), reached by the pure-drift tower `0^n`. The solver used `MT = Int` for every
plan, and the cubic plan of a set holding `0^44` overflowed (`OverflowError` in `advance!`); below that point
this returns `Int`, so every plan — and every solve — there is unchanged bit for bit.
"""
function shuffle_counter_type(set::WordSet, ::Val{Q}) where {Q}
    Q <= 1 && return Int
    n = maximum(length, set.words)
    q, r = divrem(n, Q)
    bound = factorial(big(n)) ÷ (factorial(big(q + 1))^r * factorial(big(q))^(Q - r))
    bound <= typemax(Int) && return Int
    bound <= typemax(Int128) && return Int128
    return BigInt
end

"""
    build_shuffle_plan(wordset, Val(q); MT=UInt64)

Precompute counted labelled inverse shuffle factorisations for every target word.

`MT` is the multiplicity width and is a genuine choice: a large word set can overflow a
narrow one, `advance!` accumulates through `checked_add` so an overflow throws rather than
wraps, and `BigInt` is the escape hatch when it does. The word-ID width is not a choice --
it is the set's own, fixed in `Words.jl`.

The direct builder defaults to `UInt64`. The solver overrides that default with
[`shuffle_counter_type`](@ref), using `Int` while it is safe and widening when required.

`prune_time_leading = true` (the solver's plans) leaves out every
factorisation with a factor that starts with the time letter — `(0)` or a time-leading word,
whose chart and reduced coefficients vanish (Section 4.4 of the thesis; [`is_time_leading`](@ref)): the
products it would weigh are zero, so the plan the solver reads is exact without them. It is
pruned during the build (a factor's first letter decides it), which is where the memory of a
long drift-letter word set went: a cubic term's plan for a word with two driver letters and
`n` drift letters holds `O(n⁶)` factor triples, the pruned one `O(n²)`. Not for a plan of
signature products, where `S_{(0)·J}` is not zero.
"""
function build_shuffle_plan(
        set::WordSet,
        ::Val{Q};
        MT::Type{<:Integer} = UInt64,
        prune_time_leading::Bool = false
) where {Q}
    Q >= 0 || throw(ArgumentError("shuffle arity must be non-negative"))
    Q == 0 &&
        return _build_zero_arity_shuffle_plan(set, MT)
    return _build_positive_arity_shuffle_plan(
        set,
        Val(Q),
        MT,
        prune_time_leading
    )
end

function build_shuffle_plan(set::WordSet, q::Integer; kwargs...)
    build_shuffle_plan(set, Val(Int(q)); kwargs...)
end
