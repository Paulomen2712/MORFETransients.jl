# ---------------------------------------------------------------------------
# Signature evaluation: the Chen recurrence, streaming and windowed
# ---------------------------------------------------------------------------
#
# How to turn a driving path into the vector of iterated Stratonovich integrals, as
# against `SignaturePlan.jl`'s which splits the recurrence will need and how much
# workspace they take. Everything here consumes a plan and a cache built there and
# writes numbers; it derives no dependency of its own.
#
# Two shapes of the same recurrence, and the split is about who owns the path:
#
#   streaming  the caller supplies `generator!(increments, step)` and the whole path
#              is never materialised -- the entry point the driving-path generators
#              are written for, plus a matrix form for a path already in memory
#   windowed   a finite window is summarised once (`straight_segment_signature!`) and
#              windows are joined by Chen's identity (`chen_concatenate!`), so a long
#              path is reduced to a short sequence of window signatures
#
# The allocating forms are thin wrappers that size the result and the cache; the
# in-place forms are the ones the hot paths call.

"""
    iterated_stratonovich_integrals!(result, generator!, n_steps, plan, cache)

Compute Stratonovich iterated integrals (the iterated integrals of Eq. (4.7), Section 4.2.1 of the thesis) from a
streaming increment source, joining the steps by Chen's relation (Appendix D.4).

# Arguments
- `result`: one entry per word of `plan.word_set`, overwritten;
- `generator!`: `generator!(increments, step)` fills the drift increment at index 1 and the load letters' increments at
  indices `2:end` for each step in `1:n_steps`; the path is straight over each step;
- `n_steps`: the number of steps;
- `plan`, `cache`: a [`SignaturePlan`](@ref) and a [`ChenCache`](@ref) of the same word set.
"""
function iterated_stratonovich_integrals!(
        result::AbstractVector,
        generator!,
        n_steps::Integer,
        plan::SignaturePlan,
        cache::ChenCache{T}
) where {T}
    length(result) == length(plan.word_set) || throw(DimensionMismatch(
        "Result has length $(length(result)); expected $(length(plan.word_set))."))
    n_steps >= 0 || throw(ArgumentError(
        "The number of driving steps must be non-negative; got $n_steps."))
    required_channels = plan.word_set.noise_count + 1
    word_set = plan.word_set
    word_count = length(word_set)
    length(cache.signatures) == word_count &&
    length(cache.next_signatures) == word_count &&
    length(cache.local_signatures) == word_count ||
        throw(DimensionMismatch(
            "Signature cache is incompatible with the supplied plan."))
    length(cache.increments) == required_channels || throw(DimensionMismatch(
        "Signature cache has $(length(cache.increments)) driving-channel " *
        "entries; expected $required_channels."))

    signatures = cache.signatures
    next_signatures = cache.next_signatures
    local_signatures = cache.local_signatures
    increments = cache.increments

    # The empty word's signature is `1` in all three buffers, always: it is the
    # signature of the empty path, of any straight segment, and of every Chen
    # update (its one split is the trivial `(e, e)`, reproducing `1 * 1`). So it
    # is written once here and the loops below start at 2. `next_signatures[1]`
    # matters as much as the other two because the two accumulators are swapped
    # each step -- get it wrong and every signature picks up a factor of zero,
    # which is not subtle.
    #
    # `next_signatures` needs no `fill!`: every entry from 2 up is assigned
    # unconditionally by the split loop before it is ever read.
    fill!(signatures, zero(T))
    @inbounds signatures[Words.EMPTY_WORD_ID] = one(T)
    @inbounds next_signatures[Words.EMPTY_WORD_ID] = one(T)
    @inbounds local_signatures[Words.EMPTY_WORD_ID] = one(T)

    for step in 1:n_steps
        generator!(increments, step)

        @inbounds for word_id in 2:word_count
            # `prefix_id` indexes and nothing else, so it stays in the
            # set's compact ID type. `letter` is widened because it is
            # about to be incremented, and a letter at `typemax(Letter)`
            # would wrap.
            prefix_id = word_set.prefix_ids[word_id]
            letter = word_set.last_letters[word_id]
            local_signatures[word_id] = local_signatures[prefix_id] *
                                        increments[Int(letter) + 1] /
                                        plan.levels[word_id]
        end

        @inbounds for word_id in 2:word_count
            value = zero(T)
            first_split = plan.split_offsets[word_id]
            last_split = plan.split_offsets[word_id + 1] - 1
            for split_id in first_split:last_split
                value += signatures[plan.split_prefix_ids[split_id]] *
                         local_signatures[plan.split_suffix_ids[split_id]]
            end
            next_signatures[word_id] = value
        end
        signatures, next_signatures = next_signatures, signatures
    end

    copyto!(result, signatures)
    return result
end

"""
    iterated_stratonovich_integrals!(result, X, plan, cache)

Compute piecewise-linear Stratonovich iterated integrals into `result`, which is
aligned with `plan.word_set`. Rows of `X` are indexed as `letter + 1`, so row 1
is time and row `k + 1` is noise letter `k`.
"""
function iterated_stratonovich_integrals!(
        result::AbstractVector,
        X::AbstractMatrix{<:Number},
        plan::SignaturePlan,
        cache::ChenCache{T}
) where {T}
    size(X, 2) >= 1 ||
        throw(ArgumentError("Driving path must contain at least one sample."))
    required_channels = plan.word_set.noise_count + 1
    size(X, 1) >= required_channels || throw(DimensionMismatch(
        "Driving path has $(size(X, 1)) channels; expected at least " *
        "$required_channels."))
    # A local closure keeps `T` and `X` in scope without storing either in a
    # separate generator object.
    generator! = @inline function (increments, step)
        @inbounds for channel in eachindex(increments)
            increments[channel] = T(X[channel, step + 1] - X[channel, step])
        end
        return nothing
    end
    return iterated_stratonovich_integrals!(
        result, generator!, size(X, 2) - 1, plan, cache)
end

"""
    iterated_stratonovich_integrals(X, plan[, cache]) -> Vector
    iterated_stratonovich_integrals(X, wordset) -> Vector

Signature of the piecewise-linear path `X` over a whole word set: entry `i` is the
iterated Stratonovich integral `J_I` of the word stored at ID `i`.

Rows of `X` are indexed as `letter + 1`, so row 1 is time and row `k + 1` is noise
letter `k`; columns are path samples, and `size(X, 2) - 1` steps are taken.

Allocating form of [`iterated_stratonovich_integrals!`](@ref). The `wordset` method
builds a [`SignaturePlan`](@ref) on every call, which is the expensive part — pass a
plan instead, and for repeated evaluation a [`ChenCache`](@ref) with it.
"""
function iterated_stratonovich_integrals(
        X::AbstractMatrix{<:Number},
        plan::SignaturePlan,
        cache::ChenCache{T}
) where {T}
    result = Vector{T}(undef, length(plan.word_set))
    return iterated_stratonovich_integrals!(result, X, plan, cache)
end

function iterated_stratonovich_integrals(
        X::AbstractMatrix{<:Number},
        plan::SignaturePlan
)
    T = promote_type(eltype(X), Float64)
    return iterated_stratonovich_integrals(
        X, plan, ChenCache(T, plan))
end

function iterated_stratonovich_integrals(
        X::AbstractMatrix{<:Number},
        wordset::WordSet
)
    return iterated_stratonovich_integrals(X, SignaturePlan(wordset))
end

# =============================================================================
# Finite-window signatures
# =============================================================================
#
# `iterated_stratonovich_integrals!` returns the signature of the whole path,
# endpoint only. The three entry points below supply the finite-window form,
# for a restarted integrator that needs the signature of each window as it goes.

"""
    straight_segment_signature!(result, increment, plan) -> result

Signature of **one straight segment**, `S_w = ∏ΔX / |w|!`, built by the prefix
recurrence `S_w = S_{prefix(w)} · ΔX_{last(w)} / level(w)`.

`increment` is indexed as `letter + 1`: entry 1 is the time increment and entry
`k + 1` is noise letter `k`, matching the rows of `X` in
[`iterated_stratonovich_integrals!`](@ref).

Reads only `prefix_ids`, `last_letters` and `plan.levels` — **never the Chen
split table.** That is what lets [`window_signatures!`](@ref) run its
every-step-restart path without a `ChenCache` at all.

Every entry of `result` is overwritten, so it needs no pre-zeroing.
"""
function straight_segment_signature!(
        result::AbstractVector,
        increment::AbstractVector{<:Number},
        plan::SignaturePlan
)
    word_set = plan.word_set
    word_count = length(word_set)
    length(result) == word_count || throw(DimensionMismatch(
        "Result has length $(length(result)); expected $word_count."))
    required_channels = word_set.noise_count + 1
    length(increment) >= required_channels || throw(DimensionMismatch(
        "Increment has $(length(increment)) driving channels; expected at " *
        "least $required_channels."))

    # The empty word's signature is `1` for any straight segment. Words from 2
    # up are assigned unconditionally by the recurrence, in an order where every
    # prefix precedes its extensions, so nothing else needs seeding.
    @inbounds result[Words.EMPTY_WORD_ID] = one(eltype(result))
    @inbounds for word_id in 2:word_count
        prefix_id = word_set.prefix_ids[word_id]
        letter = word_set.last_letters[word_id]
        result[word_id] = result[prefix_id] *
                          increment[Int(letter) + 1] /
                          plan.levels[word_id]
    end
    return result
end

"""
    chen_concatenate!(result, left, right, plan) -> result

Chen concatenation of the signatures of two adjacent intervals:
`result = left ⊗ right`, summing `left[prefix] · right[suffix]` over every
deconcatenation of each word.

`result` must share no memory with either input — entries are overwritten while later
words still read the inputs, and an aliased call produces plausible wrong numbers rather
than an error. Only the identical array (`result === left` or `result === right`) is
refused; distinct views that overlap (`view(v, 2:n+1)` against `view(v, 1:n)`) are not
detected, so do not pass them.
"""
function chen_concatenate!(
        result::AbstractVector,
        left::AbstractVector,
        right::AbstractVector,
        plan::SignaturePlan
)
    word_count = length(plan.word_set)
    length(result) == word_count &&
    length(left) == word_count &&
    length(right) == word_count || throw(DimensionMismatch(
        "Chen concatenation needs three vectors of length $word_count; got " *
        "$(length(result)), $(length(left)) and $(length(right))."))
    result === left && throw(ArgumentError(
        "`result` aliases `left`; Chen concatenation needs a distinct output."))
    result === right && throw(ArgumentError(
        "`result` aliases `right`; Chen concatenation needs a distinct output."))

    T = eltype(result)
    @inbounds result[Words.EMPTY_WORD_ID] = one(T)
    @inbounds for word_id in 2:word_count
        value = zero(T)
        first_split = plan.split_offsets[word_id]
        last_split = plan.split_offsets[word_id + 1] - 1
        for split_id in first_split:last_split
            value += left[plan.split_prefix_ids[split_id]] *
                     right[plan.split_suffix_ids[split_id]]
        end
        result[word_id] = value
    end
    return result
end

"""
    window_signatures!(signatures, increments, plan; restart_steps, cache = nothing)

Per-step signature history over `increments`, restarting the signature at the
empty word every `restart_steps` steps.

`signatures` is `(length(plan.word_set), size(increments, 2) + 1)`. Column 1 is
the signature of the empty path; column `k + 1` is the signature of the window
that **ends** at step `k`.

Two limits bracket everything in between:

  - `restart_steps = size(increments, 2)` is the global path. Its last column
    equals [`iterated_stratonovich_integrals!`](@ref) over the same increments,
    which is the independent oracle for this recurrence.
  - `restart_steps = 1` never concatenates: column `k + 1` is the straight-segment
    signature of increment `k` alone. No split table is read and **no `ChenCache`
    is allocated**, because at every-step restart `straight_segment_signature!` is
    the entire online cost.

That fast path is exact, not an approximation: concatenating the identity
signature on the left leaves the right factor unchanged term by term — the only
split contributing is `(∅, w)`, and the rest add `0 · x`.

`cache` is reused when supplied and allocated internally otherwise; it is ignored
at `restart_steps = 1`. Windows are joined by Chen's relation (Appendix D.4 of the thesis).

# Keyword arguments
- `restart_steps`: the window length in steps (required);
- `cache = nothing`: a [`ChenCache`](@ref) to reuse.
"""
function window_signatures!(
        signatures::AbstractMatrix,
        increments::AbstractMatrix{<:Number},
        plan::SignaturePlan;
        restart_steps::Integer,
        cache::Union{Nothing, ChenCache} = nothing
)
    word_set = plan.word_set
    word_count = length(word_set)
    n_steps = size(increments, 2)
    T = eltype(signatures)

    size(signatures, 1) == word_count || throw(DimensionMismatch(
        "Signature history has $(size(signatures, 1)) rows; expected " *
        "$word_count."))
    size(signatures, 2) == n_steps + 1 || throw(DimensionMismatch(
        "Signature history has $(size(signatures, 2)) columns; expected " *
        "$(n_steps + 1) for $n_steps steps."))
    restart_steps >= 1 || throw(ArgumentError(
        "`restart_steps` must be at least 1; got $restart_steps."))
    required_channels = word_set.noise_count + 1
    size(increments, 1) >= required_channels || throw(DimensionMismatch(
        "Increments have $(size(increments, 1)) driving channels; expected at " *
        "least $required_channels."))

    fill!(signatures, zero(T))
    @inbounds signatures[Words.EMPTY_WORD_ID, 1] = one(T)

    if restart_steps == 1
        for step in 1:n_steps
            straight_segment_signature!(
                view(signatures, :, step + 1),
                view(increments, :, step),
                plan
            )
        end
        return signatures
    end

    workspace = cache === nothing ? ChenCache(T, plan) : cache
    length(workspace.signatures) == word_count &&
    length(workspace.next_signatures) == word_count &&
    length(workspace.local_signatures) == word_count ||
        throw(DimensionMismatch(
            "Signature cache is incompatible with the supplied plan."))

    current = workspace.signatures
    next = workspace.next_signatures
    local_signature = workspace.local_signatures
    @inbounds next[Words.EMPTY_WORD_ID] = one(T)
    @inbounds local_signature[Words.EMPTY_WORD_ID] = one(T)

    for step in 1:n_steps
        # A restart is the empty-path signature, not a rescaling of the previous
        # window: the whole point is that the new window carries no history.
        if (step - 1) % restart_steps == 0
            fill!(current, zero(T))
            @inbounds current[Words.EMPTY_WORD_ID] = one(T)
        end
        straight_segment_signature!(
            local_signature, view(increments, :, step), plan)
        chen_concatenate!(next, current, local_signature, plan)
        current, next = next, current
        @inbounds signatures[:, step + 1] .= current
    end
    return signatures
end

"""
    window_signatures(increments, plan; restart_steps, cache = nothing)

Allocating form of [`window_signatures!`](@ref); the keywords are the same.
"""
function window_signatures(
        increments::AbstractMatrix{<:Number},
        plan::SignaturePlan;
        restart_steps::Integer,
        cache::Union{Nothing, ChenCache} = nothing
)
    T = cache === nothing ? promote_type(eltype(increments), Float64) :
        eltype(cache)
    signatures = Matrix{T}(
        undef, length(plan.word_set), size(increments, 2) + 1)
    return window_signatures!(
        signatures, increments, plan; restart_steps, cache)
end
