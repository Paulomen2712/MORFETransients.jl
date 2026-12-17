# The reduced path: with its signature history (`integrate_reduced!`), or alone
# (`integrate_reduced_trajectory!`, a level-one `R` on the no-signature fast path, a deeper one on the
# prefix closure of its support).

@doc raw"""
    integrate_reduced!(trajectory, signatures, R, z0, increments, cache) -> (trajectory, signatures)

Integrate the reduced dynamics along `increments`, filling both the reduced path and the
signature history that produced it.

  - `trajectory` is `(NVAR, n_steps + 1)`; column 1 is `z0`.
  - `signatures` is `(n_words, n_steps + 1)`; column 1 is the unit signature.
  - `increments` is `(channels, n_steps)` — row 1 is `dt`, row `k + 1` is noise letter `k`,
    and `channels` must be at least `m + 1`. These are **increments, not path samples**.
  - `z0` has length `NVAR`.

The signature is accumulated over **one window, the whole path** (the global Chen accumulation,
the only mode in which the reduced coordinates live on one continuous chart); the restart period
and the re-seeding states it took are removed.

# The step

```
N₀ = R(z, J) − L z e₁ᵀ            # (NVAR, m+1), column 1 is drift minus its linear part
z̃  = e^{LΔt} z + φ₁(LΔt) N₀ · Δ    # predictor, Δ the increment column
J  ← J ⊗ segment(Δ)               # Chen update
N₁ = R(z̃, J) − L z̃ e₁ᵀ
z  ← e^{LΔt} z + φ₁(LΔt) ½ (N₀ + N₁) · Δ     # corrector
```

`L` is [`linear_drift`](@ref)`(R)`; `e^{LΔt}` and `φ₁(LΔt)` are computed once per distinct
`Δt`. The predictor reads the signature at the interval's start and the corrector at its
end, which is the trapezoidal reading of both arguments and what makes this Stratonovich
rather than Itô.
"""
function integrate_reduced!(
        trajectory::AbstractMatrix,
        signatures::AbstractMatrix,
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache
)
    words = cache.plan.word_set
    n_steps = size(increments, 2)
    nvar = size(R.poly.coefficients, 1)
    channels = words.noise_count + 1

    size(trajectory) == (nvar, n_steps + 1) || throw(DimensionMismatch(
        "`trajectory` is $(size(trajectory)); expected $((nvar, n_steps + 1))."))
    size(signatures) == (length(words), n_steps + 1) || throw(DimensionMismatch(
        "`signatures` is $(size(signatures)); expected " *
        "$((length(words), n_steps + 1))."))
    length(z0) == nvar || throw(DimensionMismatch(
        "`z0` has length $(length(z0)); expected $nvar."))
    size(increments, 1) >= channels || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) driving channels; the word set needs " *
        "at least $channels (one drift plus $(words.noise_count) noise)."))
    for step in 1:n_steps                                    # audit_words row 13: no step backwards in time
        real(increments[1, step]) < 0 && throw(ArgumentError(
            "row one of `increments` (the time increments) must be non-negative; got $(increments[1, step]) at step $step."))
    end

    T = eltype(cache)
    current = cache.signature
    next = cache.next_signature
    local_signature = cache.local_signature
    increment = cache.increment
    fields = cache.fields
    predictor = cache.stage
    slope = cache.slope

    state = Vector{T}(undef, nvar)
    copyto!(state, z0)
    unit_signature!(current, words)
    @views trajectory[:, 1] .= state
    @views signatures[:, 1] .= current

    for step in 1:n_steps
        dt = _load_increment!(increment, increments, step, channels)

        # Predictor, against the signature at the interval's start: the linear drift is
        # taken out of the field and put back exactly through `e^{L dt}`, the rest through
        # `φ₁(L dt)`.
        _heun_predictor!(predictor, R, state, current, increment, cache, dt)

        # Chen update. `next` may not alias `current`, hence the swap rather than a
        # write-in-place; `chen_concatenate!` checks and throws, but the buffers are
        # here so the check never has to fire.
        straight_segment_signature!(local_signature, increment, cache.plan)
        chen_concatenate!(next, current, local_signature, cache.plan)
        current, next = next, current

        # Corrector, against the signature at the interval's end.
        _heun_corrector!(state, R, predictor, current, increment, cache, dt)

        @views trajectory[:, step + 1] .= state
        @views signatures[:, step + 1] .= current
    end

    # The caller's cache fields are immutable bindings, so a swapped pair would leave
    # `cache.signature` holding whichever buffer the loop finished on. Copying the result
    # back keeps the cache reusable and its fields meaning what their names say.
    current === cache.signature || copyto!(cache.signature, current)
    return trajectory, signatures
end

"""
    integrate_reduced_trajectory(R, z0, increments, cache) -> Matrix

The reduced trajectory alone, without ever forming a signature history. **Any `R`**: word
level ≤ 1 or deep (a multiplicative chart, or a fitted `R`).

# Two paths, chosen once at entry by the deepest level `R` occupies

**`r_level ≤ 1` — the fast path, exact.** A reduced coefficient stored at the word `M·ℓ` multiplies `J_M` on channel
`ℓ` (the convention of `StochasticReducedDynamics`), so `R_ℓ(z, J) = Σ R_{γ,Mℓ} z^γ J_M`. With `R` zero above level
one, every stored word is a single letter `ℓ`, `M` is the empty word and the field reads only `J_∅ = 1`. The one-letter
signature entries (the cumulative increments since the start) are kept as well, in `channels` additions per step. Every
additive chart has this shape; the level is read off `R`, not assumed.

**`r_level ≥ 2` — the deep path.** `R_ℓ(z, J) = Σ R_{γ,Mℓ} z^γ J_M`
reads `J_M` at every prefix `M` of its support. The signature is carried for the
**substring closure** of those prefixes — the smallest set `SignaturePlan`'s Chen recurrence
accepts — by the same `straight_segment_signature!` + `chen_concatenate!` step
[`integrate_reduced`](@ref) takes over the whole word set, and scattered into the word set's
signature vector before each evaluation (every other entry stays zero; `R` reads none of
them). `J(t_{k+1})` depends on the path alone, so the predictor reads `J_k` and the corrector
`J_{k+1}` and the step is unchanged. The sums are the full recurrence's own, split for split,
so the trajectory is **bit-identical to `integrate_reduced`'s** (test/Reduced).

# What it costs, against [`integrate_reduced`](@ref)

The full form builds a Chen recurrence over every retained word and stores an
`n_words x n_steps` history. At two channels and `max_word_degree = 8` that is 1 681 words
walked per step to read four of them, and a history of 1 681 rows to return one column's
worth of information. The deep path walks the closure of `R`'s prefixes only and stores no
history.

Use the full form when the signature history is **wanted** -- the contraction evaluator
reconstructs the physical state from it, and cannot work without it. Use this one when only
`y(t)` is needed, which is the whole case of the `Integrated` evaluator.
"""
function integrate_reduced_trajectory(
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache
)
    nvar = size(R.poly.coefficients, 1)
    trajectory = Matrix{eltype(cache)}(undef, nvar, size(increments, 2) + 1)
    return integrate_reduced_trajectory!(trajectory, R, z0, increments, cache)
end

"""
    integrate_reduced_trajectory!(trajectory, R, z0, increments, cache) -> trajectory

In-place form of [`integrate_reduced_trajectory`](@ref).
"""
function integrate_reduced_trajectory!(
        trajectory::AbstractMatrix,
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache
)
    words = cache.plan.word_set
    n_steps = size(increments, 2)
    nvar = size(R.poly.coefficients, 1)
    channels = words.noise_count + 1

    size(trajectory) == (nvar, n_steps + 1) || throw(DimensionMismatch(
        "`trajectory` is $(size(trajectory)); expected $((nvar, n_steps + 1))."))
    length(z0) == nvar || throw(DimensionMismatch(
        "`z0` has length $(length(z0)); expected $nvar."))
    size(increments, 1) >= channels || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) driving channels; the word set needs " *
        "at least $channels (one drift plus $(words.noise_count) noise)."))
    for step in 1:n_steps                                    # audit_words row 13: no step backwards in time
        real(increments[1, step]) < 0 && throw(ArgumentError(
            "row one of `increments` (the time increments) must be non-negative; got $(increments[1, step]) at step $step."))
    end

    # The deepest word level `R` occupies, once at entry. The fast path below drops every word
    # above level one, so a deep `R` takes the signature-carrying path and the fast path is
    # reached only where it is exact.
    r_level = _support_level(R, words)
    if r_level >= 2
        return _propagate_deep_trajectory!(trajectory, R, z0, increments, cache)
    end

    T = eltype(cache)
    current = cache.signature
    increment = cache.increment
    fields = cache.fields
    predictor = cache.stage
    slope = cache.slope

    # The one-letter word of each channel. `0` where the grading excluded it -- the drift
    # word costs 2 under the parabolic weights, so a degree-1 cap has no `Word(0)`.
    channel_words = [Int(child_id(words, EMPTY_WORD_ID, letter))
                     for letter in 0:(channels - 1)]

    state = Vector{T}(undef, nvar)
    copyto!(state, z0)
    unit_signature!(current, words)
    @views trajectory[:, 1] .= state

    for step in 1:n_steps
        dt = _load_increment!(increment, increments, step, channels)

        # Predictor, against the signature at the interval's start — the exponential
        # Heun step of `integrate_reduced!`, with the same operators.
        _heun_predictor!(predictor, R, state, current, increment, cache, dt)

        # **The Chen recurrence, reduced to what `R` can read.** Level-one entries are the
        # cumulative increments since the start; the empty word is the constant one; and
        # everything deeper stays at the zero `unit_signature!` left, which is exact because
        # `R` is zero there. `channels` additions, against a walk over every retained word.
        @inbounds for channel in 1:channels
            word_id = channel_words[channel]
            word_id == 0 && continue
            current[word_id] += increment[channel]
        end

        # Corrector, against the signature at the interval's end.
        _heun_corrector!(state, R, predictor, current, increment, cache, dt)

        @views trajectory[:, step + 1] .= state
    end
    return trajectory
end

"""
    level_one_part(R) -> StochasticReducedDynamics

`R` with every coefficient at a word of level ≥ 2 zeroed — `R` itself when it has none. It is
what the resummed test oracles read (their transport collapses `Σ_M R_{β,M·ℓ} J_M` to the
`M = ∅` term), so they integrate their reduced path with it too: the chart's deep words are the
signature evaluators' (`Windowed`, `Integrated`), and an evaluator that read them in `z` but not
in its transport would integrate two different reduced models at once.
"""
function level_one_part(R::StochasticReducedDynamics)
    words = word_set(R.poly)
    _support_level(R, words) <= 1 && return R
    coefficients = copy(R.poly.coefficients)
    for word_id in axes(coefficients, 3)
        words.levels[word_id] >= 2 && (coefficients[:, :, word_id] .= 0)
    end
    return StochasticReducedDynamics(
        DenseStratonovichPolynomial(coefficients, R.poly.multiindex_set, words),
        R.external_system_size)
end

# ── the deep path ──────────────────────────────────
#
# The deepest level `R` occupies. A non-allocating scan (the level-≤1 path's allocation test
# counts every byte of the call).
function _support_level(R::StochasticReducedDynamics, words::WordSet)
    level = 0
    coefficients = R.poly.coefficients
    @inbounds for word_id in axes(coefficients, 3)
        words.levels[word_id] > level || continue
        any(!iszero, view(coefficients, :, :, word_id)) && (level = words.levels[word_id])
    end
    return level
end

"""
    _deep_signature_plan(R, words) -> (plan, targets)

The Chen plan of the words a deep `R` reads: every prefix `M` of a complete word `M·ℓ` that
carries a coefficient, closed under substrings (`SignaturePlan` requires every Chen factor in
the set; a prefix-closed set is not enough — the suffixes are factors too). `targets[i]` is
the id in `words` of the plan's word `i` (`0` for a closure word the word set does not hold;
such a word is never a prefix `R` reads, so it is carried and never scattered).
"""
function _deep_signature_plan(R::StochasticReducedDynamics, words::WordSet)
    needed = Set{Word}((empty_word(),))
    coefficients = R.poly.coefficients
    for word_id in axes(coefficients, 3)
        word_id == EMPTY_WORD_ID && continue
        any(!iszero, view(coefficients, :, :, word_id)) || continue
        prefix_id, _ = differentiate(words, word_id)
        letters = words.words[prefix_id].letters
        r = length(letters)
        for first in 1:r, last in first:r

            push!(needed, Word(letters[first:last]))
        end
    end
    closure = WordSet(collect(needed); noise_count = words.noise_count,
        letter_weights = words.letter_weights)
    targets = Int[something(find_in_set(words, w), 0) for w in closure.words]
    return SignaturePlan(closure), targets
end

function _propagate_deep_trajectory!(
        trajectory::AbstractMatrix,
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache
)
    words = cache.plan.word_set
    n_steps = size(increments, 2)
    nvar = size(R.poly.coefficients, 1)
    channels = words.noise_count + 1
    plan, targets = _deep_signature_plan(R, words)
    closure = plan.word_set

    T = eltype(cache)
    current = cache.signature            # the word set's signature, read by `R`
    increment = cache.increment
    fields = cache.fields
    predictor = cache.stage
    slope = cache.slope
    window = Vector{T}(undef, length(closure))        # the closure's signature …
    next_window = Vector{T}(undef, length(closure))   # … its Chen double buffer
    segment = Vector{T}(undef, length(closure))       # … and the step's straight segment

    state = Vector{T}(undef, nvar)
    copyto!(state, z0)
    unit_signature!(current, words)
    unit_signature!(window, closure)
    @views trajectory[:, 1] .= state

    for step in 1:n_steps
        dt = _load_increment!(increment, increments, step, channels)

        # Predictor, against `J_k`.
        _heun_predictor!(predictor, R, state, current, increment, cache, dt)

        # Chen update of the closure only, then scattered into the word set's vector.
        straight_segment_signature!(segment, increment, plan)
        chen_concatenate!(next_window, window, segment, plan)
        window, next_window = next_window, window
        @inbounds for i in eachindex(targets)
            target = targets[i]
            target == 0 || (current[target] = window[i])
        end

        # Corrector, against `J_{k+1}`.
        _heun_corrector!(state, R, predictor, current, increment, cache, dt)

        @views trajectory[:, step + 1] .= state
    end
    return trajectory
end

"""
    integrate_reduced(R, z0, increments, cache) -> (trajectory, signatures)

Allocating form of [`integrate_reduced!`](@ref).
"""
function integrate_reduced(
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache
)
    T = eltype(cache)
    nvar = size(R.poly.coefficients, 1)
    n_steps = size(increments, 2)
    trajectory = Matrix{T}(undef, nvar, n_steps + 1)
    signatures = Matrix{T}(undef, length(cache.plan.word_set), n_steps + 1)
    return integrate_reduced!(trajectory, signatures, R, z0, increments, cache)
end
