# The physical states from the reduced path: from a stored signature history
# (`reconstruct_trajectory!`) or streamed beside the step (`stream_trajectory!`), on all rows or some.

@doc raw"""
    reconstruct_trajectory!(states, W, trajectory, signatures, cache) -> states

Rebuild the physical states `U = W(z, J)` from a reduced path and its signature history.

`states` is `(n_fom, ORD, n_steps + 1)`, matching the model's `(dimension, order)` block
shape at each sample. `trajectory` and `signatures` are what
[`integrate_reduced!`](@ref) returned, and must be that pair: reconstructing against a
signature history accumulated separately is how a reconstruction comes to read a signature
the reduced path never saw.

# The base-reproduction property

At the start the signature is the unit signature, so every word above the empty one drops out
and `W(z, J) = Σ_α W_{α,∅} z^α` — the *deterministic* parametrisation evaluated at the reduced
state: a checkable identity at the first sample.
"""
function reconstruct_trajectory!(
        states::AbstractArray{<:Number, 3},
        W::StochasticParametrisation,
        trajectory::AbstractMatrix,
        signatures::AbstractMatrix,
        cache::IntegrationCache
)
    n_samples = size(trajectory, 2)
    block = coeff_shape(W.poly)
    size(states) == (block..., n_samples) || throw(DimensionMismatch(
        "`states` is $(size(states)); expected $((block..., n_samples))."))
    size(signatures, 2) == n_samples || throw(DimensionMismatch(
        "`signatures` has $(size(signatures, 2)) columns and `trajectory` has " *
        "$n_samples; they must be the pair one propagation produced."))
    size(signatures, 1) == length(cache.plan.word_set) || throw(DimensionMismatch(
        "`signatures` has $(size(signatures, 1)) rows; the word set has " *
        "$(length(cache.plan.word_set))."))

    for sample in 1:n_samples
        evaluate_with_signatures!(
            cache.state, W.poly,
            view(trajectory, :, sample), view(signatures, :, sample),
            cache.state_cache)
        @views states[:, :, sample] .= cache.state
    end
    return states
end

"""
    reconstruct_trajectory(W, trajectory, signatures, cache) -> states

Allocating form of [`reconstruct_trajectory!`](@ref).
"""
function reconstruct_trajectory(
        W::StochasticParametrisation,
        trajectory::AbstractMatrix,
        signatures::AbstractMatrix,
        cache::IntegrationCache
)
    states = Array{eltype(cache), 3}(
        undef, coeff_shape(W.poly)..., size(trajectory, 2))
    return reconstruct_trajectory!(states, W, trajectory, signatures, cache)
end

@doc raw"""
    stream_trajectory!(states, W, R, z0, increments, cache; every = 1, rows = nothing, gc_every = 0) -> states
    stream_trajectory(W, R, z0, increments, cache; every = 1, kwargs...) -> (; states, steps)

The physical states `U = W(z, J)` along the reduced path, **without the signature history**:
[`integrate_reduced!`](@ref)'s step, call for call (the field, the linear drift taken out, the
exponential Heun predictor, the Chen update, the corrector), keeping only the current signature,
and [`reconstruct_trajectory!`](@ref)'s evaluation on every `every`-th sample — columns
`steps = 1:every:(n_steps + 1)` of the full evaluator's output, to the bit.

Memory: two signature vectors and `states`, against [`integrate_reduced`](@ref)'s
`n_words × (n_steps + 1)` history.

Output-only: `rows` (default `nothing`, every physical row) reconstructs only those rows of `W` — a
sensor set, a tip — and `states` is then `(length(rows), ORD, n_samples)`, indexed by position in
`rows`; the reduced path does not see it. On the declared rows the numbers are the full-state
run's. With `every` it is the output-only evaluator: the cost of a step is then the reduced field,
and the chart is evaluated on the declared rows at the declared samples only. Without the history a long run of a large word
set in `Complex{BigFloat}` fits in memory. Any number type the cache is built in works
(`IntegrationCache(Complex{BigFloat}, W, R)` with the chart converted to it); `gc_every > 0`
collects garbage every that many steps (a non-isbits type allocates on every operation).
"""
function stream_trajectory!(
        states::AbstractArray{<:Any, 3},
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache;
        every::Integer = 1,
        rows::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        gc_every::Integer = 0
)
    words = cache.plan.word_set
    n_steps = size(increments, 2)
    nvar = size(R.poly.coefficients, 1)
    channels = words.noise_count + 1
    every >= 1 || throw(ArgumentError("`every` must be at least 1; got $every."))
    n_samples = length(1:every:(n_steps + 1))
    W_out = rows === nothing ? W : _restrict_rows(W, rows)
    size(states) == (coeff_shape(W_out.poly)..., n_samples) || throw(DimensionMismatch(
        "`states` is $(size(states)); expected $((coeff_shape(W_out.poly)..., n_samples))."))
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
    increment = cache.increment
    fields = cache.fields
    predictor = cache.stage
    slope = cache.slope
    state = Vector{T}(undef, nvar)
    copyto!(state, z0)
    unit_signature!(current, words)
    column = 1
    out_block = rows === nothing ? cache.state :
                Matrix{T}(undef, coeff_shape(W_out.poly)...)
    # a function, not a closure over `current` and `column` (both reassigned, so a closure boxed them: code review #8)
    _record_state!(states, out_block, W_out.poly, state, current, cache.state_cache, column)
    column += 1

    for step in 1:n_steps
        dt = _load_increment!(increment, increments, step, channels)
        _heun_predictor!(predictor, R, state, current, increment, cache, dt)

        straight_segment_signature!(cache.local_signature, increment, cache.plan)
        chen_concatenate!(next, current, cache.local_signature, cache.plan)
        current, next = next, current

        _heun_corrector!(state, R, predictor, current, increment, cache, dt)

        if step % every == 0
            _record_state!(
                states, out_block, W_out.poly, state, current, cache.state_cache, column)
            column += 1
        end
        gc_every > 0 && step % gc_every == 0 && GC.gc(false)
    end
    current === cache.signature || copyto!(cache.signature, current)
    return states
end

# one recorded sample of `stream_trajectory!`: the chart at (state, signature) into column `column` of `states`
function _record_state!(states, out_block, poly, state, signature, state_cache, column)
    evaluate_with_signatures!(out_block, poly, state, signature, state_cache)
    @views states[:, :, column] .= out_block
    return nothing
end

"""
    stream_trajectory(W, R, z0, increments, cache; every = 1, rows = nothing, kwargs...) -> (; states, steps)

[`stream_trajectory!`](@ref) into a new array: the reduced model `(W, R)` stepped from `z0` along `increments` (row 1 the time
steps), keeping only the current signature, the chart evaluated every `every`-th sample; `states` has the chart's coefficient
shape plus the sample axis, `steps` the sample indices `1:every:(n_steps + 1)`. Same keywords as the in-place form.
"""
function stream_trajectory(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        z0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::IntegrationCache;
        every::Integer = 1,
        rows::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        kwargs...
)
    steps = 1:every:(size(increments, 2) + 1)
    shape = rows === nothing ? coeff_shape(W.poly) : (length(rows), coeff_shape(W.poly)[2])
    states = Array{eltype(cache), 3}(undef, shape..., length(steps))
    stream_trajectory!(states, W, R, z0, increments, cache; every, rows, kwargs...)
    return (; states, steps = collect(steps))
end

# The chart on a subset of its physical rows (the same polynomial structure, so the cache's
# polynomial workspace serves it unchanged); the band is dropped. The one implementation:
# `ExperimentControls.restrict_rows` and the `Windowed` evaluator's `rows` call it.
function _restrict_rows(W::StochasticParametrisation, rows)
    kept = collect(Int, rows)
    n = size(W.poly.coefficients, 1)
    all(r -> 1 <= r <= n, kept) ||
        throw(ArgumentError("`rows` must lie in 1:$n; got $kept."))
    return StochasticParametrisation(
        DenseStratonovichPolynomial(W.poly.coefficients[kept, :, :, :],
            W.poly.multiindex_set, word_set(W.poly)),
        W.external_system_size)
end
