# =============================================================================
# One step of the resummed coefficient equation
# =============================================================================
#
# The step map, as against `Propagate.jl`'s driving it along a path.
#
# Over one step the driving increments are constants, so what the whole coefficient array
# satisfies is the affine system
#
#     dX/ds = K X + q(s),    K = sum_l K_l dZ^l,    q = sum_l q_l dZ^l,
#
# in which `K` is genuinely constant -- it is built from the model and from `R`, neither
# of which moves -- while `q` is not: it reads the resummed processes of strictly lower
# degree, and those are being advanced by this same step.
#
# # `K` exactly, `q` on the trapezoid
#
# With `q` held fixed the flow of the affine system over unit time is
#
#     X + sum_{k >= 1} (1/k!) K^{k-1} (K X + q),
#
# and truncating that at `level` is a pure approximation of the exponential, converging
# factorially in `level` at fixed `dt`. That is the `K` half and it is exact in the step.
#
# The `q` half cannot be frozen at the interval's start. `q` multiplies a *Brownian*
# increment and `q` itself fluctuates by `O(sqrt(dt))` across the interval, so a
# left-endpoint reading commits an `O(dt)` error per step with a sign the noise does not
# average away: the scheme converges, cleanly and to the **Ito** solution of the resummed
# hierarchy. That is the same defect an Euler-Maruyama step would introduce one level
# down, and it is measurable rather than theoretical -- before this correction the
# coefficient propagator disagreed with the contraction evaluator by 3% on a quadratic
# model, unchanged across a 64-fold refinement of `dt` and unchanged by deepening the word
# truncation, growing as `sigma^2` and absent at the degrees where `q` is identically
# zero.
#
# So the step is a predictor-corrector in `q` alone:
#
#   1. `q0` from the state at the interval's start,
#   2. a full predictor step against `q0`,
#   3. `q1` from the predicted endpoint,
#   4. the real step against `(q0 + q1) / 2`.
#
# Reading `q` at both ends and averaging is the trapezoidal reading that makes this
# Stratonovich, exactly as `integrate_reduced!`'s Heun stage does for the reduced state.
# `K` is not averaged: it is constant, and the exponential already treats it exactly.
#
# The residual approximation is then the ordinary one -- `q` linear across the step
# against an `exp(K(dt - s))` weight -- which is `O(dt^2)` locally and is what puts the
# `dt` floor under an `L` sweep.
#
# Evaluated by Horner throughout: term `k` is `K` applied to term `k-1` over `k`, so `K`
# is applied `level` times per stage and `K^k` never exists. That is what keeps the step
# matrix-free.

# Both loops below walk the channels by *recursing over the diffusion tuple* rather than
# by indexing it with a loop variable. `model.diffusions` and `ops.noise_terms` are
# heterogeneous tuples -- two channels with different field shapes have different types --
# so `diffusions[letter]` at a runtime `letter` is a dynamic lookup whose result has to be
# boxed. On a path run `level` times per stage and twice per step that is a measurable
# per-step allocation (the retired allocation gates measured it at zero).

"""
    apply_operator!(out, ops, coefficients, increment, cache) -> out

Apply `K = Σ_ℓ ΔZ^ℓ K_ℓ` to the whole coefficient array.

`increment` is one driving column, `increment[1]` the `dt` entry and `increment[ℓ+1]`
Brownian letter `ℓ` — the same layout `integrate_reduced!` reads its increment matrix in.
`out` must not alias `coefficients`.
"""
function apply_operator!(
        out::AbstractArray{<:Number, 3},
        ops::CoefficientOperators,
        coefficients::AbstractArray{<:Number, 3},
        increment::AbstractVector,
        cache
)
    fill!(out, zero(eltype(out)))
    _accumulate_channel!(
        out, ops, 0, nothing, coefficients, increment, cache)
    return _accumulate_noise_channels!(
        out, ops, 1, ops.model.diffusions, coefficients, increment, cache)
end

@inline function _accumulate_noise_channels!(
        out, ops::CoefficientOperators, letter::Int, ::Tuple{},
        coefficients, increment, cache
)
    return out
end

@inline function _accumulate_noise_channels!(
        out, ops::CoefficientOperators, letter::Int,
        fields::Tuple{Field, Vararg}, coefficients, increment, cache
) where {Field}
    _accumulate_channel!(
        out, ops, letter, first(fields), coefficients, increment, cache)
    return _accumulate_noise_channels!(
        out, ops, letter + 1, Base.tail(fields), coefficients, increment, cache)
end

@inline function _accumulate_channel!(
        out, ops::CoefficientOperators, letter::Int, field,
        coefficients, increment, cache
)
    scale = @inbounds increment[letter + 1]
    iszero(scale) && return out
    channel = cache.channel
    @inbounds for monomial_id in 1:(ops.n_monomials)
        apply_channel!(
            channel, ops, monomial_id, letter, field, coefficients, cache)
        @views out[:, :, monomial_id] .+= scale .* channel
    end
    return out
end

"""
    assemble_step_forcing!(forcing, ops, coefficients, increment, cache) -> forcing

Sum every channel's forcing against its increment, `q = Σ_ℓ ΔZ^ℓ q_ℓ`, evaluated at one
state of the coefficient array.
"""
function assemble_step_forcing!(
        forcing::AbstractArray{<:Number, 3},
        ops::CoefficientOperators,
        coefficients::AbstractArray{<:Number, 3},
        increment::AbstractVector,
        cache
)
    fill!(forcing, zero(eltype(forcing)))
    _accumulate_channel_forcing!(
        forcing, ops, 0, nothing, ops.drift_terms, coefficients, increment, cache)
    return _accumulate_noise_forcings!(
        forcing, ops, 1, ops.model.diffusions, ops.noise_terms,
        coefficients, increment, cache)
end

@inline function _accumulate_noise_forcings!(
        forcing, ops::CoefficientOperators, letter::Int, ::Tuple{}, ::Tuple{},
        coefficients, increment, cache
)
    return forcing
end

@inline function _accumulate_noise_forcings!(
        forcing, ops::CoefficientOperators, letter::Int,
        fields::Tuple{Field, Vararg}, term_caches::Tuple{Terms, Vararg},
        coefficients, increment, cache
) where {Field, Terms}
    _accumulate_channel_forcing!(
        forcing, ops, letter, first(fields), first(term_caches),
        coefficients, increment, cache)
    return _accumulate_noise_forcings!(
        forcing, ops, letter + 1, Base.tail(fields), Base.tail(term_caches),
        coefficients, increment, cache)
end

@inline function _accumulate_channel_forcing!(
        forcing, ops::CoefficientOperators, letter::Int, field,
        term_caches::Tuple, coefficients, increment, cache
)
    scale = @inbounds increment[letter + 1]
    iszero(scale) && return forcing
    assemble_forcing!(
        cache.letter_forcing, ops, letter, field, term_caches,
        coefficients, cache)
    forcing .+= scale .* cache.letter_forcing
    return forcing
end

@doc raw"""
    _affine_increment!(ops, state, forcing, increment, level, cache) -> cache.accumulator

The displacement `\sum_{k=1}^{L} \frac{1}{k!} K^{k-1}(K X + q)` of the affine system, for
a `forcing` held constant across the step.

Returned rather than applied, so the caller decides whether it lands on a predictor buffer
or on the state itself. `state` is only read.
"""
function _affine_increment!(
        ops::CoefficientOperators,
        state::AbstractArray{<:Number, 3},
        forcing::AbstractArray{<:Number, 3},
        increment::AbstractVector,
        level::Int,
        cache
)
    value = cache.value
    apply_operator!(value, ops, state, increment, cache)
    value .+= forcing
    accumulator = cache.accumulator
    copyto!(accumulator, value)

    scratch = cache.scratch
    for k in 2:level
        apply_operator!(scratch, ops, value, increment, cache)
        value .= scratch ./ k
        accumulator .+= value
    end
    return accumulator
end

@doc raw"""
    _coefficient_step!(coefficients, ops, increment, level, cache) -> coefficients

Advance the whole coefficient array across one step, in place.

```math
\hat W^{+} = \hat W + \sum_{k=1}^{L} \frac{1}{k!} K^{k-1}
             \Bigl(K \hat W + \tfrac{1}{2}(q^{0} + q^{1})\Bigr)
```

with `q⁰` assembled at the interval's start and `q¹` at the endpoint of a predictor step
taken against `q⁰`. See this file's header for why the average is not optional.

`level` is `L` and must be at least 1. Two applications of the truncated exponential per
step, one for each stage.

Allocation-free once `cache` is built.
"""
function _coefficient_step!(
        coefficients::AbstractArray{<:Number, 3},
        ops::CoefficientOperators,
        increment::AbstractVector,
        level::Int,
        cache
)
    level >= 1 || throw(ArgumentError(
        "`level` truncates the exponential of the step operator and must be at " *
        "least 1; got $level."))

    forcing = assemble_step_forcing!(
        cache.forcing, ops, coefficients, increment, cache)
    predictor = cache.predictor
    predictor .= coefficients .+
                 _affine_increment!(
        ops, coefficients, forcing, increment, level, cache)

    # The corrector reads `q` at the predicted endpoint and averages. `cache.forcing`
    # still holds `q⁰`, so the average lands in place and no third forcing buffer is
    # needed; `predicted_forcing` exists only because `assemble_step_forcing!` fills its
    # destination from zero.
    assemble_step_forcing!(
        cache.predicted_forcing, ops, predictor, increment, cache)
    forcing .= (forcing .+ cache.predicted_forcing) ./ 2

    coefficients .+= _affine_increment!(
        ops, coefficients, forcing, increment, level, cache)
    return coefficients
end
