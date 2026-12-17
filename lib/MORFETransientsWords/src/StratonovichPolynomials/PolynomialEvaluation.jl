# ---------------------------------------------------------------------------
# Evaluating a stochastic polynomial at a point
# ---------------------------------------------------------------------------
#
# How to evaluate one, as against `StratonovichPolynomials.jl`'s what a stochastic
# polynomial is. Given reduced coordinates `z` and a vector of signatures `J`, contract
# the two graded axes away: the monomial axis against the powers of `z`, the word axis
# against `J`.
#
# The signatures are an argument, never computed here. `Signatures.jl` owns the Chen
# recurrence that produces them, and keeping the dependency one-way is what lets a
# caller evaluate against sampled, stored or analytically known signatures alike.
#
# `PolynomialCache` holds the monomial and power buffers this contraction needs. It is
# named for what it is for rather than for being a cache, which is why it lives here
# and not beside `ChenCache`: the two share no consumer and neither sizes the other.

"""
    fill_monomials!(monomials, powers, mset, vals) -> monomials

Caller-owned-buffer variant of the monomial evaluation loop. Both buffers are
supplied by the caller and overwritten:

- `monomials` — length `length(mset)`; filled with the value of each monomial of
  `mset` at `vals`. Its `eltype` fixes the arithmetic type.
- `powers` — indexable by variable; `powers[j]` must be long enough to index the
  largest exponent of variable `j` in `mset`, i.e. `max_exponent_j + 1`. Each
  column is overwritten with `vals[j]^e` for `e = 0 … length(powers[j]) - 1`.
  The per-variable maximum is read off the buffer the caller sized, so this
  kernel needs no max-exponent metadata of its own.

`powers` is deliberately left **unannotated** so that both call sites specialise:
evaluation here passes the preallocated `Vector{Vector}` held by a
`PolynomialCache`, while the stochastic assembly passes its own per-degree
buffers. Callers on a hot path own their buffers and call this kernel directly.
"""
@inline function fill_monomials!(
        monomials,
        powers,
        mset::MultiindexSet{NVAR},
        vals::AbstractVector{<:Number}
) where {NVAR}
    Tv = eltype(monomials)
    @inbounds for j in 1:NVAR
        column = powers[j]
        column[1] = one(Tv)
        v = Tv(vals[j])
        for e in 2:length(column)
            column[e] = column[e - 1] * v
        end
    end

    exps = mset.exponents
    @inbounds for i in eachindex(monomials)
        exp = exps[i]
        value = one(Tv)
        for j in 1:NVAR
            value *= powers[j][exp[j] + 1]
        end
        monomials[i] = value
    end
    return monomials
end

"""Reusable monomial and power workspace for polynomial evaluation."""
struct PolynomialCache{T <: Number}
    monomials::Vector{T}
    powers::Vector{Vector{T}}
end

Base.eltype(::PolynomialCache{T}) where {T} = T

function PolynomialCache(
        ::Type{T},
        p::DenseStratonovichPolynomial
) where {T <: Number}
    monomials = Vector{T}(undef, nmonomials(p))
    max_exponents = p.max_exponents
    powers = Vector{Vector{T}}(undef, length(max_exponents))
    @inbounds for variable in eachindex(max_exponents)
        powers[variable] = Vector{T}(undef, max_exponents[variable] + 1)
    end
    return PolynomialCache{T}(monomials, powers)
end

function _validate_signature_evaluation(
        p::DenseStratonovichPolynomial{T, NVAR},
        vals,
        signatures,
        cache::PolynomialCache
) where {T, NVAR}
    length(vals) == NVAR || throw(DimensionMismatch(
        "Expected $NVAR variables, got $(length(vals))."))
    length(signatures) == n_words(p) || throw(DimensionMismatch(
        "Expected $(n_words(p)) signatures, got $(length(signatures))."))
    length(cache.monomials) == nmonomials(p) || throw(DimensionMismatch(
        "Monomial cache has length $(length(cache.monomials)); expected " *
        "$(nmonomials(p))."))
    length(cache.powers) == NVAR || throw(DimensionMismatch(
        "Power cache has $(length(cache.powers)) variables; expected $NVAR."))
    @inbounds for variable in 1:NVAR
        expected_length = p.max_exponents[variable] + 1
        length(cache.powers[variable]) == expected_length ||
            throw(DimensionMismatch(
                "Power cache for variable $variable has length " *
                "$(length(cache.powers[variable])); expected $expected_length."))
    end
    return nothing
end

function _evaluate_scalar_with_signatures(
        p::DenseStratonovichPolynomial{T, NVAR, 2},
        vals::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number},
        cache::PolynomialCache
) where {T, NVAR}
    _validate_signature_evaluation(p, vals, signatures, cache)
    monomials = fill_monomials!(
        cache.monomials, cache.powers, p.multiindex_set, vals)
    Tout = promote_type(T, eltype(vals), eltype(signatures), eltype(cache))
    value = zero(Tout)
    @inbounds for word_id in 1:n_words(p)
        signature = signatures[word_id]
        iszero(signature) && continue
        for monomial_id in eachindex(monomials)
            factor = signature * monomials[monomial_id]
            iszero(factor) && continue
            value += factor * p.coefficients[monomial_id, word_id]
        end
    end
    return value
end

function evaluate_with_signatures!(
        result::Union{Base.RefValue, AbstractArray{<:Number, 0}},
        p::DenseStratonovichPolynomial{T, NVAR, 2},
        vals::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number},
        cache::PolynomialCache
) where {T, NVAR}
    result[] = _evaluate_scalar_with_signatures(
        p, vals, signatures, cache)
    return result
end

function evaluate_with_signatures!(
        result::AbstractArray,
        p::DenseStratonovichPolynomial{T, NVAR, N},
        vals::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number},
        cache::PolynomialCache
) where {T, NVAR, N}
    _validate_signature_evaluation(p, vals, signatures, cache)
    size(result) == coeff_shape(p) || throw(DimensionMismatch(
        "Result has size $(size(result)); expected $(coeff_shape(p))."))
    monomials = fill_monomials!(
        cache.monomials, cache.powers, p.multiindex_set, vals)
    return contract_words!(result, p, monomials, signatures)
end

# ---------------------------------------------------------------------------
# The two contraction kernels — the ONE implementation of each
# ---------------------------------------------------------------------------
#
# Every number that contracts a `(…, monomial, word)` coefficient array against monomial
# weights and signatures goes through one of these two loops: the evaluators above, the
# reduced-field evaluator of `StochasticParametrisationMethod`, and the invariance residual
# of `WordValidation`. Private copies in the residual (`_contract_words!`,
# `_word_fields!`) that summed in the same order but read monomial values built factor by
# factor rather than from the power cache differed by 8.6e-16 elementwise, amplified 286× on
# the residual, which is a cancellation. One loop
# order, one monomial evaluation, so two callers cannot disagree at round-off.

"""
    contract_words!(result, p, weights, signatures) -> result

`result .= Σ_I Σ_γ signatures[I] · weights[γ] · p[…, γ, I]` over every word `I` and monomial
`γ` of `p` — `W(z, J)` itself when `weights` are the monomial values at `z`, and
`∂_z W(z, J) · v` when they are the monomials' directional derivatives along `v`. Word
outer, monomial inner, one `axpy!` per `(γ, I)` on the flattened coefficient block.
"""
function contract_words!(
        result::AbstractArray,
        p::DenseStratonovichPolynomial{T, NVAR, N},
        weights::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number}
) where {T, NVAR, N}
    length(weights) == nmonomials(p) || throw(DimensionMismatch(
        "Expected $(nmonomials(p)) monomial weights, got $(length(weights))."))
    length(signatures) == n_words(p) || throw(DimensionMismatch(
        "Expected $(n_words(p)) signatures, got $(length(signatures))."))
    length(result) == prod(coeff_shape(p)) || throw(DimensionMismatch(
        "Result has $(length(result)) entries; expected $(prod(coeff_shape(p)))."))
    fill!(result, zero(eltype(result)))
    # Views on the arrays as stored, never a `reshape`: a reshaped header is an allocation
    # per call, and the reduced propagator calls this twice per step.
    @inbounds for word_id in 1:n_words(p)
        signature = signatures[word_id]
        iszero(signature) && continue
        for monomial_id in eachindex(weights)
            factor = signature * weights[monomial_id]
            iszero(factor) && continue
            axpy!(factor, _block_view(p.coefficients, monomial_id, word_id), result)
        end
    end
    return result
end

# The `(…, monomial, word)` block of a coefficient array, for the three shapes the package
# stores: scalar polynomials `(monomial, word)`, reduced dynamics `(NVAR, monomial, word)`,
# charts `(FOM, ORD, monomial, word)`.
@inline _block_view(A::AbstractArray{<:Any, 2}, m, w) = @view A[m:m, w]
@inline _block_view(A::AbstractArray{<:Any, 3}, m, w) = @view A[:, m, w]
@inline _block_view(A::AbstractArray{<:Any, 4}, m, w) = @view A[:, :, m, w]
@inline _any_nonzero_word(A::AbstractArray{<:Any, 2}, w) = any(!iszero, @view A[:, w])
@inline _any_nonzero_word(A::AbstractArray{<:Any, 3}, w) = any(!iszero, @view A[:, :, w])
@inline _any_nonzero_word(A::AbstractArray{<:Any, 4}, w) = any(!iszero, @view A[:, :, :, w])
# The channel slice of a word-field result: `(…, channel)` with the block's own shape.
@inline _channel_view(R::AbstractArray{<:Any, 1}, c) = @view R[c:c]
@inline _channel_view(R::AbstractArray{<:Any, 2}, c) = @view R[:, c]
@inline _channel_view(R::AbstractArray{<:Any, 3}, c) = @view R[:, :, c]

"""
    word_fields!(result, p, weights, signatures) -> result

The complete-word fields: for every non-empty word `K = M · ℓ` of `p`, the coefficient at
`K` times the **prefix** signature `J_M` times `weights[γ]`, credited to channel `ℓ + 1` of
`result` (column 1 is the drift channel, `dt`). `result` has the coefficient block's shape
with a trailing channel axis of length `noise_count + 1`. This is `Σ_{I = M·ℓ} W_I(z) J_M`
for a chart and the reduced field `R_ℓ(z, J)` for a reduced dynamics — one loop for both.
"""
function word_fields!(
        result::AbstractArray,
        p::DenseStratonovichPolynomial{T, NVAR, N},
        weights::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number}
) where {T, NVAR, N}
    words = p.word_set
    channels = words.noise_count + 1
    block = prod(coeff_shape(p))
    length(weights) == nmonomials(p) || throw(DimensionMismatch(
        "Expected $(nmonomials(p)) monomial weights, got $(length(weights))."))
    length(signatures) == n_words(p) || throw(DimensionMismatch(
        "Expected $(n_words(p)) signatures, got $(length(signatures))."))
    length(result) == block * channels || throw(DimensionMismatch(
        "Result has $(length(result)) entries; expected $(block) × $(channels) channels."))
    ndims(result) == ndims(p.coefficients) - 1 || throw(DimensionMismatch(
        "Result has $(ndims(result)) dimensions; expected the coefficient block's " *
        "$(ndims(p.coefficients) - 2) plus a channel axis."))
    fill!(result, zero(eltype(result)))
    @inbounds for complete_word_id in eachindex(words)
        isempty(words[complete_word_id]) && continue
        prefix_id, letter = Words.differentiate(words, complete_word_id)
        signature = signatures[prefix_id]
        iszero(signature) && continue
        # The word axis can be sparse (additive fields often stop after level one, while
        # multiplicative fields may populate deeper words), so a zero block is skipped before any `axpy!`; an
        # `axpy!` with a zero coefficient adds exact zeros, so this is an exact change.
        _any_nonzero_word(p.coefficients, complete_word_id) || continue
        # `Int(letter)` before the increment: a letter at `typemax(Letter)` would wrap.
        channel = Int(letter) + 1
        target = _channel_view(result, channel)
        for monomial_id in eachindex(weights)
            factor = signature * weights[monomial_id]
            iszero(factor) && continue
            axpy!(factor, _block_view(p.coefficients, monomial_id, complete_word_id), target)
        end
    end
    return result
end

"""
    evaluate_with_signatures(p, vals, signatures)

Allocate and evaluate `sum_I P_I(vals) signatures[I]`, with signatures aligned
to `p.word_set`. Use `evaluate_with_signatures!` and a `PolynomialCache` to
reuse the monomial workspace.
"""
function evaluate_with_signatures(
        p::DenseStratonovichPolynomial{T, NVAR, 2},
        vals::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number}
) where {T, NVAR}
    Tout = promote_type(T, eltype(vals), eltype(signatures))
    cache = PolynomialCache(Tout, p)
    result = Ref{Tout}()
    evaluate_with_signatures!(result, p, vals, signatures, cache)
    return result[]
end

function evaluate_with_signatures(
        p::DenseStratonovichPolynomial{T, NVAR, N},
        vals::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number}
) where {T, NVAR, N}
    Tout = promote_type(T, eltype(vals), eltype(signatures))
    cache = PolynomialCache(Tout, p)
    result = zeros(Tout, coeff_shape(p)...)
    return evaluate_with_signatures!(
        result, p, vals, signatures, cache)
end

"""
    evaluate(p::DenseStratonovichPolynomial, vals, X)

Evaluate `sum_I P_I(vals) J_I(X)`, where `J_I(X)` is computed from the sampled
piecewise-linear Stratonovich path `X`.
"""
function evaluate(
        p::DenseStratonovichPolynomial,
        vals::AbstractVector{<:Number},
        X::AbstractMatrix{<:Number}
)
    signatures = iterated_stratonovich_integrals(X, p.word_set)
    return evaluate_with_signatures(p, vals, signatures)
end
