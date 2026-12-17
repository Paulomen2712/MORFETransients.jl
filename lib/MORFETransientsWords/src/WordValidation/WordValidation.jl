"""
Module `WordValidation` -- the measurements taken of a solved stochastic
parametrisation.

The deterministic counterpart in MORFE asks whether `(W, R)` satisfy
`∂W/∂z · R(z) = F(W(z))`. This module asks the same question of the stochastic
solver, with a word axis added — and it is no longer the only question it asks,
which is why the name is plural.

**The name is `Metrics` rather than `InvarianceError` for two independent
reasons.** The narrow one: MORFE's deterministic validation module already carries
`InvarianceError`, and the generated documentation derives its heading anchor from
the module label alone, so two modules sharing a label silently lose one heading.
The broad one: the module holds more than a residual — the channel-wise residual,
the per-channel norms, the sampler and the ensemble metrics (the figure metrics live in
`examples/common/FigureMetrics.jl`; the controls and the convergence fits in `ExperimentControls`). `Error` narrows it to one of its several jobs, and the plural is what
makes it obvious that a new measurement belongs here rather than in an example.

This is the only correctness signal on the stochastic side that does not go through
the Python generators.

## File layout

| File | Contents |
|:-----|:---------|
| `WordValidation.jl` | this file: the residual at one `(z, J)` |
| `ResidualSampling.jl` | the sampling laws of `(z, path)` and `ResidualScales` |
| `InvarianceErrorNorms.jl` | the residual's norms over a sampled cloud, with the master-pair projection |

The experiment controls (the ablations of a chart, the cloud ladders, the sweep readings and the convergence-rate fits)
are the module `ExperimentControls`, after this one.

The split is the point rather than a size measure: the residual takes `signatures` as
an argument, so nothing in this file knows or cares where they came from, and the
sampler is free to be the only thing that draws a path.

## The equation

The model is `B dU = F₀(U) dt + Σ_ℓ F_ℓ(U) ∘ dB^ℓ`, and the parametrisation
carries two arguments rather than one:

    U = W(z, J),        dz = R₀(z, J) dt + Σ_ℓ R_ℓ(z, J) ∘ dB^ℓ

where `J` is the vector of iterated Stratonovich integrals. `W` is a
polynomial in `z` and **linear** in `J`, so Stratonovich's ordinary chain rule
gives

    dW = Σ_i ∂_{z_i}W ∘ dz_i + Σ_I ∂_{J_I}W ∘ dJ_I

and `dJ_{M·ℓ} = J_M ∘ dB^ℓ`, with letter `0` meaning `dt`. Matching the `dt`
channel and each `dB^ℓ` channel separately turns the single SDE identity into
`noise_count + 1` algebraic ones, and **that** is what is checked here: for
every channel `ℓ ∈ 0:m`,

    B · ( ∂_z W(z,J) · R_ℓ(z,J) + Wfield_ℓ(z,J) )  −  F_ℓ(W(z,J))  =  0

with

    Wfield_ℓ(z,J) = Σ_{I = M·ℓ} W_{·,I}(z) · J_M

— the same "a coefficient stored at `M·ℓ` multiplies `J_M` and lands on
channel `ℓ`" rule that `StochasticReducedDynamics`' own field evaluator
applies to `R`. The two terms are that one operator applied to `W` and to `R`.

## Why the signatures must be real ones

`J` is **not** sampled freely. The solver re-expands products of signatures
through the shuffle product (`ShufflePlan`), so the identity above holds in
the shuffle algebra — on the values a genuine path produces — and not for an
arbitrary vector indexed by words. Feeding independent random `J` would
report a large residual for correct coefficients. So the sampler draws a path
and calls `iterated_stratonovich_integrals`.

## What the number means

`W` and `R` are truncated, in polynomial degree and in word degree, so the
residual is not expected to vanish: it is `O(ε^k)` in the sampling amplitude,
where `k` is one past the highest order the truncation resolves. That is the
same contract the deterministic `invariance_error_convergence` has, and it is
why `stochastic_invariance_error_convergence` reports a **rate** rather than a
tolerance. A coefficient that is wrong at order `d` shows up as a rate that
stalls at `d`, which localises the defect as well as detecting it.

Two things the rate is measured against. The sampler drives every channel at
the grading `W`'s word set was built with, so the rate is the truncation order
under *that* grading rather than under the Wiener one alone; and a ladder point
that has fallen to `eps` times the coefficient scale is dropped before the fit,
because a floored point stops falling with the amplitude and would flatten the
slope into a false report of a defect.

What the rate cannot see is the stochastic-calculus convention. The identity
above is the Stratonovich one and the model's `F_ℓ` are read as Stratonovich
diffusion coefficients; an Itô model passed without its
`(1/2) Σ_ℓ (∂F_ℓ/∂U) F_ℓ` drift correction is solved consistently and checked
against itself, so it converges at full rate while parametrising the wrong
manifold.
"""
module WordValidation

using LinearAlgebra: norm
using Random: AbstractRNG, default_rng
import Random

using MORFE.Multiindices: MultiindexSet

using ..Words: WordSet
using ..StratonovichPolynomials: iterated_stratonovich_integrals,
                                 SignaturePlan, ChenCache
# The two accessors whose generic functions `StratonovichPolynomials` owns — `StochasticParametrisation`'s
# methods for them are attached over in `StochasticParametrisationMethod`.
import ..StratonovichPolynomials
using ..StratonovichPolynomials: word_set, coefficients, fill_monomials!
using ..StochasticModel:
                         StochasticFullOrderModel,
                         deterministic_model, load_count, max_degree,
                         evaluate_load_force_terms!,
                         stochastic_A!, stochastic_B!, add_force_to_deterministic_rhs!
using ..WordParametrisationMethod:
                   StochasticParametrisation,
                   StochasticReducedDynamics, master_modes
import ..WordParametrisationMethod
import ..StochasticModel

export stochastic_invariance_error_residual,
       stochastic_invariance_error_norms,
       ResidualScales,
       nan_median

# ---------------------------------------------------------------------------
# Monomial values and directional derivatives
# ---------------------------------------------------------------------------

# `m_γ(z)` for every γ in the set — **the evaluators' own monomial values**, from the power
# cache. A private factor-by-factor product here differed from `fill_monomials!`
# by 8.6e-16 elementwise and by 286× that on the residual, which is a cancellation.
function _monomial_values(W::StochasticParametrisation, z::AbstractVector)
    T = promote_type(eltype(W.poly.coefficients), eltype(z))
    cache = StratonovichPolynomials.PolynomialCache(T, W.poly)
    return copy(fill_monomials!(cache.monomials, cache.powers, W.poly.multiindex_set, z))
end

# `Σ_i v_i ∂_i m_γ(z)` for every γ — the directional derivative of each
# monomial along `v`. Contracting `W` against this instead of against the
# monomial values is exactly `∂_z W(z, J) · v`, because `W` is linear in its
# coefficients and the word axis is untouched by `∂_z`.
function _monomial_directional_derivatives(
        mset::MultiindexSet{NVAR},
        z::AbstractVector,
        v::AbstractVector
) where {NVAR}
    T = promote_type(eltype(z), eltype(v))
    derivatives = zeros(T, length(mset))
    @inbounds for (index, exponent) in enumerate(mset.exponents)
        for variable in 1:NVAR
            power = exponent[variable]
            power == 0 && continue
            iszero(v[variable]) && continue
            term = T(power) * v[variable]
            for other in 1:NVAR
                repeats = other == variable ? power - 1 : exponent[other]
                for _ in 1:repeats
                    term *= z[other]
                end
            end
            derivatives[index] += term
        end
    end
    return derivatives
end

# ---------------------------------------------------------------------------
# Contractions of the (FOM, ORD, monomial, word) coefficient array
# ---------------------------------------------------------------------------
#
# Both go through `StratonovichPolynomials`' kernels — the ONE implementation each of the
# word contraction and of the complete-word fields. `_contract_words!` is
# `W(z, J)` for monomial weights and `∂_z W · v` for directional-derivative weights;
# `_word_fields!` is `Wfield_ℓ(z, J) = Σ_{I = M·ℓ} W_{·,I}(z) J_M` per channel.
function _contract_words!(result::AbstractMatrix, W::StochasticParametrisation, weights, signatures)
    StratonovichPolynomials.contract_words!(result, W.poly, weights, signatures)
end

function _word_fields!(result::AbstractArray{<:Any, 3}, W::StochasticParametrisation, monomials, signatures)
    StratonovichPolynomials.word_fields!(result, W.poly, monomials, signatures)
end

# ---------------------------------------------------------------------------
# The residual at one (z, J)
# ---------------------------------------------------------------------------

"""
    stochastic_invariance_error_residual(model, W, R, z, signatures; scales = nothing)
        → (FOM, ORD, noise_count + 1) array

The invariance-equation residual at one point, one column per Stratonovich
channel: column 1 is the `dt` channel and column `ℓ + 1` is `dB^ℓ`.

`signatures` must be genuine iterated integrals of some path -- see the note at
the head of this section on why an arbitrary vector will not do. Use
[`stochastic_invariance_error_norms`](@ref) unless you want the residual
resolved by channel and by companion row.

# `scales` — the denominator of the backward error

Pass a `Vector{Float64}` of length `load_count(model) + 1` and it is filled
with `max(‖LHS‖, ‖RHS‖)` for each channel: the size of the largest thing the
equation asserts cancels. `‖E‖ / scale` is then a dimensionless backward error
with the one threshold everybody has, `eps`, and it is what makes channels
carrying different units comparable to each other.

**The scale is not stored or returned by default.** A caller that does not ask
pays nothing, and the residual arithmetic below is untouched either way — every
absolute number a caller already gets must come back bit-for-bit.
"""
function stochastic_invariance_error_residual(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation{ORD, NVAR},
        R::StochasticReducedDynamics,
        z::AbstractVector,
        signatures::AbstractVector;
        scales::Union{Nothing, AbstractVector{Float64}} = nothing
) where {ORD, NVAR}
    base = deterministic_model(model)
    channels = load_count(model) + 1
    dimension = size(W.poly.coefficients, 1)
    T = promote_type(
        eltype(W.poly.coefficients), eltype(z), eltype(signatures))

    if scales !== nothing && length(scales) != channels
        throw(ArgumentError(
            "`scales` must have one entry per Stratonovich channel: expected " *
            "$(channels), got $(length(scales))."))
    end

    residual = zeros(T, dimension, ORD, channels)
    state = zeros(T, dimension, ORD)
    transported = zeros(T, dimension, ORD)
    left = zeros(T, dimension, ORD)
    right = zeros(T, dimension, ORD)
    force = zeros(T, dimension)
    word_fields = zeros(T, dimension, ORD, channels)

    mset = W.poly.multiindex_set
    monomials = _monomial_values(W, z)
    _contract_words!(state, W, monomials, signatures)
    _word_fields!(word_fields, W, monomials, signatures)

    reduced_fields = WordParametrisationMethod.evaluate_with_signatures(
        R, z, signatures)

    state_vectors = ntuple(k -> view(state, :, k), Val(ORD))
    external = NVAR > size(R)::Int ? z[(size(R)::Int + 1):NVAR] : nothing
    highest_degree = max_degree(model)

    for channel in 1:channels
        # Left-hand side: B · ( ∂_z W · R_ℓ  +  Wfield_ℓ ).
        direction = @view reduced_fields[:, channel]
        derivatives = _monomial_directional_derivatives(mset, z, direction)
        _contract_words!(transported, W, derivatives, signatures)
        @views left .= transported .+ word_fields[:, :, channel]
        stochastic_B!(right, left, base)
        @views residual[:, :, channel] .= right[:, :]

        # The LHS norm, taken before anything is subtracted from it. Two `norm`
        # calls per channel per sample, and no extra assembly: both sides are
        # already built separately, so the scale is there for the taking.
        left_scale = scales === nothing ? 0.0 :
                     Float64(norm(@view residual[:, :, channel]))

        # Right-hand side. The drift channel carries the whole companion
        # operator; a noise channel carries only its own field, and only in the
        # highest-derivative equation -- the companion rows `dU_k = U_{k+1} dt`
        # have no noise, so their residual there is a genuine assertion that
        # the two left-hand terms cancel.
        fill!(right, zero(T))
        if channel == 1
            stochastic_A!(right, state, base)
            fill!(force, zero(T))
            for degree in 1:highest_degree
                StochasticModel.evaluate_nonlinear_terms!(
                    force, model, degree, state_vectors, external)
            end
            add_force_to_deterministic_rhs!(right, force, base)
        else
            fill!(force, zero(T))
            for degree in 1:highest_degree
                evaluate_load_force_terms!(
                    force, model, channel - 1, degree,
                    state_vectors, external)
            end
            add_force_to_deterministic_rhs!(right, force, base)
        end

        # The RHS norm, taken before the subtraction destroys it.
        #
        # `max` rather than a sum: the backward error asks how large the residual
        # is against the largest term the equation claims cancels, and a sum would
        # let two nearly-equal terms halve the reported error for free.
        if scales !== nothing
            scales[channel] = max(left_scale, Float64(norm(right)))
        end

        @views residual[:, :, channel] .-= right[:, :]
    end
    return residual
end

include("ResidualSampling.jl")
include("InvarianceErrorNorms.jl")

# Linear interpolation between order statistics, on an already-sorted vector. Written
# here rather than taken from Statistics so that the module's only dependency stays
# LinearAlgebra and the definition is visible beside the rule it serves.
function _quantile(sorted::Vector{Float64}, probability::Float64)
    n = length(sorted)
    n == 1 && return sorted[1]
    position = 1 + probability * (n - 1)
    lower = floor(Int, position)
    upper = ceil(Int, position)
    lower == upper && return sorted[lower]
    weight = position - lower
    return (1 - weight) * sorted[lower] + weight * sorted[upper]
end


end # module
