# =============================================================================
# Driving the coefficient equation along a path, and reading a state back out
# =============================================================================
#
# The cache, the driver, the reconstruction and the horizon budget -- as against
# `Step.jl`'s what one step is.
#
# The coefficient process is driven by the increments alone. It does not read the reduced
# state, and the reduced state does not read it: `(y, W-hat)` is one state only in the
# sense that both must be advanced along the *same* increment stream. That is why this
# module offers no joint stepper of its own -- `integrate_reduced!` and
# `propagate_coefficients!` over one increment matrix already are the joint run, and a
# third entry point wrapping them would be a place for the two to fall out of step.
#
# Reconstruction is the one place the two meet: `U(t) = sum_gamma W-hat_gamma(t) y(t)^gamma`
# needs a reduced sample per coefficient sample, and the two histories are checked against
# each other for length rather than assumed to match.

"""
    CoefficientPropagationCache(T, ops)
    CoefficientPropagationCache(ops)

Every buffer a run over `n_steps` needs, so that it allocates once rather than per step.

| Field | Shape | Purpose |
|:--|:--|:--|
| `forcing` | `(n_fom, ORD, monomial)` | `q⁰`, then the trapezoidal average |
| `letter_forcing` | same | one channel's `q` before it is scaled and added |
| `predictor` | same | the predictor stage's endpoint |
| `predicted_forcing` | same | `q¹`, assembled at that endpoint |
| `value`, `scratch`, `accumulator` | same | the Horner recurrence's three registers |
| `channel` | `(n_fom, ORD)` | one `apply_channel!` result |
| `force`, `term_force` | `n_fom` | model-coordinate force, and one `f!` call's output |
| `increment` | `channels` | one driving column, converted to `T` |
| `monomials`, `powers` | — | the reconstruction's polynomial workspace |

`value` and `scratch` are separate because `apply_operator!` refuses to alias its input
and output — a `K` applied through the array it is writing would produce plausible wrong
numbers rather than an error.
"""
struct CoefficientPropagationCache{T}
    forcing::Array{T, 3}
    letter_forcing::Array{T, 3}
    predictor::Array{T, 3}
    predicted_forcing::Array{T, 3}
    value::Array{T, 3}
    scratch::Array{T, 3}
    accumulator::Array{T, 3}
    channel::Matrix{T}
    force::Vector{T}
    term_force::Vector{T}
    increment::Vector{T}
    monomials::Vector{T}
    powers::Vector{Vector{T}}
end

function CoefficientPropagationCache(
        ::Type{T},
        ops::CoefficientOperators,
        max_exponents::AbstractVector{<:Integer}
) where {T <: Number}
    shape = (ops.n_fom, ops.model_order, ops.n_monomials)
    powers = [Vector{T}(undef, Int(max_exponent) + 1)
              for max_exponent in max_exponents]
    return CoefficientPropagationCache{T}(
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Array{T, 3}(undef, shape),
        Matrix{T}(undef, ops.n_fom, ops.model_order),
        Vector{T}(undef, ops.n_fom),
        Vector{T}(undef, ops.n_fom),
        Vector{T}(undef, ops.channels),
        Vector{T}(undef, ops.n_monomials),
        powers
    )
end

function CoefficientPropagationCache(
        ::Type{T},
        ops::CoefficientOperators,
        W::StochasticParametrisation
) where {T <: Number}
    return CoefficientPropagationCache(T, ops, W.poly.max_exponents)
end

function CoefficientPropagationCache(
        ops::CoefficientOperators,
        W::StochasticParametrisation
)
    return CoefficientPropagationCache(
        promote_type(eltype(ops), eltype(W), ComplexF64), ops, W)
end

Base.eltype(::CoefficientPropagationCache{T}) where {T} = T

@doc raw"""
    initial_coefficients(W; offset = nothing) -> Array{T,3}
    initial_coefficients!(coefficients, W; offset = nothing) -> coefficients

The state of the resummed processes at `t = 0`.

Every iterated integral over a path of zero length vanishes except `J_∅ = 1`, so
`\hat W_\gamma(0) = W_{\gamma,\emptyset}` — the deterministic parametrisation's own
coefficients, and nothing else.

`offset`, when given, is an `(n_fom, ORD, monomial)` array added to that. It exists
because a coefficient figure started exactly on the deterministic manifold shows a
coefficient path with nothing to see; displacing it is a legitimate thing to do and a
**documented parameter**, never a quiet tweak inside a figure script. Any page that uses
one says so in its prose.
"""
function initial_coefficients!(
        coefficients::AbstractArray{<:Number, 3},
        W::StochasticParametrisation;
        offset = nothing
)
    block = coeff_shape(W.poly)
    n_monomials = size(W.poly.coefficients, 3)
    size(coefficients) == (block..., n_monomials) || throw(DimensionMismatch(
        "`coefficients` is $(size(coefficients)); expected " *
        "$((block..., n_monomials))."))
    @views coefficients .= W.poly.coefficients[:, :, :, EMPTY_WORD_ID]
    if offset !== nothing
        size(offset) == size(coefficients) || throw(DimensionMismatch(
            "`offset` is $(size(offset)); expected $(size(coefficients))."))
        coefficients .+= offset
    end
    return coefficients
end

function initial_coefficients(
        W::StochasticParametrisation{ORD, NVAR, T};
        offset = nothing
) where {ORD, NVAR, T}
    element = offset === nothing ? T : promote_type(T, eltype(offset))
    coefficients = Array{element, 3}(
        undef, coeff_shape(W.poly)..., size(W.poly.coefficients, 3))
    return initial_coefficients!(coefficients, W; offset)
end

@doc raw"""
    propagate_coefficients!(history, ops, initial, increments, cache;
                            level = 4) -> history

Advance the resummed coefficient processes along `increments`, filling the whole history.

  - `history` is `(n_fom, ORD, monomial, n_steps + 1)`; slice 1 is `initial`.
  - `increments` is `(channels, n_steps)` — row 1 is `dt`, row `ℓ + 1` is Brownian
    letter `ℓ`. These are **increments, not path samples**, and they are the same array
    [`integrate_reduced!`](@ref) takes, so one realisation drives both evaluators.
  - `level` is the exponential truncation `L` of [`_coefficient_step!`](@ref).

No word set, no signature, no Chen concatenation: the cost per step is `L` applications
of the channel operator over `N_A` monomials, and the storage is `N_A · pn` per sample
however deep the word truncation of `W` was.

# The processes diverge; the state does not

`M_\gamma`'s spectrum is `\lambda_j - s_\gamma`, so at a stable spectrum every monomial
above the linear one has a **positive** growth rate and `\hat W_\gamma` diverges. That is
not a horizon limit, and reading it as one would be a mistake: the reconstruction pairs
`\hat W_\gamma` with `y^\gamma`, which decays at exactly `s_\gamma`, and

```math
\hat W_\gamma(t)\, y(t)^\gamma \sim e^{(\lambda - s_\gamma)t} e^{s_\gamma t} = e^{\lambda t}
```

for every `\gamma`. The divergence cancels term by term and `U` decays at the physical
rate. What survives is a **conditioning** problem: the two factors are computed
separately, so a long enough run overflows one and underflows the other while their
product stays perfectly ordinary.

[`horizon_budget`](@ref) reports the growth rates for that reason — to say where the
factors stop being representable, not where the model stops being valid. A horizon claim
has to name the object it applies to.
"""
function propagate_coefficients!(
        history::AbstractArray{<:Number, 4},
        ops::CoefficientOperators,
        initial::AbstractArray{<:Number, 3},
        increments::AbstractMatrix{<:Number},
        cache::CoefficientPropagationCache;
        level::Integer = 4
)
    n_steps = size(increments, 2)
    shape = (ops.n_fom, ops.model_order, ops.n_monomials)
    size(history) == (shape..., n_steps + 1) || throw(DimensionMismatch(
        "`history` is $(size(history)); expected $((shape..., n_steps + 1))."))
    size(initial) == shape || throw(DimensionMismatch(
        "`initial` is $(size(initial)); expected $shape."))
    size(increments, 1) >= ops.channels || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) driving channels; the model needs " *
        "at least $(ops.channels) (one drift plus $(ops.channels - 1) noise)."))

    T = eltype(cache)
    coefficients = Array{T, 3}(undef, shape)
    copyto!(coefficients, initial)
    @views history[:, :, :, 1] .= coefficients

    increment = cache.increment
    for step in 1:n_steps
        @inbounds for channel in 1:(ops.channels)
            increment[channel] = T(increments[channel, step])
        end
        _coefficient_step!(coefficients, ops, increment, Int(level), cache)
        @views history[:, :, :, step + 1] .= coefficients
    end
    return history
end

"""
    propagate_coefficients(ops, initial, increments, cache; kwargs...) -> history

Allocating form of [`propagate_coefficients!`](@ref).
"""
function propagate_coefficients(
        ops::CoefficientOperators,
        initial::AbstractArray{<:Number, 3},
        increments::AbstractMatrix{<:Number},
        cache::CoefficientPropagationCache;
        kwargs...
)
    history = Array{eltype(cache), 4}(
        undef, ops.n_fom, ops.model_order, ops.n_monomials,
        size(increments, 2) + 1)
    return propagate_coefficients!(
        history, ops, initial, increments, cache; kwargs...)
end

@doc raw"""
    reconstruct_from_coefficients!(states, ops, history, trajectory, cache) -> states

Rebuild the physical states `U(t) = \sum_\gamma \hat W_\gamma(t)\, y(t)^\gamma`.

`states` is `(n_fom, ORD, n_samples)`, `history` is what
[`propagate_coefficients!`](@ref) returned and `trajectory` is the reduced path from
[`integrate_reduced!`](@ref) over the **same** increments. The two must have the same
number of samples, which is checked: a coefficient history and a reduced trajectory from
different runs would reconstruct a state that never existed.

The contraction this performs is over the monomial axis only. The word axis was
integrated away when the coefficients were propagated, which is the whole difference from
[`reconstruct_trajectory!`](@ref).
"""
function reconstruct_from_coefficients!(
        states::AbstractArray{<:Number, 3},
        ops::CoefficientOperators,
        history::AbstractArray{<:Number, 4},
        trajectory::AbstractMatrix,
        cache::CoefficientPropagationCache
)
    n_samples = size(trajectory, 2)
    size(history, 4) == n_samples || throw(DimensionMismatch(
        "`history` has $(size(history, 4)) samples and `trajectory` has $n_samples; " *
        "they must be the pair one run over one increment stream produced."))
    size(states) == (ops.n_fom, ops.model_order, n_samples) ||
        throw(DimensionMismatch(
            "`states` is $(size(states)); expected " *
            "$((ops.n_fom, ops.model_order, n_samples))."))

    monomials = cache.monomials
    for sample in 1:n_samples
        fill_monomials!(
            monomials, cache.powers, ops.multiindex_set,
            view(trajectory, :, sample))
        block = @view states[:, :, sample]
        fill!(block, zero(eltype(states)))
        @inbounds for monomial_id in 1:(ops.n_monomials)
            value = monomials[monomial_id]
            iszero(value) && continue
            @views block .+= value .* history[:, :, monomial_id, sample]
        end
    end
    return states
end

"""
    reconstruct_from_coefficients(ops, history, trajectory, cache) -> states

Allocating form of [`reconstruct_from_coefficients!`](@ref).
"""
function reconstruct_from_coefficients(
        ops::CoefficientOperators,
        history::AbstractArray{<:Number, 4},
        trajectory::AbstractMatrix,
        cache::CoefficientPropagationCache
)
    states = Array{eltype(cache), 3}(
        undef, ops.n_fom, ops.model_order, size(trajectory, 2))
    return reconstruct_from_coefficients!(
        states, ops, history, trajectory, cache)
end

@doc raw"""
    horizon_budget(ops) -> (; monomial_degrees, eigenvalues, max_real, worst_monomial)

The spectrum of each monomial's drift operator `M_\gamma = B^{-1}(A - s_\gamma B)`, and
the largest real part over all of them.

**What a positive entry means, and what it does not.** A monomial with
`\mathrm{Re}\,\lambda \geq 0` has a resummed process that grows without bound. It does
*not* follow that the reduced model has a finite horizon: `y^\gamma` decays at exactly
`s_\gamma`, so the product entering `U` grows at `\mathrm{Re}\,\lambda_j` — the
full-order rate — whatever `\gamma` is. The budget bounds where the **factors** overflow
or underflow, which is a statement about this representation and not about the model.

`t_representable`, reported alongside, is where the fastest-growing monomial reaches
`floatmax`. Past it the arithmetic is meaningless while the physics is not, which is the
argument for propagating the rescaled process instead of extending the plot.

**Diagnostic, and the one place this module forms a dense operator.** `M_\gamma` is
`pn × pn` and is built column by column from `apply_channel!`, so this costs `pn`
channel applications per monomial. Everything on the propagation path stays matrix-free;
this does not, and it is not called from it.
"""
function horizon_budget(ops::CoefficientOperators)
    T = eltype(ops)
    n_state = ops.n_fom * ops.model_order
    cache = (;
        force = Vector{T}(undef, ops.n_fom),
        term_force = Vector{T}(undef, ops.n_fom)
    )
    probe = zeros(T, ops.n_fom, ops.model_order, ops.n_monomials)
    channel = Matrix{T}(undef, ops.n_fom, ops.model_order)
    operator = Matrix{T}(undef, n_state, n_state)

    eigenvalues = Vector{Vector{complex(float(T))}}(undef, ops.n_monomials)
    for monomial_id in 1:(ops.n_monomials)
        for column in 1:n_state
            # Only this monomial's block is excited, so the same-degree *off-diagonal*
            # transport contributes nothing and what comes back is the diagonal block
            # `B^{-1}A - s_gamma I` alone. That is the operator the budget is about: the
            # off-diagonal couplings redistribute between monomials of one degree, they
            # do not set the horizon.
            fill!(probe, zero(T))
            @views probe[:, :, monomial_id][column] = one(T)
            # Letter 0 is the drift, which has no diffusion field: `nothing` is what
            # the resolving form would have looked up and passed on.
            apply_channel!(channel, ops, monomial_id, 0, nothing, probe, cache)
            @views operator[:, column] .= vec(channel)
        end
        eigenvalues[monomial_id] = eigvals(operator)
    end
    max_real = [maximum(real, values) for values in eigenvalues]
    fastest = argmax(max_real)
    # Where the fastest-growing monomial's coefficient block leaves the representable
    # range, starting from unit size. `Inf` when nothing grows.
    t_representable = max_real[fastest] > 0 ?
                      log(floatmax(real(float(T)))) / max_real[fastest] : Inf
    return (;
        monomial_degrees = ops.monomial_degrees,
        eigenvalues,
        max_real,
        worst_monomial = fastest,
        t_representable
    )
end
