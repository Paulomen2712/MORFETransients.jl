# The reduced state's workspace and the exponential Stratonovich–Heun step every propagator of this
# module takes: the unit signature, `IntegrationCache`, the linear drift and its exponential operators,
# and the shared step pieces.

@doc raw"""
    unit_signature(T, word_set) -> Vector{T}
    unit_signature!(signature, word_set) -> signature

The signature of the empty path: `1` at the empty word and `0` everywhere else.

Every iterated integral over a path of zero length vanishes except `J_∅ ≡ 1`, so this is
the multiplicative identity of the signature algebra — concatenating it on either side
leaves the other factor unchanged term by term.

It is the state every signature starts from.
"""
function unit_signature!(signature::AbstractVector, word_set::WordSet)
    length(signature) == length(word_set) || throw(DimensionMismatch(
        "The signature has $(length(signature)) entries; the word set has " *
        "$(length(word_set))."))
    fill!(signature, zero(eltype(signature)))
    @inbounds signature[EMPTY_WORD_ID] = one(eltype(signature))
    return signature
end

"""
    unit_signature([T = ComplexF64,] word_set) -> Vector{T}

A new vector holding the signature of the empty path (`1` at the empty word, `0` elsewhere): [`unit_signature!`](@ref) on a fresh
`Vector{T}` of `length(word_set)` — the state every signature starts from. Example: `unit_signature(words_up_to_level(1, 2))[1] == 1`.
"""
function unit_signature(::Type{T}, word_set::WordSet) where {T <: Number}
    return unit_signature!(Vector{T}(undef, length(word_set)), word_set)
end

unit_signature(word_set::WordSet) = unit_signature(ComplexF64, word_set)

"""
    IntegrationCache(W, R; max_terms = 200, max_cached_steps = 1024)
    IntegrationCache(T, W, R; max_terms = 200, max_cached_steps = 1024)

Every buffer [`integrate_reduced!`](@ref) and [`reconstruct_trajectory!`](@ref) need, so
that a run over `n_steps` allocates once rather than per step. `max_terms = 200`: the most Taylor terms of the step
exponential for element types outside BLAS (`Complex{BigFloat}`). `max_cached_steps = 1024`: the most distinct steps `dt`
whose `(e^{LΔt}, φ₁(LΔt))` are kept; past it a new step's pair is computed and not stored (the same numbers, bounded
memory: a row one built by `diff(cumsum(…))` has a new `dt` at almost every step).

# Fields

| Field | Shape | Purpose |
|:--|:--|:--|
| `plan` | — | the Chen split table, built once from the word set |
| `signature`, `next_signature` | `n_words` | the double buffer the Chen update requires |
| `local_signature` | `n_words` | the current straight segment's signature |
| `increment` | `m + 1` | one driving column, converted to `T` |
| `fields` | `(NVAR, m + 1)` | the reduced vector field, drift in column 1 |
| `stage`, `slope` | `NVAR` | the Heun predictor state and its averaged slope |
| `linear` | `(NVAR, NVAR)` | the drift's linear part `L`, read off `R` once |
| `exponentials` | — | `Δt ↦ (e^{LΔt}, φ₁(LΔt))`, one entry per distinct `Δt` |
| `lifted` | `NVAR` | the buffer `e^{LΔt} z` |
| `state` | `(n_fom, ORD)` | the reconstruction buffer |
| `reduced_cache`, `state_cache` | — | one `PolynomialCache` per polynomial |

**Two polynomial caches, not one.** A `PolynomialCache` is sized from its polynomial's
multiindex set and its per-variable maximum exponents. `W` and `R` share an `mset` within
a solve, so one *would* validate against both today — and would stop doing so the moment
anything gave them different bases, in a way that reports as a length mismatch several
frames from the cause. Two caches cost two small vectors.

The double buffer is not an optimisation either: `chen_concatenate!` refuses a `result`
that aliases either input, because aliasing there produces plausible wrong numbers instead
of an error.
"""
struct IntegrationCache{T <: Number}
    plan::SignaturePlan
    signature::Vector{T}
    next_signature::Vector{T}
    local_signature::Vector{T}
    increment::Vector{T}
    fields::Matrix{T}
    stage::Vector{T}
    slope::Vector{T}
    linear::Matrix{T}
    exponentials::Dict{Float64, Tuple{Matrix{T}, Matrix{T}}}
    lifted::Vector{T}
    state::Matrix{T}
    reduced_cache::PolynomialCache{T}
    state_cache::PolynomialCache{T}
    max_terms::Int
    max_cached_steps::Int
end

function IntegrationCache(
        ::Type{T},
        W::StochasticParametrisation,
        R::StochasticReducedDynamics;
        max_terms::Integer = 200,
        max_cached_steps::Integer = 1024
) where {T <: Number}
    max_cached_steps >= 0 || throw(ArgumentError("max_cached_steps must be >= 0; got $max_cached_steps."))
    words = word_set(R.poly)
    words == word_set(W.poly) || throw(ArgumentError(
        "`W` and `R` carry different word sets, so no single signature vector can " *
        "drive both. They come from one solve; a mismatch means one of them was " *
        "rebuilt or reloaded independently."))
    n_words = length(words)
    channels = words.noise_count + 1
    nvar = size(R.poly.coefficients, 1)
    return IntegrationCache{T}(
        SignaturePlan(words),
        Vector{T}(undef, n_words),
        Vector{T}(undef, n_words),
        Vector{T}(undef, n_words),
        Vector{T}(undef, channels),
        Matrix{T}(undef, nvar, channels),
        Vector{T}(undef, nvar),
        Vector{T}(undef, nvar),
        Matrix{T}(linear_drift(R)),
        Dict{Float64, Tuple{Matrix{T}, Matrix{T}}}(),
        Vector{T}(undef, nvar),
        Matrix{T}(undef, coeff_shape(W.poly)...),
        PolynomialCache(T, R.poly),
        PolynomialCache(T, W.poly),
        Int(max_terms),
        Int(max_cached_steps)
    )
end

@doc raw"""
    linear_drift(R) -> Matrix

The linear part of the reduced drift: `L[i, j] = R[i, e_j, (0)]`, the coefficient of the
monomial `z_j` at the one-letter drift word `(0)`. On a normal-form chart this is the
diagonal of master eigenvalues, plus each external coordinate's own decay (`0` for the
frozen scale `σ`, `−1/τ_c` for an OU parameter). A word set without the drift word — a
degree-1 cap under the parabolic weights has none — gives `L = 0`, and the exponential
step reduces to the plain Heun step.

Only the drift word's own linear block is taken: a `:deep` `R` with content at longer
words leaves that content in the nonlinear remainder, where the trapezoid reads it.
"""
function linear_drift(R::StochasticReducedDynamics)
    words = word_set(R.poly)
    coefficients = R.poly.coefficients
    nvar = size(coefficients, 1)
    L = zeros(eltype(coefficients), nvar, nvar)
    drift = Int(child_id(words, EMPTY_WORD_ID, 0))
    drift == 0 && return L
    for (monomial_id, exponent) in enumerate(R.poly.multiindex_set.exponents)
        sum(exponent) == 1 || continue
        j = findfirst(==(1), exponent)
        @views L[:, j] .= coefficients[:, monomial_id, drift]
    end
    return L
end

"""
    _step_operators!(cache, dt) -> (E, Φ)

`e^{L dt}` and `φ₁(L dt) = (e^{L dt} − I)/(L dt)` for the cache's linear drift, computed
once per distinct `dt` through the augmented exponential

    exp([L dt  I; 0  0]) = [e^{L dt}  φ₁(L dt); 0  I],

which needs no inverse and is exact when `L` is singular (the frozen scale coordinate has a
zero row). `NVAR` is a handful, so the dense exponential costs nothing; a path with one
`dt` computes it once.
"""
function _step_operators!(cache::IntegrationCache{T}, dt::Real) where {T}
    key = Float64(dt)
    # A plain lookup first: `get!` with a `do` block builds a closure on every call, ~190
    # bytes per step over the two calls, which is what made `integrate_reduced_trajectory`
    # allocate six times its trajectory (test "flat in the word count").
    cached = get(cache.exponentials, key, nothing)
    cached === nothing || return cached
    n = size(cache.linear, 1)
    augmented = zeros(T, 2n, 2n)
    @views augmented[1:n, 1:n] .= cache.linear .* T(dt)
    @inbounds for i in 1:n
        augmented[i, n + i] = one(T)
    end
    lifted = _matrix_exp(augmented; max_terms = cache.max_terms)
    operators = (Matrix{T}(lifted[1:n, 1:n]), Matrix{T}(lifted[1:n, (n + 1):(2n)]))
    length(cache.exponentials) < cache.max_cached_steps && (cache.exponentials[key] = operators)   # audit row 5
    return operators
end

# `e^A` for the step operators. LinearAlgebra's `exp` covers the BLAS types only; any other
# number type (`Complex{BigFloat}` for a cancellation check) goes through scaling and squaring
# with a Taylor series summed to the type's own epsilon — the propagator has no other step
# that needs more than `+`, `*` and `/`.
_matrix_exp(A::StridedMatrix{<:BlasFloat}; max_terms::Integer = 200) = exp(A)
function _matrix_exp(A::AbstractMatrix{T}; max_terms::Integer = 200) where {T <: Number}
    tol = eps(real(float(one(T))))
    squarings = max(0, ceil(Int, log2(max(Float64(opnorm(A, 1)), floatmin(Float64)))) + 1)
    B = A ./ T(2)^squarings
    E = Matrix{T}(I, size(A)...)
    term = copy(E)
    for k in 1:max_terms
        term = (term * B) ./ k
        E .+= term
        maximum(abs, term) <= tol * maximum(abs, E) && break
    end
    for _ in 1:squarings
        E = E * E
    end
    return E
end

# The exponential Heun step shared by `integrate_reduced!` and
# `integrate_reduced_trajectory!`: subtract the linear drift from the evaluated field,
# lift the state through `e^{L dt}` and add the remainder through `φ₁(L dt)`.
#
#   `fields` holds `R(z, J)·` per channel on entry and `N(z, J) = R − L z e₁ᵀ` on exit;
#   `slope` accumulates `N·Δ` (the predictor's on the first call, both halves on the
#   second); `target` receives `e^{L dt} base + φ₁(L dt) · slope / divisor`.
@inline function _subtract_linear_drift!(fields, cache::IntegrationCache, z)
    mul!(cache.lifted, cache.linear, z)
    @views fields[:, 1] .-= cache.lifted
    return fields
end

@inline function _exponential_update!(target, base, cache::IntegrationCache, dt, divisor)
    E, Φ = _step_operators!(cache, dt)
    mul!(cache.lifted, E, base)
    # `target` may alias `base` (the corrector writes the state over itself), so the
    # lifted copy is formed first and `slope` is read through `Φ` into it.
    mul!(cache.lifted, Φ, cache.slope, one(eltype(cache)) / divisor, one(eltype(cache)))
    copyto!(target, cache.lifted)
    return target
end

# The pieces every stepping loop of this module shares (`integrate_reduced!`, the two paths of
# `integrate_reduced_trajectory!`, `stream_trajectory!`): the step's increment column, and the
# exponential Heun predictor (against the signature at the interval's start) and corrector
# (against the signature at its end). The loops differ only in how the signature advances over
# the step and in what they record.
@inline function _load_increment!(increment, increments, step, channels)
    T = eltype(increment)
    @inbounds for channel in 1:channels
        increment[channel] = T(increments[channel, step])
    end
    return real(increment[1])
end

@inline function _heun_predictor!(
        predictor, R, state, signature, increment, cache::IntegrationCache, dt)
    fields = cache.fields
    evaluate_with_signatures!(fields, R, state, signature, cache.reduced_cache)
    _subtract_linear_drift!(fields, cache, state)
    mul!(cache.slope, fields, increment)
    _exponential_update!(predictor, state, cache, dt, 1)
    return predictor
end

# `slope` already holds the predictor's contribution, so accumulating the second evaluation into
# it and halving is the trapezoidal average without a third buffer.
@inline function _heun_corrector!(
        state, R, predictor, signature, increment, cache::IntegrationCache, dt)
    T = eltype(cache)
    fields = cache.fields
    evaluate_with_signatures!(fields, R, predictor, signature, cache.reduced_cache)
    _subtract_linear_drift!(fields, cache, predictor)
    mul!(cache.slope, fields, increment, one(T), one(T))
    _exponential_update!(state, state, cache, dt, 2)
    return state
end

function IntegrationCache(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics;
        max_terms::Integer = 200,
        max_cached_steps::Integer = 1024
)
    return IntegrationCache(
        promote_type(eltype(W), eltype(R), ComplexF64), W, R; max_terms, max_cached_steps)
end

Base.eltype(::IntegrationCache{T}) where {T} = T
