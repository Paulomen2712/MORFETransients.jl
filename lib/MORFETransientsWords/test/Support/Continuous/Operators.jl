# =============================================================================
# The operator bundle, and one channel applied to one monomial
# =============================================================================
#
# Everything the step needs precomputed from a solved `(W, R)` pair, and the single
# matrix-free kernel it calls -- as against `Forcing.jl` and `Step.jl`, which consume all
# of it and build none of it.
#
# The bundle stays in one file with its builders for the same reason `SolveCache.jl` does:
# a field is where its builder's output shape is declared, and splitting them puts the two
# halves of each decision in different places.
#
# Nothing here stores a word. The word set is read at construction -- to find the
# one-letter word of each channel, and to check that `R` lives at level at most one -- and
# then dropped. That is the storage claim the module docstring makes, and it is why the
# online cost of this evaluator is `N_A * pn` regardless of the truncation degree the
# coefficients were solved at.

@doc raw"""
One transport term, resolved to a number.

`\hat T^{(\ell)}_\gamma` reads `\hat W_\eta` scaled by `\eta_i R_{i,\beta,(\ell)}`. Both
factors are fixed once `R` is solved, so the `(i, \beta)` sum is collapsed at construction
into a flat list of `(source, factor)` pairs per `(\gamma, \ell)` and the step never walks
the multiindex set.
"""
struct CoefficientTransportEntry{T}
    source_monomial_id::Int
    factor::T
end

"""
One nonlinear term, with the ordered monomial factorisations of every target.

`factorisations[γ]` lists every ordered `Q`-tuple of monomial ids whose exponents sum to
`γ`, `Q = sum(term.multiindex)`. The solver pairs each of those with a word factorisation
and a shuffle multiplier; resummation removes both, so this is the solver's plan with one
axis deleted rather than a second enumerator over the same ground.

**No symmetry quotient.** The solver evaluates one canonical representative per orbit and
scales by the orbit size, which is worth its complexity on a plan whose two axes multiply.
Here the full ordered sum is what the resummation produces literally, so it is what gets
evaluated: at most `Q!` extra `f!` calls per target on plans that are already small, in
exchange for no canonical-form reasoning on a path whose errors would be silent.
"""
struct CoefficientTermCache{TM, DO, MIF}
    term::TM
    derivative_orders::DO
    factorisations::MIF
end

@doc raw"""
    CoefficientOperators(model, W, R)

Everything the resummed coefficient step reads, built once from a solved pair.

# Fields

| Field | What it holds |
|:--|:--|
| `mass_factorisation` | `lu(B_p)`, factorised once here |
| `monomial_degrees` | `\|\gamma\|` per monomial, the only grading the step consults |
| `same_degree_transport` | `(monomial, channel)` → the degree-preserving transport, diagonal included |
| `deferred_transport` | `(monomial, channel)` → everything else, which becomes forcing |
| `drift_terms`, `noise_terms` | per-channel nonlinear plans |
| `noise_linear_orders` | which derivative blocks of each diffusion field are nonzero |

Channels are indexed `letter + 1`, so column 1 is the drift channel `dt` and column
`\ell + 1` is Brownian letter `\ell` — the same convention `integrate_reduced!` uses for
its increment rows.

# What `R` it reads

The transport here collapses `\sum_M R_{i,\beta,M\ell} J_M` to its `M = \emptyset` term: it
reads the one-letter words of `R` — exact for an `R` supported at word level ≤ 1 (decision 17;
every additive chart), the level-1 part of a deep one (a multiplicative chart, whose deeper
words only the signature evaluators read).
"""
struct CoefficientOperators{T, MODEL, BASE, MF, MS, DTC, NTC, EUV}
    model::MODEL
    base::BASE
    mass_factorisation::MF
    multiindex_set::MS
    n_fom::Int
    model_order::Int
    n_monomials::Int
    channels::Int
    monomial_degrees::Vector{Int}
    max_monomial_degree::Int
    noise_linear_orders::Vector{Vector{Int}}
    drift_terms::DTC
    noise_terms::NTC
    same_degree_transport::Matrix{Vector{CoefficientTransportEntry{T}}}
    deferred_transport::Matrix{Vector{CoefficientTransportEntry{T}}}
    external_system_size::Int
    external_unit_vectors::EUV
end

Base.eltype(::CoefficientOperators{T}) where {T} = T

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

# The one-letter word of each channel, or `0` where the word set does not carry it. A
# degree cap can exclude the drift word `Word(0)` -- it costs 2 under the default
# grading -- so this is a lookup and not an assertion.
function _channel_word_ids(word_set::WordSet, channels::Int)
    return [Int(Words.child_id(word_set, EMPTY_WORD_ID, letter))
            for letter in 0:(channels - 1)]
end

function _build_transport_tables(
        ::Type{T},
        W::StochasticParametrisation{ORD, NVAR},
        R::StochasticReducedDynamics,
        channel_word_ids::Vector{Int},
        monomial_degrees::Vector{Int}
) where {T, ORD, NVAR}
    mset = W.poly.multiindex_set
    n_monomials = length(mset)
    channels = length(channel_word_ids)
    same = [CoefficientTransportEntry{T}[]
            for _ in 1:n_monomials, _ in 1:channels]
    deferred = [CoefficientTransportEntry{T}[]
                for _ in 1:n_monomials, _ in 1:channels]

    for monomial_id in 1:n_monomials
        # The solver's own enumerator, called rather than reproduced: it is the same
        # `beta <= gamma` sum with the same `(gamma_i - beta_i + 1)` multiplier, and the
        # only thing resummation changes is which word the reduced coefficient is read at.
        coupling_terms = _lower_order_coupling_terms(
            mset, SVector{NVAR, Int}(mset[monomial_id]))
        for channel in 1:channels
            word_id = channel_word_ids[channel]
            word_id == 0 && continue
            preserving = same[monomial_id, channel]
            spill = deferred[monomial_id, channel]
            for coupling_term in coupling_terms
                reduced_value = R.poly.coefficients[
                    coupling_term.component, coupling_term.beta_id, word_id]
                iszero(reduced_value) && continue
                factor = T(coupling_term.derivative_multiplier * reduced_value)
                iszero(factor) && continue
                source = coupling_term.parametrisation_id
                entry = CoefficientTransportEntry{T}(source, factor)
                # `|eta| = |gamma| - |beta| + 1` and `|beta| >= 1`, so transport either
                # preserves or lowers total degree. The preserving block belongs in the
                # channel operator; the remainder is evaluated as forcing.
                if monomial_degrees[source] == monomial_degrees[monomial_id]
                    push!(preserving, entry)
                else
                    push!(spill, entry)
                end
            end
        end
    end
    return same, deferred
end

_coefficient_term_arity(term::AbstractMultilinearMap) = sum(term.multiindex)

# Dense `MultilinearMap` terms only: the FEM path (`FEMTermAsMap`, one mesh sweep per ordered
# factorisation per monomial per step) is not supported — `Continuous` is the chain oracle.
function _build_coefficient_term_cache(term, mset, candidate_indices)
    term isa MultilinearMap || throw(ArgumentError(
        "The resummed coefficient propagator (the test oracle `Continuous`) evaluates dense " *
        "`MultilinearMap` terms only; got a $(typeof(term))."))
    arity = _coefficient_term_arity(term)
    return CoefficientTermCache(
        term,
        _derivative_orders(term),
        _nonlinear_multiindex_factorisations(
            mset, Val(arity), candidate_indices)
    )
end

function _build_coefficient_term_caches(terms::Tuple, mset, candidate_indices)
    return map(terms) do term
        _build_coefficient_term_cache(term, mset, candidate_indices)
    end
end

function _active_noise_linear_orders(noise::LoadContribution)
    return [order
            for (order, matrix) in enumerate(noise.linear_terms)
            if _has_nonzero(matrix)]
end

function CoefficientOperators(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation{ORD, NVAR, T},
        R::StochasticReducedDynamics
) where {ORD, NVAR, T}
    word_set = W.poly.word_set
    word_set == R.poly.word_set || throw(ArgumentError(
        "`W` and `R` carry different word sets. They come from one solve; a mismatch " *
        "means one of them was rebuilt or reloaded independently."))
    # The resummed transport collapses `Σ_M R[i,β,M·ℓ] J_M` to its `M = ∅` term: it reads the
    # level-1 words of `R`, which no border rule changes; a deep `R`'s level-≥2 words are the
    # signature evaluators' (`solve_cohomological_problem`'s table).

    base = deterministic_model(model)
    factorisation = lu(T.(_stochastic_mass_matrix(base)))

    mset = W.poly.multiindex_set
    n_monomials = length(mset)
    monomial_degrees = Int[sum(exponent) for exponent in mset]
    channels = load_count(model) + 1
    channels <= word_set.noise_count + 1 || throw(ArgumentError(
        "The model has $(load_count(model)) Brownian channels but the word set was " *
        "built over $(word_set.noise_count)."))

    channel_word_ids = _channel_word_ids(word_set, channels)
    same_degree, deferred = _build_transport_tables(
        T, W, R, channel_word_ids, monomial_degrees)

    candidate_indices = _nonlinear_candidate_indices(mset)
    drift_terms = _build_coefficient_term_caches(
        base.nonlinear_terms, mset, candidate_indices)
    noise_terms = map(model.diffusions) do noise
        _build_coefficient_term_caches(
            noise.nonlinear_terms, mset, candidate_indices)
    end

    external_system_size = W.external_system_size
    external_unit_vectors = [SVector{external_system_size, Int}(
                                 ntuple(k -> k == component ? 1 : 0,
                                 Val(external_system_size)))
                             for component in 1:external_system_size]

    return CoefficientOperators{
        T, typeof(model), typeof(base), typeof(factorisation), typeof(mset),
        typeof(drift_terms), typeof(noise_terms), typeof(external_unit_vectors)}(
        model,
        base,
        factorisation,
        mset,
        model_dimension(model),
        ORD,
        n_monomials,
        channels,
        monomial_degrees,
        maximum(monomial_degrees; init = 0),
        [_active_noise_linear_orders(noise) for noise in model.diffusions],
        drift_terms,
        noise_terms,
        same_degree,
        deferred,
        external_system_size,
        external_unit_vectors
    )
end

# ---------------------------------------------------------------------------
# The matrix-free kernels
# ---------------------------------------------------------------------------

# `B^{-1}` applied in place to one `(n_fom, ORD)` block.
#
# `stochastic_B!` passes the lower `ORD-1` derivative slices through by identity and
# applies the mass matrix only to the top one, so its inverse touches only the top slice.
# Exactly what `_solve_B!` does in the solver, written again here rather than imported
# because that one takes a `StochasticSolveCache` this module does not build.
@inline function _apply_inverse_mass!(block, ops::CoefficientOperators)
    @views ldiv!(ops.mass_factorisation, block[:, ops.model_order])
    return block
end

@doc raw"""
    apply_channel!(out, ops, monomial_id, letter, field, coefficients, cache) -> out

The degree-preserving part of channel `letter` applied to monomial `monomial_id`:

```math
(K_\ell \hat W)_\gamma = B^{-1} L_\ell \hat W_\gamma
  - \sum_{|\eta| = |\gamma|} \eta_i R_{i,\beta,(\ell)} \hat W_\eta .
```

`L_0` is the deterministic drift operator `A`; `L_\ell` for `\ell \geq 1` is the linear
part of diffusion field `\ell`. The `\eta = \gamma` term of the sum is the ordinary
`s_\gamma` diagonal and is not special-cased: it is one entry of the same table as every
other same-degree term, which is what lets a non-diagonal `\Lambda` sit inside the
exponential rather than being lagged into the forcing.

`field` is the `LoadContribution` of that letter, or `nothing` on the drift channel. It
is **passed rather than looked up**: `model.diffusions` is a heterogeneous tuple, so
`load_contribution(model, letter)` at a runtime letter is a dynamic lookup, and on this path
that costs a boxed return value on every application of `K`. The callers walk the tuple
by recursion instead, which is why the letter arrives with its field already resolved.

`coefficients` is the whole `(n_fom, ORD, monomial)` array because the same-degree
transport reads other monomials. `out` must not alias it.

**Matrix-free.** One child-operator application and one `_apply_inverse_mass!`; no dense
`pn × pn` operator is formed at any point, so the same code path serves a three-state
example and an FEM pencil.
"""
function apply_channel!(
        out::AbstractMatrix,
        ops::CoefficientOperators,
        monomial_id::Int,
        letter::Int,
        field,
        coefficients::AbstractArray{<:Number, 3},
        cache
)
    block = @view coefficients[:, :, monomial_id]
    if field === nothing
        stochastic_A!(out, block, ops.base)
    else
        force = cache.force
        fill!(force, zero(eltype(force)))
        @inbounds for derivative_order in ops.noise_linear_orders[letter]
            mul!(force, field.linear_terms[derivative_order],
                @view(block[:, derivative_order]),
                one(eltype(force)), one(eltype(force)))
        end
        fill!(out, zero(eltype(out)))
        add_force_to_deterministic_rhs!(out, force, ops.base)
    end
    _apply_inverse_mass!(out, ops)
    @inbounds for entry in ops.same_degree_transport[monomial_id, letter + 1]
        @views out .-= entry.factor .* coefficients[:, :, entry.source_monomial_id]
    end
    return out
end
