# =============================================================================
# The forcing of the resummed coefficient equation
# =============================================================================
#
# Everything on the right-hand side that is *not* proportional to the coefficient block
# being advanced, as against `Operators.jl`'s the part that is. Two sources, added in
# this order:
#
#   nonlinear   the multilinear terms contracted over ordered factorisations of gamma
#   transport   the degree-lowering part of the reduced coupling, |beta| >= 2
#
# The nonlinear source is a force in model coordinates and passes through `B^{-1}`; the
# transport is already in coefficient coordinates, because the solver subtracts `B T` and
# the inverse mass has been applied to the whole equation.
#
# What is *not* here is the same-degree transport. It preserves the degree, so it belongs
# in the channel operator and sits in `Operators.jl` -- see `apply_channel!`. The split is
# by degree, not by diagonality, and getting that backwards would lag a non-diagonal
# Lambda into an explicit term and cost an order in dt on a model whose reduced linear
# block is not diagonalised.
#
# # Why there is no shuffle enumeration
#
# The solver pairs each monomial factorisation with a word factorisation and a shuffle
# multiplier `sh(I; I_1, ..., I_Q)`. Summing that against `J_I` over the target word is
# the product `J_{I_1} * ... * J_{I_Q}`, which is exactly the product of the resummed
# processes. So the whole word axis leaves the nonlinear term and what remains is the
# ordered sum over monomial factorisations, evaluated with multiplier one.

@doc raw"""
    accumulate_nonlinear!(force, ops, term_caches, monomial_id, coefficients, cache)

Accumulate `\sum_{\beta_1 + \dots + \beta_Q = \gamma} N(\hat W_{\beta_1}, \dots,
\hat W_{\beta_Q})` into the model-coordinate force vector `force`, over every nonlinear
term in `term_caches`.

Recursive over the term tuple rather than iterated, so each term's arity and closure type
stay in the signature. The solver's `_add_nonlinear_force!` reaches the same specialisation
through `foreach` over the tuple, which is the shorter spelling where the body is a single
call; here the recursion carries an accumulator between terms and is kept.
"""
@inline function accumulate_nonlinear!(
        force,
        ops::CoefficientOperators,
        ::Tuple{},
        monomial_id::Int,
        coefficients,
        cache
)
    return force
end

@inline function accumulate_nonlinear!(
        force,
        ops::CoefficientOperators,
        term_caches::Tuple{TermCache, Vararg},
        monomial_id::Int,
        coefficients,
        cache
) where {TermCache}
    _accumulate_nonlinear_term!(
        force, ops, first(term_caches), monomial_id, coefficients, cache)
    return accumulate_nonlinear!(
        force, ops, Base.tail(term_caches), monomial_id, coefficients, cache)
end

# One term, with the external-variable split around it.
#
# The external block of the target exponent is spent on the `multiplicity_external`
# prescribed arguments before the remainder is factorised, exactly as
# `_accumulate_multilinear_term!` does. That part of the enumeration is word-independent,
# so it is the one place this file and the solver genuinely agree line for line.
function _accumulate_nonlinear_term!(
        force,
        ops::CoefficientOperators,
        term_cache::CoefficientTermCache,
        monomial_id::Int,
        coefficients,
        cache
)
    term = term_cache.term
    orders = term_cache.derivative_orders
    external_multiplicity = term.multiplicity_external
    if isempty(orders) && external_multiplicity > 0
        return _accumulate_pure_external_term!(
            force, ops, term, monomial_id, cache)
    end
    if external_multiplicity == 0
        return _accumulate_factorisations!(
            force, ops, term_cache, monomial_id, (), 1, coefficients, cache)
    end

    mset = ops.multiindex_set
    target_multiindex = mset[monomial_id]
    nvar = length(target_multiindex)
    external_system_size = ops.external_system_size
    reduced_size = nvar - external_system_size
    external_exponent = SVector{external_system_size, Int}(
        ntuple(i -> target_multiindex[reduced_size + i],
        Val(external_system_size)))
    unit_vectors = ops.external_unit_vectors

    if symmetry_type(term) isa FullyAsymmetric
        ordered_indices = Iterators.product(
            ntuple(_ -> 1:external_system_size, external_multiplicity)...)
        for indices in ordered_indices
            split_exponent = SVector{external_system_size, Int}(
                ntuple(j -> count(==(j), indices), Val(external_system_size)))
            all(split_exponent .<= external_exponent) || continue
            remaining_monomial_id = _remaining_monomial_id(
                ops, target_multiindex, split_exponent)
            remaining_monomial_id === nothing && continue
            external_arguments = ntuple(
                i -> unit_vectors[indices[i]], external_multiplicity)
            _accumulate_factorisations!(
                force, ops, term_cache, remaining_monomial_id,
                external_arguments, 1, coefficients, cache)
        end
        return force
    end

    for (external_indices, split_exponent, split_multiplier) in Multiindices.bounded_index_tuples(
        external_multiplicity, external_exponent)
        remaining_monomial_id = _remaining_monomial_id(
            ops, target_multiindex, split_exponent)
        remaining_monomial_id === nothing && continue
        external_arguments = ntuple(
            i -> unit_vectors[external_indices[i]], external_multiplicity)
        _accumulate_factorisations!(
            force, ops, term_cache, remaining_monomial_id,
            external_arguments, split_multiplier, coefficients, cache)
    end
    return force
end

function _accumulate_pure_external_term!(
        force,
        ops::CoefficientOperators,
        term::MultilinearMap,
        monomial_id::Int,
        cache
)
    target = ops.multiindex_set[monomial_id]
    nvar = length(target)
    external_system_size = ops.external_system_size
    reduced_size = nvar - external_system_size
    any(!iszero, @view target[1:reduced_size]) && return force
    external_exponent = SVector{external_system_size, Int}(
        ntuple(i -> target[reduced_size + i], Val(external_system_size)))
    multiplicity = term.multiplicity_external
    sum(external_exponent) == multiplicity || return force
    units = ops.external_unit_vectors

    if symmetry_type(term) isa FullyAsymmetric
        for indices in Iterators.product(
            ntuple(_ -> 1:external_system_size, multiplicity)...)
            split = SVector{external_system_size, Int}(
                ntuple(j -> count(==(j), indices), Val(external_system_size)))
            split == external_exponent || continue
            arguments = ntuple(i -> units[indices[i]], multiplicity)
            term.f!(force, arguments...)
        end
        return force
    end

    for (indices, split, multiplier) in Multiindices.bounded_index_tuples(
        multiplicity, external_exponent)
        split == external_exponent || continue
        arguments = ntuple(i -> units[indices[i]], multiplicity)
        if isone(multiplier)
            term.f!(force, arguments...)
        else
            fill!(cache.term_force, zero(eltype(cache.term_force)))
            term.f!(cache.term_force, arguments...)
            axpy!(multiplier, cache.term_force, force)
        end
    end
    return force
end

# `NVAR` and the external block size both come off the `SVector` types, so the split
# vector is built at compile time rather than from the runtime field.
@inline function _remaining_monomial_id(
        ops::CoefficientOperators,
        target_multiindex::SVector{NVAR, Int},
        split_exponent::SVector{E, Int}
) where {NVAR, E}
    reduced_size = NVAR - E
    full_split = SVector{NVAR, Int}(ntuple(
        i -> i <= reduced_size ? 0 : split_exponent[i - reduced_size], Val(NVAR)))
    return Multiindices.find_in_set(
        ops.multiindex_set, target_multiindex - full_split)
end

# The ordered monomial factorisations of one target, evaluated.
#
# Argument slot `k` is the resummed process of factor `k` at that slot's derivative
# order -- `coefficients[:, orders[k], beta_k]` -- which is the same read the solver makes
# from `W`, with the word index gone.
function _accumulate_factorisations!(
        force,
        ops::CoefficientOperators,
        term_cache::CoefficientTermCache{TM, NTuple{Q, Int}},
        remaining_monomial_id::Int,
        external_arguments::NTuple{E},
        external_multiplier::Int,
        coefficients,
        cache
) where {TM, Q, E}
    term = term_cache.term
    orders = term_cache.derivative_orders
    @inbounds for entry in term_cache.factorisations[remaining_monomial_id]
        arguments = ntuple(Val(Q)) do slot
            @view coefficients[:, orders[slot], entry[slot]]
        end
        if isone(external_multiplier)
            term.f!(force, arguments..., external_arguments...)
        else
            fill!(cache.term_force, zero(eltype(cache.term_force)))
            term.f!(cache.term_force, arguments..., external_arguments...)
            axpy!(external_multiplier, cache.term_force, force)
        end
    end
    return force
end

@doc raw"""
    assemble_forcing!(q, ops, letter, field, term_caches, coefficients, cache) -> q

Fill `q` — an `(n_fom, ORD, monomial)` array — with channel `letter`'s forcing

```math
\hat q^{(\ell)}_\gamma = B^{-1}\Bigl(
  [N_\ell(\hat W,r)]^{\wedge}_\gamma \Bigr)
  - \sum_{|\eta| < |\gamma|} \eta_i R_{i,\beta,(\ell)} \hat W_\eta .
```

evaluated at the current `coefficients`. Every monomial is filled from one state of the
array, never from a partially advanced one.

`field` and `term_caches` are the channel's diffusion field (`nothing` on the drift
channel) and its nonlinear plans, passed in for the same reason `apply_channel!` takes
its field: both live in heterogeneous tuples, and indexing those at a runtime letter is a
dynamic lookup on a per-step path.
"""
function assemble_forcing!(
        q::AbstractArray{<:Number, 3},
        ops::CoefficientOperators,
        letter::Int,
        field,
        term_caches::Tuple,
        coefficients::AbstractArray{<:Number, 3},
        cache
)
    force = cache.force
    for monomial_id in 1:(ops.n_monomials)
        block = @view q[:, :, monomial_id]
        fill!(block, zero(eltype(q)))
        fill!(force, zero(eltype(force)))
        accumulate_nonlinear!(
            force, ops, term_caches, monomial_id, coefficients, cache)
        add_force_to_deterministic_rhs!(block, force, ops.base)
        _apply_inverse_mass!(block, ops)
        @inbounds for entry in ops.deferred_transport[monomial_id, letter + 1]
            @views block .-= entry.factor .*
                             coefficients[:, :, entry.source_monomial_id]
        end
    end
    return q
end
