# =============================================================================
# Nonlinear force accumulation over joint (multiindex, word) factorisations
# =============================================================================
#
# How a nonlinear term contributes to one target `(monomial γ, word I)`, as against
# `RightHandSide.jl`'s which contributions there are and what else joins them. The
# question here is purely combinatorial: a term of arity Q needs Q factors that
# multiply to γ *and* Q words that shuffle to I.
#
# The two axes are enumerated in separate nested loops rather than as one product,
# because the activity mask prunes the monomial axis first. The monomial factorisations
# come from a per-arity plan and the word factorisations from a `ShufflePlan`.
#
# `_accumulate_multilinear_factorisations!` is the one function here with a second
# backend: the dense path is below, the FEM path is in `FEMAssembly.jl`, and everything
# else in this file is shared by both.
#
# Every kernel below is written to be allocation-free once its caches are built. The
# buffers it writes through are `cache.buffers`; it never allocates its own.

@inline function is_zero_coefficient(coefficient)
    @inbounds for value in coefficient
        iszero(value) || return false
    end
    return true
end

_build_stochastic_term_workspace(::MultilinearMap, ::Type) = nothing

@inline function factor_arguments(
        W,
        orders::NTuple{Q, Int},
        multiindex_entry::NTuple{Q, Int},
        word_entry
) where {Q}
    return ntuple(Val(Q)) do slot
        _coefficient(
            W,
            orders[slot],
            multiindex_entry[slot],
            Int(word_entry.factor_indices[slot])
        )
    end
end

# -----------------------------------------------------------------------
# Joint (multiindex × word) symmetry
# -----------------------------------------------------------------------
#
# The argument slots of f! are *pairs* (β_k, I_k), and f! is symmetric under permuting
# whole arguments — the group acts *diagonally* on the pairs. Quotienting the β-tuples and
# the I-tuples separately is a different, wrong quotient: for Q = 2 with β₁ ≠ β₂, I₁ ≠ I₂
# the four ordered tuples form *two* diagonal orbits, {(β₁,I₁),(β₂,I₂)} and
# {(β₁,I₂),(β₂,I₁)}, which are genuinely different values of f!.
#
# So both enumerators stay fully ordered and the redundancy is removed at replay time:
# evaluate one canonical representative per orbit, scaled by the orbit size. Slots are
# interchangeable when they share a `symmetry_groups` label, and those labels are
# non-decreasing, so groups are contiguous, "canonical" means "pairs non-decreasing within
# every group", and the orbit size is the product of the per-group multiset permutation
# counts. Fully-symmetric, groupwise-symmetric and (via all-distinct labels)
# fully-asymmetric terms all fall out of this one path.
#
# Valid because the enumerators are closed under the group action with constant word
# multiplier, and because factorisation_is_active is orbit-invariant.

"""
    _multiindex_is_canonical(groups, multiindex_entry) -> Bool

Multiindex-only half of the canonical test. When the multiindex tuple already decreases
within a group, so does every pair built from it, whatever the words — so the entire word
loop for this entry is dead. Hoisting this out of the inner loop is what makes the
enumeration, not just the `f!` calls, cheaper by roughly the per-group factorials.
"""
@inline function _multiindex_is_canonical(
        groups::NTuple{Q, Int},
        multiindex_entry::NTuple{Q, Int}
) where {Q}
    @inbounds for slot in 2:Q
        groups[slot] == groups[slot - 1] &&
            multiindex_entry[slot - 1] > multiindex_entry[slot] && return false
    end
    return true
end

"""
    _joint_orbit_multiplicity(groups, multiindex_entry, word_entry) -> Int

Return `0` when this ordered pair is not the canonical representative of its orbit (the
caller skips it), otherwise the number of ordered pairs the representative stands for.
Assumes `_multiindex_is_canonical` already passed.
"""
@inline function _joint_orbit_multiplicity(
        groups::NTuple{Q, Int},
        multiindex_entry::NTuple{Q, Int},
        word_entry
) where {Q}
    # Single pass; slot Q+1 is a sentinel that closes the final group. Per group the count
    # is group_size! / ∏ (run length)!, where runs are maximal blocks of equal pairs.
    multiplicity = 1
    group_size = 1
    run_length = 1
    repeats = 1
    @inbounds for slot in 2:(Q + 1)
        if slot <= Q && groups[slot] == groups[slot - 1]
            left = (multiindex_entry[slot - 1], Int(word_entry.factor_indices[slot - 1]))
            right = (multiindex_entry[slot], Int(word_entry.factor_indices[slot]))
            left > right && return 0
            group_size += 1
            if left == right
                run_length += 1
            else
                repeats *= factorial(run_length)
                run_length = 1
            end
        else
            repeats *= factorial(run_length)
            multiplicity *= factorial(group_size) ÷ repeats
            group_size = 1
            run_length = 1
            repeats = 1
        end
    end
    return multiplicity
end

@inline function factorisation_is_active(
        active_coefficients,
        orders::NTuple{Q, Int},
        multiindex_entry::NTuple{Q, Int},
        word_entry
) where {Q}
    @inbounds for slot in 1:Q
        active_coefficients[
            orders[slot],
            multiindex_entry[slot],
            Int(word_entry.factor_indices[slot])
        ] || return false
    end
    return true
end

"""
    _multiplicity(external, count, orbit) -> Int or Float64

`external * count * orbit` — a shuffle count (any `Integer` width: the solver's plans are rebuilt
with `Int128`/`BigInt` counters on long word sets) times the external split's and the symmetry
orbit's multiplicities. `Int` when the product fits (checked, where the old `Int(count)` product
neither fitted a wide count nor caught an overflow), else `Float64`: the multiplicity only ever
scales a floating force, and below 2^53 the two are the same number.
"""
@inline function _multiplicity(external::Int, count::Integer, orbit::Int)
    typemin(Int) <= count <= typemax(Int) ||
        return Float64(external) * Float64(count) * Float64(orbit)
    p, o1 = Base.mul_with_overflow(external, Int(count))
    q, o2 = Base.mul_with_overflow(p, orbit)
    (o1 | o2) && return Float64(external) * Float64(count) * Float64(orbit)
    return q
end

function _accumulate_multilinear_factorisations!(
        force_result,
        term::MultilinearMap,
        W::StochasticParametrisation,
        remaining_monomial_id::Int,
        prefix_word_id::Int,
        orders::NTuple{Q, Int},
        external_arguments::NTuple{E},
        external_multiplier::Int,
        term_cache,
        cache
) where {Q, E}
    arity_cache = term_cache.arity_cache
    multiindex_entries = arity_cache.multiindex_factorisations[remaining_monomial_id]
    word_entries = Words.entries_for(
        arity_cache.shuffle_plan, prefix_word_id)

    groups = term_cache.symmetry_groups
    for multiindex_entry in multiindex_entries
        _multiindex_is_canonical(groups, multiindex_entry) || continue
        for word_entry in word_entries
            # Activity first: `W` is sparse during a solve, so this rejects most
            # entries, and it is orbit-invariant so the ordering is free to choose.
            # Testing canonicality first would charge the orbit walk to entries that
            # have no `f!` call to save.
            factorisation_is_active(
                cache.activity.active_coefficients,
                orders,
                multiindex_entry,
                word_entry
            ) || continue
            orbit_size = _joint_orbit_multiplicity(
                groups, multiindex_entry, word_entry)
            iszero(orbit_size) && continue
            arguments = factor_arguments(
                W, orders, multiindex_entry, word_entry)
            multiplier = _multiplicity(external_multiplier, word_entry.multiplier, orbit_size)

            if isone(multiplier)
                term.f!(
                    force_result,
                    arguments...,
                    external_arguments...
                )
            else
                fill!(cache.buffers.term_force, zero(eltype(cache.buffers.term_force)))
                term.f!(
                    cache.buffers.term_force,
                    arguments...,
                    external_arguments...
                )
                axpy!(multiplier, cache.buffers.term_force, force_result)
            end
        end
    end
    return force_result
end

function _accumulate_multilinear_term!(
        force_result,
        W::StochasticParametrisation{<:Any, NVAR},
        target_multiindex,
        target_monomial_id::Int,
        prefix_word_id::Int,
        term_cache,
        cache
) where {NVAR}
    term = term_cache.term
    orders = term_cache.derivative_orders
    external_multiplicity = term.multiplicity_external
    if isempty(orders) && external_multiplicity > 0
        return _accumulate_pure_external_term!(
            force_result, term, W, target_multiindex, prefix_word_id,
            term_cache, cache)
    end
    if external_multiplicity == 0
        return _accumulate_multilinear_factorisations!(
            force_result, term, W, target_monomial_id, prefix_word_id,
            orders, (), 1, term_cache, cache)
    end

    external_system_size = W.external_system_size
    ROM = NVAR - external_system_size
    external_exponent = SVector{external_system_size, Int}(
        ntuple(i -> target_multiindex[ROM + i], Val(external_system_size)))
    unit_vectors = cache.plans.external_unit_vectors

    _foreach_external_split(term, external_multiplicity, external_system_size,
        external_exponent) do external_indices, split_exponent, split_multiplier
        all(split_exponent .<= external_exponent) || return nothing
        full_split = SVector{NVAR, Int}(ntuple(
            i -> i <= ROM ? 0 : split_exponent[i - ROM], Val(NVAR)))
        external_arguments = ntuple(
            i -> unit_vectors[external_indices[i]], external_multiplicity)
        remaining_monomial_id = Multiindices.find_in_set(
            W.poly.multiindex_set, target_multiindex - full_split)
        remaining_monomial_id === nothing && return nothing
        _accumulate_multilinear_factorisations!(
            force_result, term, W, remaining_monomial_id,
            prefix_word_id, orders, external_arguments,
            split_multiplier, term_cache, cache)
        return nothing
    end
    return force_result
end

# The external argument splits of one term, under both symmetry branches, visited once
# each by `f(indices, split_exponent, multiplier)`: a fully asymmetric term takes every
# ordered tuple of external indices with multiplier 1; a symmetric one takes each
# unordered split once with its multinomial multiplier (`bounded_index_tuples`). The two
# callers used to carry this branch twice over.
function _foreach_external_split(f, term, external_multiplicity::Int,
        external_system_size::Int, external_exponent)
    if symmetry_type(term) isa FullyAsymmetric
        for indices in Iterators.product(
            ntuple(_ -> 1:external_system_size, external_multiplicity)...)
            split_exponent = SVector{external_system_size, Int}(
                ntuple(j -> count(==(j), indices), Val(external_system_size)))
            f(indices, split_exponent, 1)
        end
    else
        for (indices, split_exponent, multiplier) in Multiindices.bounded_index_tuples(
            external_multiplicity, external_exponent)
            f(indices, split_exponent, multiplier)
        end
    end
    return nothing
end

# A pure external term has no `W` factor, so it is evaluated directly at the empty
# prefix. This is the degree-one path used by `load_scale_channel`; treating it as an
# ordinary nonlinear factorisation silently drops the additive channel. The path is
# independent of a degree-zero slot: the pure external monomial has the term's external multiplicity as its degree (one
# for `load_scale_channel`).
function _accumulate_pure_external_term!(
        force_result,
        term::AbstractMultilinearMap,
        W::StochasticParametrisation{<:Any, NVAR},
        target_multiindex,
        prefix_word_id::Int,
        term_cache,
        cache
) where {NVAR}
    prefix_word_id == Words.EMPTY_WORD_ID || return force_result
    external_multiplicity = term.multiplicity_external
    external_system_size = W.external_system_size
    ROM = NVAR - external_system_size
    any(!iszero, @view target_multiindex[1:ROM]) && return force_result
    external_exponent = SVector{external_system_size, Int}(
        ntuple(i -> target_multiindex[ROM + i], Val(external_system_size)))
    sum(external_exponent) == external_multiplicity || return force_result
    unit_vectors = cache.plans.external_unit_vectors

    _foreach_external_split(term, external_multiplicity, external_system_size,
        external_exponent) do indices, split, multiplier
        split == external_exponent || return nothing
        arguments = ntuple(i -> unit_vectors[indices[i]], external_multiplicity)
        _accumulate_pure_external_arguments!(
            force_result, term, arguments, multiplier, term_cache, cache)
        return nothing
    end
    return force_result
end

function _accumulate_pure_external_arguments!(
        force_result,
        term::MultilinearMap,
        arguments,
        multiplier::Int,
        term_cache,
        cache
)
    if isone(multiplier)
        term.f!(force_result, arguments...)
    else
        fill!(cache.buffers.term_force, zero(eltype(cache.buffers.term_force)))
        term.f!(cache.buffers.term_force, arguments...)
        axpy!(multiplier, cache.buffers.term_force, force_result)
    end
    return force_result
end

function _add_nonlinear_force!(
        result,
        term_caches,
        base,
        W,
        monomial_id::Int,
        prefix_word_id::Int,
        cache
)
    isempty(term_caches) && return result
    fill!(cache.buffers.accumulated_force, zero(eltype(cache.buffers.accumulated_force)))
    target_multiindex = W.poly.multiindex_set[monomial_id]
    # `foreach` over the tuple, not a hand-rolled `Base.tail` recursion. The terms have
    # different types, so the loop is unrolled and specialised either way; the recursion
    # was two extra methods forwarding all seven arguments unchanged. This is the spelling
    # `_build_nonlinear_term_caches` already uses over the same tuple shape.
    #
    # **This path must allocate nothing.** The buffers are the cache's and the loop writes
    # through them; a closure that captured a fresh array here would be invisible in the
    # output and would cost one allocation per slot.
    foreach(term_caches) do term_cache
        _accumulate_multilinear_term!(
            cache.buffers.accumulated_force,
            W,
            target_multiindex,
            monomial_id,
            prefix_word_id,
            term_cache,
            cache
        )
    end
    add_force_to_deterministic_rhs!(result, cache.buffers.accumulated_force, base)
    return result
end
