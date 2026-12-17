# =============================================================================
# Word-aware lower-order coupling transport
# =============================================================================
#
# What the already-solved part of the expansion carries into a target slot, as against
# `RightHandSide.jl`'s what the model itself contributes there. This is the one source
# of a right-hand side that reads `W` and `R` rather than the model.
#
# Exact, and asymmetric in the two axes. Only the *prefix* of a target word is
# shuffled; reduced coefficients are then looked up under the complete word obtained by
# appending the target's final letter. Monomial and word are precomputed separately --
# `_lower_order_coupling_terms` per target exponent, the shuffle entries per target
# word -- and combined at replay.
#
# Decoding is split from replay because their loop nests differ: the decoded entries
# depend on the target word alone, so the solve traversal resolves them once per word
# and replays them across every monomial.

struct StochasticLowerOrderCouplingTerm
    beta_id::Int
    component::Int
    parametrisation_id::Int
    derivative_multiplier::Int
    is_target::Bool
end

@doc raw"""
Precompute the monomial part of the stochastic lower-order coupling formula for one
target exponent. Word-dependent shuffle entries are applied separately.

The `β` sum enumerates `0 ≺ β ⪯ γ`. With the additive constant removed, `R` has no
degree-zero stochastic coefficient, so the transport is degree-triangular again: the
parametrisation exponent `γ + eᵢ - β` has total degree at most `|γ|`.
"""
function _lower_order_coupling_terms(
        mset::Multiindices.MultiindexSet{NVAR},
        gamma::SVector{NVAR, Int}
) where {NVAR}
    gamma_degree = sum(gamma)
    candidate_indices = Multiindices.indices_in_box_with_bounded_degree(
        mset, gamma, 1, gamma_degree + 1)
    gamma_id = Multiindices.find_in_set(mset, gamma)::Int
    coupling_terms = StochasticLowerOrderCouplingTerm[]
    sizehint!(coupling_terms, length(candidate_indices) * NVAR)
    for beta_id in candidate_indices
        beta = mset[beta_id]
        for component in 1:NVAR
            parametrisation_exponent = SVector{NVAR, Int}(ntuple(
                i -> gamma[i] - beta[i] + (i == component), Val(NVAR)))
            parametrisation_id = Multiindices.find_in_set(mset, parametrisation_exponent)
            # With `|β| >= 1` the exponent has degree `|γ| + 1 - |β| <= |γ|`, so a
            # downward-closed set always represents it. A set that is not
            # downward-closed can still fall through here.
            parametrisation_id === nothing && continue
            push!(coupling_terms,
                StochasticLowerOrderCouplingTerm(
                    beta_id,
                    component,
                    parametrisation_id,
                    gamma[component] - beta[component] + 1,
                    beta_id == gamma_id
                ))
        end
    end
    return coupling_terms
end

function _lower_order_coupling_term_table(mset::Multiindices.MultiindexSet)
    return [_lower_order_coupling_terms(mset, gamma) for gamma in mset]
end

"""
    _target_word(word_set, target_word_id) -> (; id, prefix_id, letter)

Decompose a target word into its prefix and final letter, once. Callers build
this in the target-word loop and thread it down, so the decomposition happens
once per target word rather than once per monomial.
"""
@inline function _target_word(word_set, target_word_id::Int)
    prefix_word_id, letter = Words.differentiate(word_set, target_word_id)
    return (;
        id = target_word_id,
        prefix_id = Int(prefix_word_id),
        letter = Int(letter)
    )
end

"""
    DecodedCouplingEntry

One shuffle entry for a target word's prefix, resolved against the word set.

All fields depend on the target word but not on the monomial. The stochastic
solver therefore decodes these entries once per target word and replays them
through the inner monomial loop.

`multiplier` is the shuffle count as a `Float64`: it only ever scales a floating
coefficient, and on long word sets it exceeds `Int64` (the plan is then rebuilt with
`Int128`/`BigInt` counters by `_solver_shuffle_plan`; the `Int(…)` conversion this replaced
threw `InexactError` at b(64, 72) on the six-mass chain). Below 2^53 it is the
same number, so the solves that worked before are unchanged to the bit.
"""
struct DecodedCouplingEntry
    parametrisation_word_id::Int
    reduced_word_id::Int
    multiplier::Float64
    is_current_word_pair::Bool
end

"""
    _decode_coupling_entries!(destination, word_set, shuffle_plan, target)

Resolve the prefix shuffle entries for `target` into the reusable
`destination` buffer. Entries whose reattached reduced word is absent from the
word set are discarded here rather than re-tested for every monomial.
"""
function _decode_coupling_entries!(
        destination::Vector{DecodedCouplingEntry},
        word_set,
        shuffle_plan,
        target
)
    empty!(destination)
    prefix_word_id = target.prefix_id
    letter = target.letter
    for entry in entries_for(shuffle_plan, prefix_word_id)
        parametrisation_word_id = Int(entry.factor_indices[1])
        reduced_prefix_id = Int(entry.factor_indices[2])
        reduced_word_id = Words.child_id(
            word_set, reduced_prefix_id, letter)
        iszero(reduced_word_id) && continue
        push!(destination,
            DecodedCouplingEntry(
                parametrisation_word_id,
                Int(reduced_word_id),
                Float64(entry.multiplier),
                # `I = ∅, M = P`: `W` at the empty word, `R` at the current word `Pℓ` —
                # the unknown endpoint. Used to recognise the master-border column.
                parametrisation_word_id == Words.EMPTY_WORD_ID &&
                    reduced_prefix_id == prefix_word_id
            ))
    end
    return destination
end

# Accumulate one decoded shuffle entry into the transport block. The formula
# this contributes a single term of is documented on
# `_compute_lower_order_couplings!` below, which is what callers reach for.
@inline function _accumulate_decoded_coupling_entry!(
        accumulator,
        entry::DecodedCouplingEntry,
        W,
        R,
        coupling_terms,
        active_coefficients,
        active_reduced_words,
        include_current_known_rows::Bool
)
    parametrisation_word_id = entry.parametrisation_word_id
    reduced_word_id = entry.reduced_word_id
    current_word_pair = entry.is_current_word_pair
    # `reduced_word_id` is fixed for the whole loop below, so when `R` is structurally
    # empty at that word every iteration is dead and `iszero(reduced_value)` would
    # rediscover the same emptiness once per coupling term. One test replaces all of
    # them, and `false` is a guarantee, so this cannot drop a live term.
    @inbounds active_reduced_words[reduced_word_id] || return nothing
    for coupling_term in coupling_terms
        current_endpoint = current_word_pair && coupling_term.is_target
        current_endpoint && !include_current_known_rows && continue
        reduced_value = R.coefficients[
            coupling_term.component, coupling_term.beta_id, reduced_word_id]
        iszero(reduced_value) && continue
        count = entry.multiplier * coupling_term.derivative_multiplier
        factor = count * reduced_value
        iszero(factor) && continue
        for k in axes(W.coefficients, 2)
            active_coefficients[
                k,
                coupling_term.parametrisation_id,
                parametrisation_word_id
            ] || continue
            axpy!(
                factor,
                @view(W.coefficients[
                    :, k, coupling_term.parametrisation_id,
                    parametrisation_word_id]),
                @view(accumulator[:, k])
            )
        end
    end
    return nothing
end

@doc raw"""
    _compute_lower_order_couplings!(accumulator, decoded_entries, W, R,
        coupling_terms, active_coefficients, active_reduced_words;
        include_current_known_rows=false)

Compute the cached raw lower-order coupling block

```math
T^{(\ell)}_{\gamma,P} =
\sum_i \sum_{0\prec\beta\preceq\gamma}
(\gamma_i-\beta_i+1)
\sum_{P\in I\mathbin{\sqcup\mkern-3mu\sqcup}M}\operatorname{sh}(P;I,M)
W_{\gamma+e_i-\beta,I}R_{i,\beta,M\ell}.
```

The `β` sum excludes `β = 0`, because additive forcing is represented by the
noise-scale coordinate and every diffusion field vanishes at the origin.

Setting `include_current_known_rows=true`
admits the current endpoint after its unknown master rows have been cleared,
allowing prescribed external rows to contribute without inserting the unknown
master coefficient.

Combinatorial plans are validated when constructed. Replay assumes their
stored multiplicities are valid.

`decoded_entries` is produced by `_decode_coupling_entries!`, which the solve
traversal calls once per target word into `cache.buffers`. Taking the decoded
entries rather than the target word is what keeps this path free of lookups and
of allocation; it is the only shape this kernel offers.
"""
@inline function _compute_lower_order_couplings!(
        accumulator,
        decoded_entries::AbstractVector{DecodedCouplingEntry},
        W,
        R,
        coupling_terms,
        active_coefficients,
        active_reduced_words;
        include_current_known_rows::Bool = false
)
    fill!(accumulator, zero(eltype(accumulator)))
    for entry in decoded_entries
        _accumulate_decoded_coupling_entry!(
            accumulator,
            entry,
            W,
            R,
            coupling_terms,
            active_coefficients,
            active_reduced_words,
            include_current_known_rows
        )
    end
    return accumulator
end
