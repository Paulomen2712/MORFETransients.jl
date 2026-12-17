# =============================================================================
# The right-hand side of one stochastic coefficient slot
# =============================================================================
#
# Given a target `(monomial γ, word I)`, what does the rest of the expansion contribute
# to its right-hand side? Three sources, added in this order:
#
#   drift     the deterministic linear operator and nonlinear terms, evaluated over
#             factorisations of γ whose word factors shuffle to I
#   noise     per Brownian letter, the linear / nonlinear parts of that
#             letter's diffusion field, credited to the word obtained by appending
#             the letter
#   transport the lower-order coupling replay, which lives in `LowerOrderCouplings.jl`
#
# Which of drift or noise applies is decided once, by the target word's final letter.
# The nonlinear accumulation both branches reach for is in `Assembly.jl`: this file
# composes contributions, it does not enumerate factorisations.
#
# `B` is applied exactly once, to the transport block, at the end of the predecoded
# method -- not by the coupling helper, which returns a raw model-coordinate block.

function add_full_order_noise_coefficient!(
        result,
        model::StochasticFullOrderModel,
        W::StochasticParametrisation,
        monomial_id::Int,
        prefix_word_id::Int,
        letter::Int,
        cache
)
    base = deterministic_model(model)
    noise = load_contribution(model, letter)
    fill!(cache.buffers.linear_force, zero(eltype(cache.buffers.linear_force)))
    for derivative_order in cache.plans.noise_linear_orders[letter]
        mul!(
            cache.buffers.linear_force,
            noise.linear_terms[derivative_order],
            _coefficient(W, derivative_order, monomial_id, prefix_word_id),
            one(eltype(cache.buffers.linear_force)),
            one(eltype(cache.buffers.linear_force))
        )
    end
    add_force_to_deterministic_rhs!(result, cache.buffers.linear_force, base)
    _add_nonlinear_force!(
        result, cache.plans.noise_nonlinear_term_caches[letter],
        base, W, monomial_id,
        prefix_word_id, cache)
    return result
end

@doc raw"""
    _assemble_stochastic_rhs_predecoded!(q, model, W, R, monomial_id, target,
                                         decoded_coupling_entries, cache)

For `L = P * ell`, assemble only the known right-hand side

```math
q_{\gamma,L} = [F_\ell(W)]_{\gamma,P}
               - B T^{\mathrm{known},(\ell)}_{\gamma,P}.
```

The lower-order coupling helper returns a raw model-coordinate block; `B` is
applied exactly once in this method.

`decoded_coupling_entries` is decoded once per target word by the solve traversal
rather than per monomial, which is why this method takes it rather than the cache
it lives in.
"""
function _assemble_stochastic_rhs_predecoded!(
        result,
        model::StochasticFullOrderModel,
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        monomial_id::Int,
        target,
        decoded_coupling_entries,
        cache;
        include_current_known_rows::Bool = false
)
    fill!(result, zero(eltype(result)))
    # Decomposed once per target word by `_target_word`, which also carries the
    # prefix guard.
    prefix_word_id = target.prefix_id
    letter = target.letter
    base = deterministic_model(model)

    if letter == 0
        # The drift branch inline. It was a two-statement function behind a one-caller
        # name that re-extracted `deterministic_model(model)` -- which this file needs
        # three times per slot anyway, so it is taken once above instead.
        stochastic_A!(result, _coefficient(W, monomial_id, prefix_word_id), base)
        _add_nonlinear_force!(
            result, cache.plans.drift_nonlinear_term_caches, base, W,
            monomial_id, prefix_word_id, cache)
    else
        add_full_order_noise_coefficient!(
            result, model, W, monomial_id, prefix_word_id, letter, cache)
    end
    _compute_lower_order_couplings!(
        cache.buffers.raw_transport,
        decoded_coupling_entries,
        W.poly,
        R.poly,
        cache.plans.lower_order_coupling_terms[monomial_id],
        cache.activity.active_coefficients,
        cache.activity.active_reduced_words;
        include_current_known_rows
    )
    subtract_stochastic_B!(
        result, cache.buffers.raw_transport, cache.buffers.transport_top, base)
    return result
end
