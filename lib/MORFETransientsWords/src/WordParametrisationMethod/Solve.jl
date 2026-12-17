# =============================================================================
# The bordered solve of one coefficient slot
# =============================================================================
#
# One `(monomial, word)` slot from start to finish, as against `SolveTraversal.jl`'s
# which slots to visit and in what order. The right-hand side arrives assembled; what
# happens here is the projected bordered system, the resonance-target selection that
# decides its shape, and the bookkeeping that records what was written.
#
# Two of the three exits write no coefficient: a slot the per-monomial word truncation
# excludes, and a slot whose right-hand side is identically zero, both leave the slot
# exactly zero and marked inactive. Only the third reaches `solve_stochastic_pair!`.

function _solve_B!(result, rhs, cache::StochasticSolveCache)
    result .= rhs
    last_order = size(rhs, 2)
    ldiv!(cache.border.mass_factorisation, @view(result[:, last_order]))
    return result
end

@doc raw"""
    solve_stochastic_pair!(
        W_coefficient, R_coefficient, q, S, factorisation, cache)

Solve the projected bordered equations

```math
B W + B Y_S R_S = q,\qquad X_S^* B W = 0.
```

The caller clears the reduced-dynamics master rows before assembling the
right-hand side; prescribed external reduced rows are preserved.

Returns nothing. Whether a slot was solved at all is decided by the callers --
a truncated slot and a zero right-hand side both short-circuit before reaching
here -- so there is no outcome for this function to report.

`monomial` and `word` only name the slot in the error below; the traversal passes the
exponent vector and the word, a single-slot caller may pass nothing.

# The missing-factorisation guard is an error, not an `@assert`

A non-empty `targets` with no bordered factorisation is an internal inconsistency
between `_stochastic_solve_selection` (which returns both) and the border cache: the
pair has resonance targets and no way to solve for them. `@assert` is elided under
`--check-bounds=no` / `-O3`, which is exactly the flag set of a long record run; elided,
the code below would index a `nothing` — or, in a refactor that guarded it, write zeros
into `R` at the resonant slot and let the chart absorb master content, a wrong answer
with no error. It is therefore a plain `throw`.
"""
function solve_stochastic_pair!(
        W_coefficient,
        R_coefficient,
        rhs,
        targets,
        resonance_factorisation,
        cache::StochasticSolveCache;
        monomial = nothing,
        word = nothing
)
    if isempty(targets)
        _solve_B!(W_coefficient, rhs, cache)
        return nothing
    end

    resonance_factorisation === nothing && throw(ArgumentError(
        "The slot" *
        (monomial === nothing ? "" : " at monomial $(monomial)") *
        (word === nothing ? "" : " and word $(word)") *
        " has $(length(targets)) resonance target(s) $(collect(targets)) but no bordered " *
        "factorisation to solve them with. `_stochastic_solve_selection` returned targets " *
        "the border cache never factorised — an internal inconsistency, not a user input; " *
        "solving on would leave `R` zero at a resonant slot and write its master content " *
        "into the chart."))
    n_active = length(targets)
    reduced_solution = @view cache.buffers.reduced_solution[1:n_active]
    for (row, target) in enumerate(targets)
        reduced_solution[row] = dot(
            @view(cache.border.left_state_modes[:, :, target]), rhs)
    end
    ldiv!(resonance_factorisation, reduced_solution)

    _solve_B!(W_coefficient, rhs, cache)
    for (source, target) in enumerate(targets)
        W_coefficient .-= reduced_solution[source] .*
                          (@view cache.border.master_state_modes[:, :, target])
        R_coefficient[target] = reduced_solution[source]
    end
    return nothing
end

@doc raw"""
    _stochastic_solve_selection(monomial_id, target, cache) -> (targets, factorisation)

Choose the resonance target set `S` for one `(monomial, word)` slot.

**The deterministic resonance set decides which monomials border, at every word**: a
resonant monomial's master content is written into `R` at the word it was reached by, and a
non-resonant one writes nothing to `R` anywhere. MORFE's graph style flags every master row
for nonlinear monomials; its linear and external unit monomials follow the seed rules.
Normal-form style flags only the resonant slots and leaves the rest in the chart. That choice
is the caller's `resonance_set`, here as everywhere — with one exception,
the [`MasterSet`](@ref) solve: at every word carrying an input letter the slot
borders on **every** master row, so the kept band's letter content is in `R` at every monomial
and `W` keeps only its tail there (the conjugate master rows of a parametric letter included).
"""
@inline function _stochastic_solve_selection(
        monomial_id::Int,
        target,
        cache::StochasticSolveCache
)
    if !isempty(cache.border.kept_letter_words) && cache.border.kept_letter_words[target.id]
        return (cache.border.kept_targets, cache.border.kept_factorisation)
    end
    return (
        cache.border.resonance_targets[monomial_id],
        cache.border.resonance_factorisations[monomial_id]
    )
end

function _update_coefficient_activity!(
        cache::StochasticSolveCache,
        W_coefficient,
        monomial_id::Int,
        target_word_id::Int
)
    retained = _slot_is_retained(cache, monomial_id, target_word_id)
    for derivative_order in axes(W_coefficient, 2)
        cache.activity.active_coefficients[
            derivative_order,
            monomial_id,
            target_word_id
        ] = retained && !is_zero_coefficient(
            @view W_coefficient[:, derivative_order])
    end
    return nothing
end

"""
    _clear_truncated_coefficient!(W, R, monomial_id, target_word_id, cache)

Retire a `(monomial, word)` slot the per-monomial word truncation excludes,
leaving it exactly zero and marking it inactive. Master reduced rows are
cleared; **prescribed external rows are preserved** — they are inputs, not
results, and the truncation is a statement about what the solver computes. The
rule and its two prescriptions are stated once in `SolveTraversal.jl`.
"""
function _clear_truncated_coefficient!(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics{ROM},
        monomial_id::Int,
        target_word_id::Int,
        cache::StochasticSolveCache
) where {ROM}
    W_coefficient = _coefficient(W, monomial_id, target_word_id)
    fill!(W_coefficient, zero(eltype(W_coefficient)))
    R_coefficient = _coefficient(R, monomial_id, target_word_id)
    fill!(@view(R_coefficient[1:ROM]), zero(eltype(R_coefficient)))
    fill!(
        @view(cache.activity.active_coefficients[:, monomial_id, target_word_id]),
        false
    )
    return nothing
end

function solve_stochastic_coefficient!(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics{ROM},
        model::StochasticFullOrderModel,
        monomial_id::Int,
        target,
        cache::StochasticSolveCache
) where {ROM}
    if !_slot_is_retained(cache, monomial_id, target.id)
        _clear_truncated_coefficient!(
            W, R, monomial_id, target.id, cache)
        return false
    end
    # The single-slot entry point. The solve traversal does not use it: it decodes once
    # per target word and calls the predecoded method below. This one exists for callers
    # that drive one slot at a time — the unit tests for truncation clearing and for the
    # gauge — and it is kept because the alternative is every such caller hand-rolling the
    # decode step.
    _decode_coupling_entries!(
        cache.buffers.decoded_coupling_entries,
        W.poly.word_set,
        cache.plans.lower_order_coupling_shuffle_plan,
        target
    )
    return _solve_stochastic_coefficient_predecoded!(
        W, R, model, monomial_id, target,
        cache.buffers.decoded_coupling_entries, cache)
end

function _solve_stochastic_coefficient_predecoded!(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics{ROM},
        model::StochasticFullOrderModel,
        monomial_id::Int,
        target,
        decoded_coupling_entries,
        cache::StochasticSolveCache;
        memory_plan = nothing
) where {ROM}
    R_coefficient = _coefficient(R, monomial_id, target.id)
    # The current master endpoint is unknown. External rows remain prescribed and
    # may therefore participate in the known transport.
    fill!(@view(R_coefficient[1:ROM]), zero(eltype(R_coefficient)))
    _assemble_stochastic_rhs_predecoded!(
        cache.buffers.rhs,
        model,
        W,
        R,
        monomial_id,
        target,
        decoded_coupling_entries,
        cache;
        include_current_known_rows = true
    )
    W_coefficient = _coefficient(W, monomial_id, target.id)
    if is_zero_coefficient(cache.buffers.rhs) &&
       (memory_plan === nothing || !haskey(memory_plan.heads, (monomial_id, target.id)))
        fill!(W_coefficient, zero(eltype(W_coefficient)))
        fill!(
            @view(cache.activity.active_coefficients[:, monomial_id, target.id]),
            false
        )
        return false
    end

    targets, resonance_factorisation = _stochastic_solve_selection(
        monomial_id, target, cache)
    solve_stochastic_pair!(
        W_coefficient,
        R_coefficient,
        cache.buffers.rhs,
        targets,
        resonance_factorisation,
        cache;
        monomial = W.poly.multiindex_set.exponents[monomial_id],
        word = W.poly.word_set[target.id]
    )
    memory_plan === nothing ||
        _apply_memory_plan!(
            W_coefficient, R_coefficient, monomial_id, target.id, cache, memory_plan)
    # Recorded before the next monomial at this word reads `R` through the
    # coupling kernel.
    if any(!iszero, R_coefficient)
        cache.activity.active_reduced_words[target.id] = true
    end
    _update_coefficient_activity!(
        cache,
        W_coefficient,
        monomial_id,
        target.id
    )
    # `true` means a coefficient was written here. The two `false` returns above
    # are the slot being excluded by the truncation and the right-hand side
    # being identically zero; both leave the slot zero and inactive.
    return true
end
