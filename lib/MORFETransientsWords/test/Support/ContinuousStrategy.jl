# =============================================================================
# `Continuous` — the resummed coefficient evaluator, a test oracle
# =============================================================================
#
# The strategy `src/Evaluation/Evaluate.jl` carried until S2, verbatim, on the engine in
# `Continuous/`: it extends `Evaluation._evaluate`, so `evaluate_trajectory(…; strategy =
# Continuous(8))` runs as it did. Dense `MultilinearMap` models only (the FEM path was deleted).

@doc raw"""
    Continuous(level = 8; model)

The resummed coefficient evaluator: propagate the coefficient processes
`Ŵ_γ(t) = Σ_I W_{γ,I} J_I(0,t)` themselves, so the word axis is integrated away rather
than carried, and reconstruct `U(t) = Σ_γ Ŵ_γ(t) y(t)^γ`.

`level` is the Horner truncation level of the step's exponential, `L` in
[`propagate_coefficients`](@ref); `8` is the value both pages that used this evaluator ran.

The resummed transport reads the level-1 words of `R` (it collapses `Σ_M R_{β,M·ℓ} J_M` to its
`M = ∅` term), and the reduced path `z` is integrated by `integrate_reduced` with the same part
([`level_one_part`](@ref)) over the whole horizon, one window.

`Trajectory.signatures` is `nothing` for this strategy: a signature history
is computed, because `integrate_reduced` produces the pair, but nothing in the
reconstruction reads it, and returning it would invite a caller to contract against a word
axis this evaluator has already summed.
"""
struct Continuous{M} <: Evaluation.EvaluationStrategy
    level::Int
    model::M                         # the full-order model `CoefficientOperators` is built from
end

function Continuous(level::Integer = 8; model = nothing)
    level >= 1 || throw(ArgumentError(
        "`level` is the Horner truncation level of the coefficient step and must be at " *
        "least 1; got $level."))
    return Continuous(Int(level), model)
end

function Evaluation._evaluate(
        strategy::Continuous, W, R, increments, y0, dt, times, driver_id, seed)
    model = strategy.model
    model === nothing && throw(ArgumentError(
        "`Continuous` needs the full-order model (`Continuous(level; model)`): `CoefficientOperators` " *
        "is built from it. `Windowed` and `Propagated` read the chart alone."))

    # The reduced path, by the same call the contraction evaluator makes. `integrate_reduced`
    # and not `integrate_reduced_trajectory`: the two are equal in exact arithmetic, and the
    # pages whose numbers this has to reproduce ran the former.
    cache = IntegrationCache(W, R)
    z, _ = integrate_reduced(level_one_part(R), y0, increments, cache)

    # `CoefficientOperators`' own refusals — an FEM model it cannot build dense channel
    # operators for — are left to propagate with their own reasons. Wrapping them would replace a message that names
    # the model with one that names this function.
    ops = CoefficientOperators(model, W, R)
    coefficient_cache = CoefficientPropagationCache(ops, W)
    history = propagate_coefficients(
        ops, initial_coefficients(W), increments, coefficient_cache;
        level = strategy.level)
    states = reconstruct_from_coefficients(ops, history, z, coefficient_cache)

    return _trajectory(
        times, z, states, nothing,
        strategy,
        (; driver_id, seed, dt, level = strategy.level))
end
