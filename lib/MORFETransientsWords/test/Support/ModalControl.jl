# =============================================================================
# The row-A control: the modal-truncated propagated evaluator with the feedback online
# =============================================================================
#
# The derivation is below. `nonlinear_feedback = false` is row A of the three-row
# ablations (deterministic MORFE + k linear slave pairs); `true` is A⁺, the feedback evaluated
# online on the physical vector. `src/`'s evaluator is `Integrated`, which equals A⁺ up
# to `O(|q|²)`; these are the controls it is measured against.
#
# `Continuous/Propagate.jl` carries every resummed coefficient `Ŵ_γ ∈ ℂ^{pn}`, one process per
# monomial. This file carries ONE physical vector instead — the slaves' off-graph content
# `D(t) = Û(t) − W(y(t), 1)` — in the modal coordinates of `k` resolved companion pairs,
# `q = X_sᴴ B D ∈ ℂ^{2k}`, and reconstructs `U = W(y, 1) + Y_s q` on the output rows only.
#
# # The equation it integrates
#
# `Û = Σ_γ Ŵ_γ y^γ` satisfies `B dÛ = Σ_ℓ F_ℓ(Û) ∘ dZ^ℓ` (the coefficient equation
# contracted against `y^γ`; the transport `T̂` and `d(y^γ)` cancel exactly), and the graph
# satisfies the deterministic invariance `B ∂_yW(y,1) R_0(y) = F_0(W(y,1))`, so with
# `dy = R(y)·dZ`
#
#     dD = B⁻¹[F_0(W + D) − F_0(W)] dt + Σ_{ℓ≥1} [B⁻¹F_ℓ(W + D) − ∂_yW(y,1) R_ℓ(y)] ∘ dB^ℓ .
#
# Projected on the resolved pairs with `X_sᴴ B Y_s = I`, `X_sᴴ B B⁻¹ A Y_s = Λ_s`:
#
#     q_{n+1} = e^{ΛΔt} q_n + φ₁(ΛΔt) · X_sᴴ B { B⁻¹[N(U_n) − N(W_n)] Δt
#                                          + Σ_ℓ [B⁻¹F_ℓ(U_n) − ∂_yW(y_n) R_ℓ(y_n)] ΔB^ℓ }
#
# with `U_n = W_n + Y_s q_n`, `W_n = W(y_n, 1)`, `N = F_0 − A` the drift's nonlinear part,
# and the braced kick read on the **trapezoid** — at the start and at a predicted end,
# averaged — which is the Stratonovich reading `Step.jl` takes for the coefficient forcing
# and `ReducedPropagation.jl`'s Heun stage takes for `y`; the exponential on the linear
# part is exact, as in `ModalClosure.jl`.
#
# For an additive channel `F_ℓ = G σ` the kick is `X_sᴴ (B B⁻¹ G σ − B ∂_yW R_ℓ) ΔB`: the
# load's slave content minus the graph's curvature kick — which for a linear graph IS the
# `LinearModalClosure` step, its γ = 0 special case. For a multiplicative channel
# `F_ℓ(U) = −εK_p U` the kick reads the state through one sparse matvec. The nonlinear
# drift feedback `N(U) − N(W)` is what the second-order words `(g,g)` carry on a restarted
# chart; here it is evaluated on the physical vector, at the model's own nonlinearity, by
# the same `evaluate_nonlinear_terms!` the full-order reference uses — so an FEM term needs
# no dense `MultilinearMap` (D-18: `evaluate_term!` on a state vector is what MORFE provides).
#
# # Where it agrees with `Continuous`, and where it cannot (D-17)
#
# With `k` = every companion pair, `q` is a similarity transform of `D` and the step above
# is the coefficient step in a different order — EXCEPT for two named differences:
#   1. `Continuous` truncates the nonlinear feedback `[N(Û)]^∧` at the monomial degree `p`
#      of the coefficient array (products whose total degree exceeds `p` are dropped);
#      this evaluator evaluates `N(W + D)` on the vector, untruncated. Exact agreement
#      therefore needs a model with no nonlinear feedback of the word content: a linear
#      drift, or an amplitude at which the degree-`(p+1)` products are below round-off.
#   2. `Continuous` keeps the noise channels' linear parts `L_ℓ ΔB^ℓ` inside the truncated
#      exponential of the frozen `K_n`; here they are in the frozen kick. For an additive
#      channel `L_ℓ = 0` and the two coincide; for a multiplicative one they differ at
#      `O(ΔB²)` per step — two consistent integrators of one SDE, not one arithmetic.
# `test/Propagation/test_modal_propagation.jl` measures both statements.
#
# # Cost
#
# Per step: the graph `W(y_n, 1)` on every row it is needed on (`nmon × pn` for the
# nonlinear feedback and the curvature kick; output rows only when the model is linear and
# additive), one nonlinear evaluation per channel that has one, `2k` exponentials cached per
# `Δt`, and a `(2k × pn)` projection. No dense `pn × pn` operator, no coefficient array,
# no signature. `Λ_s`, `Y_s`, `X_sᴴ B` are the closure's data (`LinearModalClosure` takes
# the same four arrays).

"""
The buffers of one modal propagation, sized once.
"""
struct ModalPropagationCache{T}
    graph::Matrix{T}            # (pn, nmon): the empty-word slice, one column per monomial
    monomials::Vector{T}
    dmonomials::Vector{T}
    powers::Vector{Vector{T}}
    state::Matrix{T}            # (n, ORD): U_n = W_n + Y_s q_n
    graph_state::Matrix{T}      # (n, ORD): W_n
    kick::Matrix{T}             # (n, ORD): the accumulated B⁻¹(…)·Δ at the start
    kick_next::Matrix{T}        # (n, ORD): the same at the predicted end
    graph_next::Matrix{T}       # (n, ORD): W_{n+1}
    state_next::Matrix{T}       # (n, ORD): the predicted U_{n+1}
    block::Matrix{T}            # (n, ORD): scratch
    force::Vector{T}            # n
    force_graph::Vector{T}      # n
    solved::Vector{T}           # n: B_p⁻¹ force
    fields::Matrix{T}           # (NVAR, channels): R(y_n)
    signature::Vector{T}
    reduced_cache::PolynomialCache{T}
    increment::Vector{T}
    projected::Vector{T}        # 2k
    exponentials::Dict{Float64, Tuple{Vector{ComplexF64}, Vector{ComplexF64}}}
end

function ModalPropagationCache(
        ::Type{T}, W::StochasticParametrisation, R::StochasticReducedDynamics,
        modes::ModalSubspace) where {T}
    C = W.poly.coefficients
    n, ord, nmon = size(C, 1), size(C, 2), size(C, 3)
    channels = word_set(W.poly).noise_count + 1
    nvar = size(R.poly.coefficients, 1)
    graph = Matrix{T}(reshape(C[:, :, :, EMPTY_WORD_ID], n * ord, nmon))
    powers = [Vector{T}(undef, Int(e) + 1) for e in W.poly.max_exponents]
    return ModalPropagationCache{T}(
        graph, Vector{T}(undef, nmon), Vector{T}(undef, nmon), powers,
        Matrix{T}(undef, n, ord), Matrix{T}(undef, n, ord), Matrix{T}(undef, n, ord),
        Matrix{T}(undef, n, ord), Matrix{T}(undef, n, ord), Matrix{T}(undef, n, ord),
        Matrix{T}(undef, n, ord), Vector{T}(undef, n), Vector{T}(undef, n), Vector{T}(undef, n),
        Matrix{T}(undef, nvar, channels), unit_signature(T, word_set(R.poly)),
        PolynomialCache(T, R.poly), Vector{T}(undef, channels),
        Vector{T}(undef, length(modes)),
        Dict{Float64, Tuple{Vector{ComplexF64}, Vector{ComplexF64}}}())
end

"""
    graph_state!(out, cache, y) -> out

`W(y, 1)`: the empty-word slice contracted against the monomials of `y`, into the `(n, ORD)`
block `out`.
"""
function graph_state!(out::AbstractMatrix, cache::ModalPropagationCache, mset, y::AbstractVector)
    fill_monomials!(cache.monomials, cache.powers, mset, y)
    mul!(vec(out), cache.graph, cache.monomials)
    return out
end

"""
    graph_derivative!(out, cache, mset, y, v) -> out

`∂_yW(y, 1)·v = Σ_γ W_{γ,∅} Σ_i v_i γ_i y^{γ − e_i}` into `out`. `cache.powers` must hold
the powers of `y` — call [`graph_state!`](@ref) first.
"""
function graph_derivative!(
        out::AbstractMatrix, cache::ModalPropagationCache, mset, y::AbstractVector,
        v::AbstractVector)
    T = eltype(cache.dmonomials)
    powers = cache.powers
    @inbounds for (m, exponent) in enumerate(mset.exponents)
        value = zero(T)
        for i in eachindex(y)
            e = exponent[i]
            (e == 0 || iszero(v[i])) && continue
            product = T(e) * T(v[i])
            for j in eachindex(y)
                product *= powers[j][exponent[j] + 1 - (j == i ? 1 : 0)]
            end
            value += product
        end
        cache.dmonomials[m] = value
    end
    mul!(vec(out), cache.graph, cache.dmonomials)
    return out
end

function _modal_exponentials!(cache::ModalPropagationCache, modes::ModalSubspace, dt::Real)
    return get!(cache.exponentials, Float64(dt)) do
        x = modes.values .* Float64(dt)
        (exp.(x), _phi1.(x))
    end
end

# `B⁻¹ force` added into the top slice of `block` (the lower slices of `B` are identities);
# `solved` is a caller-owned buffer, so the solve allocates nothing per step.
@inline function _add_inverse_mass_force!(block, force, factorisation, ord, solved)
    ldiv!(solved, factorisation, force)
    @views block[:, ord] .+= solved
    return block
end

@doc raw"""
    propagate_modal!(states, q_history, W, R, model, modes, y0, increments, cache;
                     rows = nothing, mass_factorisation, max_degree, nonlinear_orders)
        -> (z, q_history, states)

The modal-truncated propagated evaluator. `states` is `(length(rows), ORD, n_steps + 1)`
(`rows = nothing` reconstructs every row); `q_history` is `(2k, n_steps + 1)`. The reduced
path `z` is `integrate_reduced_trajectory!`'s (exponential step, no signature).
"""
function propagate_modal!(
        states::AbstractArray{<:Number, 3},
        q_history::AbstractMatrix,
        W::StochasticParametrisation{ORD, NVAR},
        R::StochasticReducedDynamics,
        model::StochasticFullOrderModel,
        modes::ModalSubspace,
        y0::AbstractVector,
        increments::AbstractMatrix{<:Number},
        cache::ModalPropagationCache,
        reduced_cache::IntegrationCache;
        rows = nothing,
        q0 = nothing,
        nonlinear_feedback::Bool = true
) where {ORD, NVAR}
    base = deterministic_model(model)
    n = model_dimension(model)
    mset = W.poly.multiindex_set
    n_steps = size(increments, 2)
    channels = word_set(W.poly).noise_count + 1
    n_out = rows === nothing ? n : length(rows)
    size(states) == (n_out, ORD, n_steps + 1) || throw(DimensionMismatch(
        "`states` is $(size(states)); expected $((n_out, ORD, n_steps + 1))."))
    size(q_history) == (length(modes), n_steps + 1) || throw(DimensionMismatch(
        "`q_history` is $(size(q_history)); expected $((length(modes), n_steps + 1))."))
    external_offset = NVAR - W.external_system_size

    # The reduced path first, whole, with the level-1 part of `R` — the part the transport
    # below reads (`level_one_part`): `R` does not read the off-graph content, so `y` is the
    # same path `Continuous` integrates.
    z = Matrix{eltype(reduced_cache)}(undef, NVAR, n_steps + 1)
    integrate_reduced_trajectory!(z, level_one_part(R), y0, increments, reduced_cache)

    factorisation = lu(eltype(cache.state).(_stochastic_mass_matrix(base)))
    degrees_drift = unique(Int[term.deg for term in base.nonlinear_terms])
    degrees_noise = [unique(vcat(1, Int[term.deg
                                        for term in model.diffusions[l].nonlinear_terms]))
                     for l in 1:(channels - 1)]
    T = eltype(cache.state)
    q = q0 === nothing ? zeros(T, length(modes)) : Vector{T}(q0)
    q_history[:, 1] .= q
    y = Vector{T}(undef, NVAR)
    state_tuple(block) = ntuple(o -> @view(block[:, o]), Val(ORD))

    # **The kick is read on the trapezoid, not at the interval's start.** The curvature
    # kick `∂_yW(y)·R_ℓ(y) ΔB` and a state-dependent `F_ℓ(U) ΔB` are noise terms whose
    # coefficient moves with the state inside the step; a left-endpoint reading converges
    # to the Itô solution — measured on the cubic chain as a gap to `Continuous` of 1.8e-2
    # that scaled with σ² and κ, was independent of Δt and of y₀, and vanished for the
    # linear graph. `Step.jl` makes the same point for the coefficient forcing and averages
    # it over a predictor; so does `integrate_reduced!`'s Heun stage. Predictor against the
    # start reading, corrector against the average of the start and the predicted end.
    function kick!(kick, state, graph, y_here)
        fill!(kick, zero(T))
        external_here = @view y_here[(external_offset + 1):NVAR]
        if nonlinear_feedback && !isempty(degrees_drift)
            fill!(cache.force, zero(T))
            fill!(cache.force_graph, zero(T))
            for d in degrees_drift
                evaluate_nonlinear_terms!(
                    cache.force, base, d, state_tuple(state), external_here)
                evaluate_nonlinear_terms!(
                    cache.force_graph, base, d, state_tuple(graph), external_here)
            end
            cache.force .-= cache.force_graph
            cache.force .*= cache.increment[1]
            _add_inverse_mass_force!(kick, cache.force, factorisation, ORD, cache.solved)
        end
        evaluate_with_signatures!(
            cache.fields, R, y_here, cache.signature, cache.reduced_cache)
        for l in 1:(channels - 1)
            db = cache.increment[l + 1]
            iszero(db) && continue
            fill!(cache.force, zero(T))
            for d in degrees_noise[l]
                evaluate_load_force_terms!(
                    cache.force, model, l, d, state_tuple(state), external_here)
            end
            cache.force .*= db
            _add_inverse_mass_force!(kick, cache.force, factorisation, ORD, cache.solved)
            graph_derivative!(
                cache.block, cache, mset, y_here, @view(cache.fields[:, l + 1]))
            kick .-= cache.block .* db
        end
        return kick
    end

    y_next = Vector{T}(undef, NVAR)
    q_predicted = similar(q)
    for step in 1:(n_steps + 1)
        y .= @view z[:, step]
        # W_n and U_n = W_n + Y_s q_n
        graph_state!(cache.graph_state, cache, mset, y)
        cache.state .= cache.graph_state
        mul!(vec(cache.state), modes.right, q, one(T), one(T))
        if rows === nothing
            @views states[:, :, step] .= cache.state
        else
            @views states[:, :, step] .= cache.state[rows, :]
        end
        step > n_steps && break

        dt = real(increments[1, step])
        @inbounds for c in 1:channels
            cache.increment[c] = T(increments[c, step])
        end
        E, Φ = _modal_exponentials!(cache, modes, dt)
        # predictor: the kick at the interval's start
        kick!(cache.kick, cache.state, cache.graph_state, y)
        mul!(cache.projected, modes.projector, vec(cache.kick))
        @inbounds for j in eachindex(q)
            q_predicted[j] = E[j] * q[j] + Φ[j] * cache.projected[j]
        end
        # corrector: the kick at the predicted end, averaged with the start's
        y_next .= @view z[:, step + 1]
        graph_state!(cache.graph_next, cache, mset, y_next)
        cache.state_next .= cache.graph_next
        mul!(vec(cache.state_next), modes.right, q_predicted, one(T), one(T))
        kick!(cache.kick_next, cache.state_next, cache.graph_next, y_next)
        cache.kick .= (cache.kick .+ cache.kick_next) ./ 2
        mul!(cache.projected, modes.projector, vec(cache.kick))
        @inbounds for j in eachindex(q)
            q[j] = E[j] * q[j] + Φ[j] * cache.projected[j]
        end
        q_history[:, step + 1] .= q
    end
    return z, q_history, states
end

"""
    propagate_modal(W, R, model, modes, y0, increments; rows = nothing) -> (z, q, states)

Allocating form of [`propagate_modal!`](@ref).
"""
function propagate_modal(W::StochasticParametrisation{ORD}, R::StochasticReducedDynamics,
        model::StochasticFullOrderModel, modes::ModalSubspace, y0::AbstractVector,
        increments::AbstractMatrix{<:Number}; rows = nothing, q0 = nothing,
        nonlinear_feedback::Bool = true) where {ORD}
    T = promote_type(eltype(W), eltype(R), eltype(modes.right), ComplexF64)
    cache = ModalPropagationCache(T, W, R, modes)
    reduced_cache = IntegrationCache(T, W, R)
    n_out = rows === nothing ? size(W.poly.coefficients, 1) : length(rows)
    states = Array{T, 3}(undef, n_out, ORD, size(increments, 2) + 1)
    q_history = Matrix{T}(undef, length(modes), size(increments, 2) + 1)
    return propagate_modal!(states, q_history, W, R, model, modes, y0, increments, cache,
        reduced_cache; rows, q0, nonlinear_feedback)
end
