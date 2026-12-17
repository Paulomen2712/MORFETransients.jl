module EvaluatorsReadWordsTests

# Which evaluators read the cross terms `W_{γ,I}`, `|γ| ≥ 1,
# `|I| ≥ 1`, and which cannot.
#
# Under `propagate_modal`, B ≡ C to the bit. That
# evaluator reads the empty-word slice `W(y, 1)` and the level-≤1 column of `R` and nothing
# else (its header: it integrates the physical off-graph vector `D = Û − W(y, 1)` on `k`
# pairs with the model's nonlinearity evaluated online), so zeroing the cross terms cannot
# change it. **B ≡ C and A⁺ ≡ C are properties of the evaluator, not results about the
# words.** This file proves it by perturbation: one cross term is moved by `+1.0` and the
# output of every evaluator is compared to the unperturbed one.
#
# What is asserted (chain fixture, `multiplicative = 0.3`, localised ground spring, the
# additive gust kept, `p = 3`, `Q = 4`):
#   1. `propagate_modal` is bit-identical under the perturbation;
#   2. `Windowed()`, one window, moves by more than 1e-6 — it contracts the chart against the
#      signature and reads every word (the restarted `Windowed(h)` inside the Gray–Wang window
#      went with the restart option);
#   3. `Continuous` — MEASURED, not presumed: its coefficient processes start from
#      `initial_coefficients(W) = W_{γ,∅}` (every iterated integral over a path of zero
#      length vanishes) and resum the tower online from the model and `R`, so the offline
#      `W_{γ,I}` are never read and the perturbation cannot move it either. A move of
#      `Continuous` was expected; the test records what the implementation does;
#   4. `propagate_modal` is bit-identical under `zero_cross_terms` and under
#      `deterministic_shadow(:full)` with the same `k` and `nonlinear_feedback = true` —
#      rows B ≡ C and A⁺ ≡ C by construction.

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector
using Printf

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

# A bounded-variation parametric path on letter 2 beside the Brownian gust on letter 1,
# in the `(channels, steps)` layout every evaluator reads: row 1 `dt`, row 2 the gust, row 3
# the parametric increment `ε Ẋ dt` with `Ẋ = 0.5 cos(3t)` (sup|Ẋ| = 0.5).
function chain_increments(n_steps, dt; seed = 7, rate = 0.5)
    brownian = brownian_matrix(n_steps, dt; seed)
    times = dt .* (0:(n_steps - 1))
    bv = reshape(rate .* cos.(3 .* times) .* dt, 1, :)
    return vcat(brownian, bv), rate
end

"A copy of `W` with one cross term `W_{γ,I}` moved by `delta` on every row of one order slice."
function perturbed_chart(W, monomial_id, word_id; delta = 1.0)
    Wp = deepcopy(W)
    coefficients(Wp)[:, 1, monomial_id, word_id] .+= delta
    return Wp
end

relative_move(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

@testset "E-1: which evaluators read the cross terms" begin
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    sol = chain_solution(chain; order = 3, word_degree = 4)
    W, R = sol.W, sol.R
    words = word_set(W)
    empty = WD.EMPTY_WORD_ID
    letter_p = Int(WD.child_id(words, empty, 2))          # the parametric letter's one-letter word
    z1 = monomial_id(sol.mset, SVector(1, 0, 0))          # γ = e₁: |γ| = 1 in the masters
    @test any(!iszero, @view coefficients(W)[:, 1, z1, letter_p])   # the cross term exists
    Wp = perturbed_chart(W, z1, letter_p)

    modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)   # k = all
    dt, n_steps = 0.00125, 800
    increments, rate = chain_increments(n_steps, dt)
    y0 = ComplexF64[0.02, 0.02, 1.0]

    # 1. propagate_modal: bit-identical under the perturbation
    _, q_c, states_c = propagate_modal(W, R, chain.model, modes, y0, increments)
    _, q_p, states_p = propagate_modal(Wp, R, chain.model, modes, y0, increments)
    @test states_p == states_c
    @test q_p == q_c
    println("  propagate_modal under W_{e1,(p)} += 1: max |ΔU| = ",
        maximum(abs, states_p .- states_c), " (bit-identical: ", states_p == states_c, ")")

    # 2. Windowed, one window: reads the words, moves by > 1e-6
    moves = Dict{Symbol, Float64}()
    for (name, strategy) in ((:global, Windowed()),)
        base = evaluate_trajectory(W, R, increments, y0; strategy, dt)
        pert = evaluate_trajectory(Wp, R, increments, y0; strategy, dt)
        moves[name] = relative_move(pert.states, base.states)
        @printf("  %-10s under W_{e1,(p)} += 1: relative move %.3e\n", String(name),
            moves[name])
        @test moves[name] > 1e-6
    end

    # 3. Continuous — measured. `initial_coefficients` reads the empty word only and the
    #    coefficient step reads the model and R; the offline cross terms are never read.
    base_cont = evaluate_trajectory(
        W, R, increments, y0; strategy = Continuous(8; model = chain.model), dt)
    pert_cont = evaluate_trajectory(
        Wp, R, increments, y0; strategy = Continuous(8; model = chain.model), dt)
    move_cont = relative_move(pert_cont.states, base_cont.states)
    @printf("  Continuous under W_{e1,(p)} += 1: relative move %.3e (bit-identical: %s)\n",
        move_cont, pert_cont.states == base_cont.states)
    @test pert_cont.states == base_cont.states
    @test move_cont < 1e-6     # the expected move (> 1e-6) does not happen: recorded, not presumed

    # 4. propagate_modal under zero_cross_terms (row B) and deterministic_shadow(:full) with
    #    feedback (row A⁺): the same object as row C, to the bit.
    b = zero_cross_terms(W, R)
    _, q_b, states_b = propagate_modal(b.W, b.R, chain.model, modes, y0, increments;
        nonlinear_feedback = true)
    @test states_b == states_c
    @test q_b == q_c
    a = deterministic_shadow(W, R; noise_column = :full)
    _, q_a, states_a = propagate_modal(a.W, a.R, chain.model, modes, y0, increments;
        nonlinear_feedback = true)
    @test states_a == states_c
    @test q_a == q_c
    println("  propagate_modal: B ≡ C: ", states_b == states_c, ";  A⁺ ≡ C: ", states_a ==
                                                                               states_c)

    # And the same statement with k < all (the master pair + one slave pair), so that the
    # tautology does not depend on the subspace being complete.
    kept = 1:4
    modes_k = CP.ModalSubspace(chain.values[kept], chain.right[:, kept], chain.left[:, kept], chain.base)
    _, _, s_c = propagate_modal(W, R, chain.model, modes_k, y0, increments)
    _, _, s_p = propagate_modal(Wp, R, chain.model, modes_k, y0, increments)
    _, _, s_b = propagate_modal(b.W, b.R, chain.model, modes_k, y0, increments)
    _, _, s_a = propagate_modal(a.W, a.R, chain.model, modes_k, y0, increments)
    @test s_p == s_c && s_b == s_c && s_a == s_c

    # The global (one-window) row DOES separate B from C (the words are consumed there).
    rest_b = evaluate_trajectory(b.W, b.R, increments, y0; strategy = Windowed(), dt)
    rest_c = evaluate_trajectory(W, R, increments, y0; strategy = Windowed(), dt)
    @test relative_move(rest_b.states, rest_c.states) > 1e-6
    @printf("  Windowed: relative gap B − C = %.3e (the words are read here)\n",
        relative_move(rest_b.states, rest_c.states))
end

end # module
