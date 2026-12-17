module ModalPropagationTests

# The modal-truncated propagated evaluator on a mass chain in
# page 25's form: `U = (x, v)`, `NthOrderModel((-A, B1), (cubic,), LOAD_SCALE_SYSTEM)`,
# one master pair, the σ monomial flagged on the master rows (the projected gauge). Every number here is printed as well as asserted, because
# Track D's deliverable is the number.

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using MORFETransientsWords: multiindex_set
using StaticArrays: SVector
using Printf

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

include(joinpath(@__DIR__, "chain_fixture.jl"))

@testset "the graph and its derivative" begin
    chain = chain_model()
    sol = chain_solution(chain)
    modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
    cache = ModalPropagationCache(ComplexF64, sol.W, sol.R, modes)
    y = ComplexF64[0.03 + 0.01im, 0.03 - 0.01im, 1.0]
    out = zeros(ComplexF64, 2chain.n, 1)
    graph_state!(out, cache, sol.mset, y)
    # against the contraction at the unit signature, which reads every word at J = 0
    # except the empty one
    reference = evaluate_with_signatures(sol.W.poly, y, unit_signature(word_set(sol.W.poly)))
    @test maximum(abs, out .- reference) < 1e-14 * maximum(abs, reference)
    # the derivative against a central difference
    v = ComplexF64[0.2, 0.1im, 0.0]
    h = 1e-6
    dout = zeros(ComplexF64, 2chain.n, 1)
    graph_derivative!(dout, cache, sol.mset, y, v)
    plus = zeros(ComplexF64, 2chain.n, 1)
    minus = zeros(ComplexF64, 2chain.n, 1)
    graph_state!(plus, cache, sol.mset, y .+ h .* v)
    graph_state!(minus, cache, sol.mset, y .- h .* v)
    @test maximum(abs, dout .- (plus .- minus) ./ (2h)) <
          1e-7 * max(maximum(abs, dout), 1e-12)
end

@testset "D1: k = all pairs reproduces Continuous — linear chain, additive gust" begin
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)
    modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
    dt, n_steps = 0.00125, 1600
    increments = brownian_matrix(n_steps, dt; seed = 7)
    y0 = ComplexF64[0.02, 0.02, 1.0]
    continuous = evaluate_trajectory(sol.W, sol.R, increments, y0;
        strategy = Continuous(14; model = chain.model), dt)
    z, q, states = propagate_modal(sol.W, sol.R, chain.model, modes, y0, increments)
    gap = relative_gap(states, continuous.states)
    @printf("  linear + additive, k = all (3 pairs): max_k ‖U_modal − U_cont‖/‖U_cont‖ = %.3e\n",
        gap)
    @test gap < 1e-10
    @test maximum(abs, z .- continuous.z) < 1e-12
end

@testset "D1: the named differences — the cubic chain" begin
    # The cubic feedback of the word content is truncated at the monomial degree p in
    # `Continuous` and evaluated on the vector here: the gap is the dropped degree-4
    # products and falls with the amplitude faster than the amplitude does.
    chain = chain_model(; kappa = 0.35)
    sol = chain_solution(chain)
    modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
    dt, n_steps = 0.00125, 1600
    gaps = Float64[]
    for scale in (1.0, 0.1)
        increments = brownian_matrix(n_steps, dt; seed = 7) .* [1.0, scale]
        y0 = ComplexF64[0.02, 0.02, 1.0] .* [scale, scale, 1.0]
        continuous = evaluate_trajectory(sol.W, sol.R, increments, y0;
            strategy = Continuous(14; model = chain.model), dt)
        _, _, states = propagate_modal(sol.W, sol.R, chain.model, modes, y0, increments)
        push!(gaps, relative_gap(states, continuous.states))
        @printf("  cubic chain, amplitude ×%g: gap %.3e\n", scale, gaps[end])
    end
    @printf("  gap ratio between the two amplitudes %.3g (relative to the state: ∝ a² means the cubic forcing itself, ∝ a³ a dropped degree-4 product)\n",
        gaps[1] / gaps[2])
    @test gaps[1] / gaps[2] > 30          # faster than the amplitude (10), about a² (100); step 0: 178
    # And in Δt, on one realisation: the cubic forcing is frozen over the step in both
    # evaluators but in different frames — the coefficient frame rotates by e^{s_γ t} — so
    # the gap is O(Δt) and must fall by ~4 when Δt is quartered.
    fine_dt, fine_steps = 0.0003125, 6400
    fine = brownian_matrix(fine_steps, fine_dt; seed = 7)
    dt_gaps = Float64[]
    for block in (4, 1)
        n_steps = fine_steps ÷ block
        increments = hcat([sum(fine[:, ((k - 1) * block + 1):(k * block)]; dims = 2)
                           for k in 1:n_steps]...)
        dt = fine_dt * block
        y0 = ComplexF64[0.02, 0.02, 1.0]
        continuous = evaluate_trajectory(sol.W, sol.R, increments, y0;
            strategy = Continuous(14; model = chain.model), dt)
        _, _, states = propagate_modal(sol.W, sol.R, chain.model, modes, y0, increments)
        push!(dt_gaps, relative_gap(states, continuous.states))
        @printf("  cubic chain, Δt = %g: gap %.3e\n", dt, dt_gaps[end])
    end
    @printf("  gap ratio Δt → Δt/4: %.3g (first order in Δt gives 4)\n",
        dt_gaps[1] / dt_gaps[2])
    @test dt_gaps[2] < dt_gaps[1]
end

@testset "D1: the named differences — a multiplicative channel on the linear chain" begin
    # `L_ℓ ΔB` inside Continuous's truncated exponential against the frozen kick here:
    # two consistent integrators, and the gap must fall as Δt does.
    chain = chain_model(; kappa = 0.0, multiplicative = 0.2)
    sol = chain_solution(chain)
    modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
    fine_dt, fine_steps = 0.0003125, 6400
    fine = brownian_matrix(fine_steps, fine_dt; seed = 11)
    # a smooth (bounded-variation) path on the parametric channel: dX = 0.5 cos(3t) dt
    times = fine_dt .* (0:(fine_steps - 1))
    bv = reshape(0.5 .* cos.(3 .* times) .* fine_dt, 1, :)
    fine = vcat(fine, bv)
    gaps = Float64[]
    for block in (4, 1)
        n_steps = fine_steps ÷ block
        increments = hcat([sum(fine[:, ((k - 1) * block + 1):(k * block)]; dims = 2)
                           for k in 1:n_steps]...)
        dt = fine_dt * block
        y0 = ComplexF64[0.02, 0.02, 1.0]
        continuous = evaluate_trajectory(sol.W, sol.R, increments, y0;
            strategy = Continuous(14; model = chain.model), dt)
        _, _, states = propagate_modal(sol.W, sol.R, chain.model, modes, y0, increments)
        push!(gaps, relative_gap(states, continuous.states))
        @printf("  multiplicative channel, Δt = %g: gap %.3e\n", dt, gaps[end])
    end
    @printf("  gap ratio Δt → Δt/4: %.3g (first order in Δt gives 4, second 16)\n",
        gaps[1] / gaps[2])
    @test gaps[1] / gaps[2] > 3           # at least first order in Δt (4); step 0: 16
end

@testset "k < all: the truncation error is the dropped modal content" begin
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)
    dt, n_steps = 0.00125, 800
    increments = brownian_matrix(n_steps, dt; seed = 7)
    y0 = ComplexF64[0.02, 0.02, 1.0]
    all_modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
    _, q_all, states_all = propagate_modal(
        sol.W, sol.R, chain.model, all_modes, y0, increments)
    # keep the master pair and the second pair; drop the third
    kept = 1:4
    modes = CP.ModalSubspace(chain.values[kept], chain.right[:, kept], chain.left[:, kept], chain.base)
    _, q_kept, states_kept = propagate_modal(
        sol.W, sol.R, chain.model, modes, y0, increments)
    # the kept coordinates are the same processes to round-off (the modal equations are
    # decoupled for a linear model), and the difference in the state is the dropped pair
    @test maximum(abs, q_kept .- q_all[kept, :]) < 1e-12 * max(maximum(abs, q_all), 1)
    dropped = chain.right[:, 5:6] * q_all[5:6, :]
    difference = reshape(states_all .- states_kept, 2chain.n, :)
    @test maximum(abs, difference .- dropped) < 1e-12 * max(maximum(abs, dropped), 1e-12)
    # rows: the output rows only
    _, _, rows_only = propagate_modal(
        sol.W, sol.R, chain.model, all_modes, y0, increments; rows = [1, 2])
    @test rows_only ≈ states_all[[1, 2], :, :]
end

end # module

module ModalPropagationPage25Tests
# Page 25's own chain — six masses, three master pairs, κ = 0.35, Δt = 1.25 ms — with
# k = all six pairs: the D1 number on the chain the plan names, and the D2 cost per 1000
# steps beside `Continuous` and the closure.
using LinearAlgebra, Random, Test, MORFE, MORFETransients, MORFETransientsWords, Printf, StaticArrays   # the library: release candidate
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

@testset "page 25's six-mass chain, k = all pairs" begin
    dt, n_steps = 0.00125, 4000          # 5 s of the page's 12
    increments = brownian_matrix(n_steps, dt; seed = 20250815)
    for (kappa, label) in ((0.0, "linear"), (0.35, "κ = 0.35, the page's"))
        chain = chain_model(; n = 6, kappa, masses = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8])
        sol = chain_solution(chain; rom = 6, order = 3, word_degree = 7)
        y0 = ComplexF64[zeros(6)..., 1.0]
        modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
        t_cont = @elapsed continuous = evaluate_trajectory(sol.W, sol.R, increments, y0;
            strategy = Continuous(8; model = chain.model), dt)
        t_modal = @elapsed (_, _, states) = propagate_modal(
            sol.W, sol.R, chain.model, modes, y0, increments)
        t_rows = @elapsed propagate_modal(
            sol.W, sol.R, chain.model, modes, y0, increments; rows = [1])
        # the closure alone (γ = 0 additive, no feedback), on the same slave pairs
        closure = LinearModalClosure(
            chain.values[7:12], chain.right[:, 7:12], chain.left[:, 7:12],
            chain.B1, reshape(ComplexF64[i == 7 ? 1.0 : 0 for i in 1:12], 12, 1))
        t_closure = @elapsed propagate_modal_closure(closure, zeros(ComplexF64, 12), increments)
        gap = relative_gap(states, continuous.states)
        @printf("  %-22s gap to Continuous(8) over %d steps: %.3e\n", label, n_steps, gap)
        @printf("  %-22s cost per 1000 steps: modal %.3f s (output row only %.3f s), Continuous(8) %.3f s, closure alone %.3f s\n",
            label, 1e3 * t_modal / n_steps, 1e3 * t_rows / n_steps,
            1e3 * t_cont / n_steps, 1e3 * t_closure / n_steps)
        kappa == 0 && @test gap < 1e-10
        kappa == 0 || @test gap < 1e-3
    end
end
end # module
