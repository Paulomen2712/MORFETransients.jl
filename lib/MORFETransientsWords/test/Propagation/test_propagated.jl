module PropagatedTests

# The one evaluator, `Integrated(chart; rows)` — the (z, q) chart's reduced SDE stepped as one
# coupled system (the exponential Stratonovich–Heun of `integrate_reduced_trajectory` on the whole `R`, `Λ` exact on
# every kept coordinate), the state reconstructed from the chart's empty word. It replaces the modal coefficient evaluator
# (`q` on a separate offline tensor, never acting on `z`), whose gates it inherits:
#   1. (U2 a) linear chain, k = all: `Continuous` (the test oracle, on the single-master chart) to 1e-10, and the same
#      chart under `Windowed(Inf)` to round-off;
#   2. R2* is this evaluator on the chart's deterministic shadow: `Windowed(Inf)` of the shadow to round-off;
#   3. channel off, q₀ = 0: q stays zero and the output is deterministic MORFE (the single-master chart's `W_∅` on its
#      drift flow) to 1e-12;
#   4. q acts on z: on the quadratic + cubic chain the coupled step is closer to the full order than the same chart with
#      its z-side q coupling deleted (the replaced evaluator's one-way structure, rebuilt by chart surgery);
#   5. (retired: the condensed tail, read with the letters' rates);
#   6. a deep `R` is read through the record's signature (the z path is `integrate_reduced`'s over one window);
#   7. the refusals, and the reconstruction's cost flat in the step count.
using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector
using Printf

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

relative_gap_states(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

# The (z, q) chart of the chain: z the master pair, q the pairs `q` (columns), the single-master chart's gauge
# (complex normal form, graph style on σ) on the z rows.
# `graph = true`: every z row flagged at every monomial (the graph style); `q_weight` the MasterSet grading's (B2).
function zq_chart(
        chain; q = 3:(2chain.n), order = 3, word_degree = 4, letter_weights = nothing,
        word_rule = :all, q_weight = nothing, graph = false)
    mset = all_multiindices_up_to(3, order; min_degree = 1)
    resonance = resonance_set_from_complex_normal_form_style(
        mset, Vector{ComplexF64}(chain.values[1:2]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    foreach(t -> RES.set_resonance!(resonance, t, monomial_id(mset, SVector(0, 0, 1)), true), 1:2)
    graph && (resonance.inner_resonances .= true)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = collect(Int, q))
    W, R = solve_cohomological_problem(
        chain.model, ms, mset, resonance; max_word_degree = word_degree,
        show_progress = false, letter_weights, word_rule, q_weight)
    return (; W, R, ms, mset, nq = length(q))
end
function y0_of(c, z0; q0 = nothing)
    vcat(ComplexF64.(z0), q0 === nothing ? zeros(ComplexF64, c.nq) : ComplexF64.(q0), 1.0)
end

@testset "gate 1 (U2 a): linear chain, k = all — Continuous to 1e-10, Windowed(Inf) of the same chart to round-off" begin
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)                                      # words to degree 8, the Continuous oracle's chart
    c = zq_chart(chain; word_degree = 8)
    for n_steps in (1600, 3200)
        dt = 2.0 / n_steps
        inc = brownian_matrix(n_steps, dt; seed = 7)
        p = evaluate_trajectory(
            c.W, c.R, inc, y0_of(c, [0.02, 0.02]); strategy = Integrated(c), dt)
        oracle = evaluate_trajectory(sol.W, sol.R, inc, ComplexF64[0.02, 0.02, 1.0];
            strategy = Continuous(14; model = chain.model), dt)
        restarted = evaluate_trajectory(
            c.W, c.R, inc, y0_of(c, [0.02, 0.02]); strategy = Windowed(), dt)
        g_oracle, g_restarted = relative_gap_states(p.states, oracle.states),
        relative_gap_states(p.states, restarted.states)
        @printf("  Δt = %.2e: Propagated((z, q), k = all) vs Continuous(14) on the single-master chart %.2e (gate 1e-10); vs Windowed(Inf) of the same chart %.2e\n",
            dt, g_oracle, g_restarted)
        @test g_oracle <= 1e-10
        @test g_restarted <= 1e-13
        @test p.signatures === nothing
        @test p.provenance.k == 2
    end
end

@testset "R2* is Propagated on the chart's deterministic shadow" begin
    chain = chain_model(; kappa = 0.35, kappa2 = 8.0, multiplicative = 0.3, localised = true)
    c = zq_chart(chain; q = 3:4, letter_weights = regularity_letter_weights([0.5, 1.0]), word_rule = :input)
    shadow = deterministic_shadow(c.W, c.R; noise_column = :full)
    dt, n_steps = 0.002, 1000
    inc = vcat(brownian_matrix(n_steps, dt; seed = 7),
        reshape(0.5 .* cos.(3 .* dt .* (0:(n_steps - 1))) .* dt, 1, :))
    inc[2, :] .*= 0.05
    y0 = y0_of(c, [0.02, 0.02])
    a = evaluate_trajectory(shadow.W, shadow.R, inc, y0; strategy = Integrated(shadow), dt)
    b = evaluate_trajectory(shadow.W, shadow.R, inc, y0; strategy = Windowed(), dt)
    gap = relative_gap_states(a.states, b.states)
    @printf("  R2*: Propagated(shadow) vs Windowed(Inf) of the shadow %.2e (the words deleted)\n",
        gap)
    @test gap <= 1e-12
end

@testset "channel off, q₀ = 0 — q stays zero and the output is deterministic MORFE to 1e-12" begin
    chain = chain_model(; kappa = 0.35, kappa2 = 8.0, multiplicative = 0.3, localised = true)
    c = zq_chart(chain; q = 3:4)
    single = chain_solution(chain; order = 3, word_degree = 4)
    dt, n_steps = 0.00125, 800
    quiet = zeros(Float64, 3, n_steps)
    quiet[1, :] .= dt
    p = evaluate_trajectory(
        c.W, c.R, quiet, y0_of(c, [0.03, 0.03]); strategy = Integrated(c), dt)
    @test maximum(abs, p.z[3:4, :]) == 0.0
    det = evaluate_trajectory(
        single.W, single.R, quiet, ComplexF64[0.03, 0.03, 1.0]; strategy = Windowed(), dt)
    gap = relative_gap_states(p.states, det.states)
    @printf("  channel off: max |U − W_∅(z)| / max |U| = %.2e (the (z, q) chart's W(z, 0) is the single-master chart, G2)\n",
        gap)
    @test gap <= 1e-12
end

@testset "q acts on z — the coupled step against E-3's one-way structure (the parametric letter, k = all)" begin
    # On the linear chain with the parametric ground-spring letter the (z, q) chart's letter words couple z and q both ways:
    # R_z at the letter word carries X_zᴴB⁻¹G Y_q (every letter word borders on every kept row). The replaced evaluator integrated z by the
    # single-master flow and carried q on it — z blind to q. Rebuilt here by chart surgery (R's z rows at every q-carrying
    # monomial zeroed), the one-way step loses what the coupled one keeps.
    chain = chain_model(; kappa = 0.0, multiplicative = 0.3, localised = true)
    c = zq_chart(chain; word_degree = 2)
    Rc = deepcopy(c.R)
    for (id, α) in enumerate(c.W.poly.multiindex_set.exponents)
        sum(α[3:6]) == 0 || (coefficients(Rc)[1:2, id, :] .= 0)
    end
    dt, n_steps = 0.00125, 1600
    inc = vcat(brownian_matrix(n_steps, dt; seed = 7),
        reshape(0.5 .* cos.(3 .* dt .* (0:(n_steps - 1))) .* dt, 1, :))
    inc[2, :] .*= 0.05
    y0 = y0_of(c, [0.02, 0.02])
    coupled = evaluate_trajectory(c.W, c.R, inc, y0; strategy = Integrated(c), dt)
    oneway = evaluate_trajectory(c.W, Rc, inc, y0; strategy = Integrated((c.W, Rc)), dt)
    fom = integrate_full_order(
        chain.model, coupled.states[:, 1, 1], inc; external_state = [1.0], substeps = 8)
    e_c, e_o = relative_gap_states(coupled.states[:, 1, :], fom),
    relative_gap_states(oneway.states[:, 1, :], fom)
    @printf("  against the full order: coupled %.3e, one-way (z blind to q) %.3e — %.0f×\n",
        e_c, e_o, e_o / e_c)
    @test maximum(abs,
        coefficients(c.R)[1:2, [id
                                for (id, α) in enumerate(c.W.poly.multiindex_set.exponents)
                                if sum(α[3:6]) == 1], :]) > 1e-3
    @test 10 * e_c < e_o
end

# the chain with both letters bounded-variation (a smooth gust record and the parametric letter)
function bv_increments(n_steps, dt; gust = 0.05, rate = 0.5)
    t = dt .* (0:(n_steps - 1))
    return vcat(fill(dt, 1, n_steps), reshape(gust .* sin.(2 .* t) .* dt, 1, :),
        reshape(rate .* cos.(3 .* t) .* dt, 1, :))
end

@testset "a deep R is read through the record's signature" begin
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    sol = chain_solution(chain; order = 3, word_degree = 3)
    @test reduced_word_support(sol.R).level >= 2
    dt, n_steps = 0.00125, 800
    inc = vcat(brownian_matrix(n_steps, dt; seed = 7), 0.3 .* sqrt(dt) .*
                                                       randn(MersenneTwister(2), 1, n_steps))
    y0 = ComplexF64[0.03, 0.03, 1.0]
    p = evaluate_trajectory(sol.W, sol.R, inc, y0; strategy = Integrated(sol), dt)
    z, _ = integrate_reduced(sol.R, y0, inc, IntegrationCache(sol.W, sol.R))
    @test p.z == z
    @test all(isfinite, p.states)
end

@testset "the refusals, and the reconstruction's cost flat in the step count" begin
    chain = chain_model(; multiplicative = 0.3, localised = true, kappa2 = 0.2)
    c = zq_chart(chain; q = 3:4, word_degree = 2,
        letter_weights = regularity_letter_weights([1.0, 1.0]),
        word_rule = :input)
    other = zq_chart(chain; q = 5:6, word_degree = 2,
        letter_weights = regularity_letter_weights([1.0, 1.0]),
        word_rule = :input)
    inc = bv_increments(100, 0.002)
    @test_throws ArgumentError evaluate_trajectory(
        other.W, other.R, inc, y0_of(c, [0.02, 0.02]); strategy = Integrated(c))
    @test_throws ArgumentError Integrated((1, 2))
    @test_throws ArgumentError Integrated(c; rows = [0])
    s = Integrated(c; rows = [1, 4])
    measure(n) =
        let z = zeros(ComplexF64, 5, n + 1), states = zeros(ComplexF64, 2, 1, n + 1)
            MORFETransientsWords.Evaluation._reconstruct_propagated!(states, s, z)
            @allocated MORFETransientsWords.Evaluation._reconstruct_propagated!(states, s, z)
        end
    a10, a1000 = measure(10), measure(1000)
    println("  the reconstruction's allocations: 10 steps ",
        a10, " B, 1000 steps ", a1000, " B")
    @test a1000 == a10
end

@testset "B2 (2026-09-29): q beyond degree one — the chain oracle at q_weight = 1, the q-degree ≥ 2 slots' order" begin
    # (a) the linear chain, k = all, q at full degree (q_weight = 1: the gauge and the empty-word solve take q-degree ≥ 2 since
    #     B2): no nonlinear slot has content, so the chart is the q_weight = p one and Integrated reproduces the Continuous oracle
    #     on the single-master chart to 1e-13 (U2's gate 1 at its coarser step)
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)
    c1 = zq_chart(chain; word_degree = 8, q_weight = 1)
    cp = zq_chart(chain; word_degree = 8)
    @test length(multiindex_set(c1.W)) > length(multiindex_set(cp.W))
    dt, n_steps = 2.0 / 1600, 1600
    inc = brownian_matrix(n_steps, dt; seed = 7)
    p1 = evaluate_trajectory(
        c1.W, c1.R, inc, y0_of(c1, [0.02, 0.02]); strategy = Integrated(c1), dt)
    pp = evaluate_trajectory(
        cp.W, cp.R, inc, y0_of(cp, [0.02, 0.02]); strategy = Integrated(cp), dt)
    oracle = evaluate_trajectory(sol.W, sol.R, inc, ComplexF64[0.02, 0.02, 1.0];
        strategy = Continuous(14; model = chain.model), dt)
    g_oracle, g_p = relative_gap_states(p1.states, oracle.states),
    relative_gap_states(p1.states, pp.states)
    @printf("  B2 (a): linear chain, q_weight = 1: Propagated vs Continuous(14) %.2e (gate 1e-13); vs the q_weight = p chart %.2e\n",
        g_oracle, g_p)
    @test g_oracle <= 1e-13
    @test g_p <= 1e-14
    # (b) the cubic chain, k = all, the graph style on the z rows: the drift channel's invariance residual at y = a·u (σ = 1)
    #     falls as a^{p+1} = a⁴ with q at full degree and only as a³ with q at degree one (its z q², q³ slots are absent)
    cubic = chain_model()
    u = let rng = MersenneTwister(3), w = randn(rng, ComplexF64, 3)
        ComplexF64[w[1], conj(w[1]), w[2], conj(w[2]), w[3], conj(w[3])]
    end
    ratio(c) = (
        r(a) = norm(stochastic_invariance_error_residual(
            cubic.model, c.W, c.R, vcat(a .* u, 1.0), unit_signature(word_set(c.W)))[
            :, :, 1]);
        r(2e-2) / r(1e-2))
    full = zq_chart(cubic; q_weight = 1, graph = true)
    linear_q = zq_chart(cubic; graph = true)
    drift = Int(WD.child_id(word_set(full.W), WD.EMPTY_WORD_ID, 0))
    q2 = [m for (m, e) in enumerate(multiindex_set(full.W).exponents) if sum(e[3:6]) >= 2]
    rf, rl = ratio(full), ratio(linear_q)
    @printf("  B2 (b): cubic chain, graph z: the drift residual's ratio over a doubling %.3f with q at full degree (a⁴: 16), %.3f with q at degree one (a³: 8); ‖R at q-degree ≥ 2‖ %.3e\n",
        rf, rl, norm(coefficients(full.R)[:, q2, drift]))
    @test rf >= 14
    @test rl <= 10
    @test norm(coefficients(full.R)[:, q2, drift]) > 0
end

end
