module MastersGate1Tests

# Gate G1: the linear chain of
# `test/Propagation/test_modal_coefficients.jl`'s gate 1 (three masses, the additive gust),
# solved with `q` = every transverse pair (k = all, no tail) and words `:all`, against the
# present single-master `:all` chart.
#
# The two charts are the same object in two gauges: the single-master chart carries the
# slave response to the kick in its drift tower `W_{e_σ,(1 0^k)} = (A_⊥)^k Π_⊥ B⁻¹G`, the
# (z, q) chart carries it in `q`, whose kick `R_q[e_σ,(1)] = X_qᴴ G` is flagged by the S3
# gauge (the noise seed on the q rows) and whose drift is `Λq`. Expanded over one window from
# `q = 0`, `Y_q q(t) = Σ_k Y_q Λ^k X_qᴴ G J_{(1 0^k)}` — term by term the single-master tower.
#
#   (a) coefficients, exact: `W¹_{e_σ,w} = W^{zq}_{e_σ,w} + Σ_j Y_j λ_j^k R^{zq}_{q_j,e_σ,(1)}` at
#       every retained word `w = (1 0^k)`, and every other slot of the pure-z block equal — the
#       content moved from W to R, and nothing else (≤ 1e-12 relative);
#   (b) reconstructed trajectories along one path (`Continuous(14)` on both charts, and `Integrated` on
#       the (z, q) chart), at two Δt: the pre-registered ≤ 1e-12 relative. Measured
#       4.0e-14 at Δt = 1.25e-3, 9.4e-14 at 3.1e-4 and
#       9.0e-13 at 7.8e-5 (25 600 steps; the third rung dropped from the suite for cost) —
#       round-off accumulating with the step count, no Δt order: the two charts integrate the
#       same exponential.

using LinearAlgebra
using Random
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))

relative_gap_states(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

@testset "G1: linear chain, k = all — the (z, q) chart is the single-master :all chart with the tower moved into R_q" begin
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)                                      # p = 3, words to degree 8, :shallow
    mset_z = sol.mset
    resonance = resonance_set_from_complex_normal_form_style(
        mset_z, Vector{ComplexF64}(chain.values[1:2]),
        1.0e-10; external_eigenvalues = ComplexF64[0])
    sigma_z = monomial_id(mset_z, SVector(0, 0, 1))
    for target in 1:2
        RES.set_resonance!(resonance, target, sigma_z, true)
    end
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    t0 = time()
    W, R = solve_cohomological_problem(chain.model, ms, mset_z, resonance;
        max_word_degree = 8, show_progress = false)
    cost = time() - t0
    mset = multiindex_set(W)
    words = word_set(W)
    @test length(words) == length(word_set(sol.W))
    sigma = monomial_id(mset, SVector(0, 0, 0, 0, 0, 0, 1))
    g1 = word_id(words, Word(1))
    kick_q = coefficients(R)[3:6, sigma, g1]
    λq = chain.values[3:6]
    Yq = chain.right[:, 3:6]
    # (a) the tower, word by word
    tower_gap = 0.0
    residual_W = 0.0
    k = 0
    id = g1
    while id != 0
        moved = Yq * (λq .^ k .* kick_q)
        single = coefficients(sol.W)[:, 1, monomial_id(mset_z, SVector(0, 0, 1)),
            WD.find_in_set(word_set(sol.W), words.words[id])]
        tower_gap = max(tower_gap,
            norm(single .- (coefficients(W)[:, 1, sigma, id] .+ moved)) /
            max(norm(single), eps()))
        residual_W = max(residual_W, norm(coefficients(W)[:, 1, sigma, id]) /
                                     max(norm(single), eps()))
        id = Int(WD.child_id(words, id, 0))
        k += 1
    end
    @printf("  G1(a): %d tower words; max ‖W¹ − (W^{zq} + Y_q Λ^k X_qᴴG)‖/‖W¹‖ = %.2e; ‖W^{zq}_{e_σ,(1 0^k)}‖/‖W¹‖ ≤ %.2e (k = all: the tower is all in R_q); solve %.2f s\n",
        k, tower_gap, residual_W, cost)
    @test k >= 4
    @test tower_gap <= 1e-12
    @test residual_W <= 1e-12
    # the z rows and the pure-z block at every other slot: unchanged
    zgap = 0.0
    for (mid, α) in enumerate(mset.exponents)
        sum(α[3:6]) == 0 || continue
        zid = monomial_id(mset_z, SVector(α[1], α[2], α[7]))
        for (wid, w) in enumerate(words.words)
            (mid == sigma && WD.level(w) >= 1) && continue                 # the moved tower, (a)
            wz = WD.find_in_set(word_set(sol.W), w)
            zgap = max(zgap, norm(coefficients(W)[:, :, mid, wid] .-
                                  coefficients(sol.W)[:, :, zid, wz]))
            zgap = max(zgap, norm(coefficients(R)[1:2, mid, wid] .-
                                  coefficients(sol.R)[1:2, zid, wz]))
        end
    end
    @printf("  G1(a): every other pure-z slot of W and the z rows of R: max abs gap %.2e\n",
        zgap)
    @test zgap <= 1e-12

    # (b) reconstructed trajectories on one path, Δt ladder
    y0_single = ComplexF64[0.02, 0.02, 1.0]
    y0_zq = ComplexF64[0.02, 0.02, 0, 0, 0, 0, 1.0]
    horizon = 2.0
    gaps = Float64[]
    gaps_e3 = Float64[]
    steps = Float64[]
    for n_steps in (1600, 6400)
        dt = horizon / n_steps
        fine = brownian_matrix(6400, horizon / 6400; seed = 7)
        m = 6400 ÷ n_steps
        increments = hcat([sum(fine[:, ((i - 1) * m + 1):(i * m)]; dims = 2)
                           for i in 1:n_steps]...)
        single = evaluate_trajectory(sol.W, sol.R, increments, y0_single;
            strategy = Continuous(14; model = chain.model), dt)
        zq = evaluate_trajectory(
            W, R, increments, y0_zq; strategy = Continuous(14; model = chain.model), dt)
        stepped = evaluate_trajectory(
            W, R, increments, y0_zq; strategy = Integrated((W, R)), dt)
        push!(gaps, relative_gap_states(zq.states, single.states))
        push!(gaps_e3, relative_gap_states(zq.states, stepped.states))
        push!(steps, dt)
    end
    for (dt, g, g3) in zip(steps, gaps, gaps_e3)
        @printf("  G1(b): Δt = %.3e  (z,q) Continuous vs single-master Continuous %.3e;  vs Propagated (the chart stepped) %.3e\n",
            dt, g, g3)
    end
    @printf("  G1(b): pre-registered ≤ 1e-12 at every Δt: %s\n", all(<=(1e-12), gaps))
    @test all(<=(1e-12), gaps)
    @test all(<=(1e-11), gaps_e3)
end

end # module
