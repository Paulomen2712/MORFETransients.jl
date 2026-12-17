module MastersRestartTests

# The MasterSet chart's return block (its restart test E2 went with the restart option):
#   E1a the parametric return block: the (z, q) chart's linear letter block is `X_sᴴ B⁻¹ G_ℓ Y_s` (the
#       modal matrix `through_slave_coefficient` returns); `Integrated` on it against `propagate_modal`
#       (row A, the letter force evaluated online) on the chain with the parametric ground-spring
#       letter, k = all.

using LinearAlgebra
using Random
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

relative_gap_states(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

@testset "E1a: the parametric return block — the (z, q) chart (k = all) against propagate_modal (row A), linear chain" begin
    for gust in (false, true)
        chain = chain_model(; kappa = 0.0, multiplicative = 0.3, localised = true, gust)
        sol = chain_solution(chain; order = 3, word_degree = 4)
        modes = CP.ModalSubspace(chain.values, chain.right, chain.left, chain.base)
        mset = sol.mset
        resonance = resonance_set_from_complex_normal_form_style(
            mset, Vector{ComplexF64}(chain.values[1:2]), 1.0e-10;
            external_eigenvalues = ComplexF64[0])
        foreach(t -> RES.set_resonance!(resonance, t, monomial_id(mset, SVector(0, 0, 1)), true), 1:2)
        W, R = solve_cohomological_problem(
            chain.model, MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6),
            mset, resonance; max_word_degree = 4, show_progress = false)
        # the letter's modal matrix X_sᴴ B⁻¹ G Y_s is the chart's own linear letter block (the chart is the tensor)
        letter = load_count(chain.model)                 # the parametric letter is the last one
        M = through_slave_coefficient(chain.model, modes, letter).modal_matrix
        block = [coefficients(R)[
                     i, monomial_id(multiindex_set(W), SVector(ntuple(
                         k -> k == j ? 1 :
                              0, 7))),
                     word_id(word_set(W), Word(letter))] for i in 1:6, j in 1:6]
        @test maximum(abs, block .- M) <= 1e-10 * maximum(abs, M)
        dt, n_steps = 0.00125, 1600
        increments = brownian_matrix(n_steps, dt; seed = 7)
        if gust
            increments = vcat(increments, sqrt(dt) .* randn(MersenneTwister(3), 1, n_steps))
        end
        y0 = ComplexF64[0.02, 0.02, 1.0]
        p = evaluate_trajectory(W, R, increments, ComplexF64[0.02, 0.02, 0, 0, 0, 0, 1.0];
            strategy = Integrated((W, R)), dt)
        _, qa, rowA = propagate_modal(
            sol.W, sol.R, chain.model, modes, y0, increments; nonlinear_feedback = false)
        gap = relative_gap_states(p.states, rowA)
        @printf("  E1a [gust = %s]: the chart's letter block against X_sᴴB⁻¹GY_s %.1e; max |U_Propagated − U_rowA| / max |U_rowA| = %.2e over %d steps\n",
            gust, maximum(abs, block .- M) / maximum(abs, M), gap, n_steps)
        # the gap is row A's missing return: row A integrates z by the single-master flow (z blind to q), the chart
        # steps (z, q) as one system — the parametric letter's z ← q block is in R_z (the replaced one-way evaluator read 1e-8 here: it was
        # row A's own one-way structure, linearised)
        @test gap <= 1e-4
    end
end

end # module
