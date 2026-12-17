module MastersWiredTests

# The gates G1, G2 and G4 once more on the MasterSet chart, `Windowed`
# carrying `(z, q)`:
#   G1  linear chain, k = all: the restarted (z, q) chart is the exact response (single-master
#       `Continuous`) to round-off;
#   G2  three-mass chain, k = 1 (q = pair 2): the empty word — pure-z block = the single-master chart,
#       q-linear slots = MORFE's multi-master solve — is the chart-gauge ablation's, and R_q's linear
#       part is λ_slave;
#   G4  Theorem A on R: no leading-drift word of R carries anything.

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
include(joinpath(@__DIR__, "chart_gauge_ablation.jl"))

function z_problem(chain; order = 3, rom = 2)
    nvar = rom + 1
    mset = all_multiindices_up_to(nvar, order; min_degree = 1)
    rset = resonance_set_from_complex_normal_form_style(
        mset, Vector{ComplexF64}(chain.values[1:rom]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    sigma_id = monomial_id(mset, SVector{nvar, Int}(ntuple(i -> i == nvar ? 1 : 0, nvar)))
    for target in 1:rom
        RES.set_resonance!(rset, target, sigma_id, true)
    end
    return mset, rset
end

relative_gap_states(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

@testset "G1 wired: k = all — the restarted (z, q) chart = the exact response" begin
    chain = chain_model(; kappa = 0.0)
    sol = chain_solution(chain)
    mset, rset = z_problem(chain)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    W, R = solve_cohomological_problem(chain.model, ms, mset, rset; max_word_degree = 8,
        show_progress = false)
    dt, n_steps = 0.00125, 1600
    increments = brownian_matrix(n_steps, dt; seed = 7)
    exact = evaluate_trajectory(sol.W, sol.R, increments, ComplexF64[0.02, 0.02, 1.0];
        strategy = Continuous(14; model = chain.model), dt)
    wired = evaluate_trajectory(W, R, increments, ComplexF64[0.02, 0.02, 0, 0, 0, 0, 1.0];
        strategy = Windowed(), dt)
    gap = relative_gap_states(wired.states, exact.states)
    @printf("  G1 wired: Windowed() (one window) on the wired (z,q) chart vs the exact response %.2e\n",
        gap)
    @test gap <= 1e-9
end

@testset "G2 wired: k = 1 of 2 transverse pairs — the empty word" begin
    chain = chain_model(; n = 3, kappa = 0.35, kappa2 = 2.0)
    mset_z, rset_z = z_problem(chain)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:4)
    Wz, _ = solve_cohomological_problem(
        chain.model, mset_z, Vector{ComplexF64}(chain.values[1:2]),
        chain.right[:, 1:2], chain.left[:, 1:2], rset_z; max_word_degree = 5, show_progress = false)
    # The chart-gauge ablation and the solve differ at the letter words only: the
    # empty word is the gauge table's in both.
    W, R = chart_gauge_ablation(chain.model, ms, mset_z, rset_z; max_word_degree = 5,
        show_progress = false)
    Wr, _ = solve_cohomological_problem(
        chain.model, ms, mset_z, rset_z; max_word_degree = 5,
        show_progress = false)
    @test coefficients(Wr)[:, :, :, WD.EMPTY_WORD_ID] ==
          coefficients(W)[:, :, :, WD.EMPTY_WORD_ID]
    mset = multiindex_set(W)
    words = word_set(W)
    empty = WD.EMPTY_WORD_ID
    drift = word_id(words, Word(0))
    gap_z = 0.0
    for (id, α) in enumerate(mset.exponents)
        α[3] + α[4] == 0 || continue
        zid = monomial_id(mset_z, SVector(α[1], α[2], α[5]))
        gap_z = max(gap_z, norm(coefficients(W)[:, :, id, empty] .-
                                coefficients(Wz)[:, :, zid, empty]))
    end
    rset = master_set_gauge(mset, ms, rset_z)
    spectral = MORFE.SpectralDecomposition.SpectralData(;
        diagonal = ms.eigenvalues, right_modes = ms.right, left_modes = ms.left)
    Wm, _ = MORFE.ParametrisationSolver.solve_parametrisation(
        chain.base, mset, spectral, rset;
        conjugate_permutation = nothing,
        options = MORFE.ParametrisationSolver.ParametrisationOptions(;
            show_progress = false))
    gap_m = norm(coefficients(W)[:, :, :, empty] .- Wm.poly.coefficients) /
            norm(Wm.poly.coefficients)
    for j in 1:2
        unit = monomial_id(mset, SVector{5, Int}(ntuple(i -> i == 2 + j, 5)))
        @test coefficients(R)[2 + j, unit, drift] == chain.values[2 + j]
    end
    @printf("  G2 wired: pure-z ∅ block vs single master %.2e; ∅ chart vs MORFE multi-master %.2e\n",
        gap_z, gap_m)
    @test gap_z <= 1e-12
    @test gap_m <= 1e-10
end

@testset "G4 wired: Theorem A on R" begin
    chain = chain_model(;
        n = 3, kappa = 0.0, multiplicative = 0.3, localised = true, gust = false)
    mset = all_multiindices_up_to(3, 2; min_degree = 1)
    flagged = RES.empty_resonance_set(mset, 2)
    flagged.inner_resonances .= true
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:4)
    W, R = solve_cohomological_problem(chain.model, ms, mset, flagged; max_word_degree = 7,
        show_progress = false)
    set = word_set(W)
    drift = word_id(set, Word(0))
    Rc = coefficients(R)
    leading = [id
               for (id, w) in enumerate(set.words)
               if !isempty(w) && first(WD.letters(w)) == 0 && id != drift]
    @printf("  G4 wired: max |R| at %d leading-drift words %.2e (max |R| %.3e)\n",
        length(leading), maximum(abs, Rc[:, :, leading]), maximum(abs, Rc))
    @test !isempty(leading)
    @test maximum(abs, Rc[:, :, leading]) <= 1e-14 * maximum(abs, Rc)      # G4
end

end # module
