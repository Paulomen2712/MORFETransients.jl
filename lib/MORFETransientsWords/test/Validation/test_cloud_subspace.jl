module CloudSubspaceTests

# The residual returns the full state's norms and, for a chart that carries its band, the master-pair
# projection; the ladder wrapper `cloud_ladder` reports the full state's medians.
#   (a) a chart solved by the solver carries its band (and a control built from it, the deterministic shadow,
#       keeps it); one built outside the solver does not, and reports no projection;
#   (b) the master-pair projection is never larger than the full residual, on a single-master chart and on a
#       MasterSet chart;
#   (c) `cloud_ladder` returns the medians.

using LinearAlgebra
using Random
using Random: Xoshiro
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))

@testset "M1: the master-pair projection of the invariance cloud" begin
    chain = chain_model(; n = 3, kappa = 0.35)
    sol = chain_solution(chain; order = 3, word_degree = 4)
    kwargs = (; n_samples = 24, amplitude = 0.05)
    f = stochastic_invariance_error_norms(
        chain.model, sol.W, sol.R; kwargs..., rng = MersenneTwister(5))
    @test master_modes(sol.W) !== nothing && master_modes(sol.W).n_z == 2
    @test f.masters !== nothing                                         # (a)
    @test all(f.masters.pointwise .<= f.pointwise .* (1 + 1e-12))       # (b)
    bare = StochasticParametrisation(sol.W.poly, sol.W.external_system_size)   # built outside the solver: no band
    s0 = stochastic_invariance_error_norms(
        chain.model, bare, sol.R; kwargs..., rng = MersenneTwister(5))
    @test s0.masters === nothing && s0.pointwise == f.pointwise
    shadow = deterministic_shadow(sol.W, sol.R)                                # a control keeps its chart's band
    @test master_modes(shadow.W).right == master_modes(sol.W).right &&
          master_modes(shadow.W).n_z == master_modes(sol.W).n_z
    @printf("  M1: medians full %.3e, master pair %.3e\n", f.median, f.masters.median)
    # a MasterSet chart with k = all
    mset = all_multiindices_up_to(3, 3; min_degree = 1)
    rset = resonance_set_from_complex_normal_form_style(
        mset, Vector{ComplexF64}(chain.values[1:2]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    for target in 1:2
        RES.set_resonance!(rset, target, monomial_id(mset, SVector(0, 0, 1)), true)
    end
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    Wm, Rm = solve_cohomological_problem(
        chain.model, ms, mset, rset; max_word_degree = 2, show_progress = false)
    fm = stochastic_invariance_error_norms(
        chain.model, Wm, Rm; kwargs..., rng = MersenneTwister(5))
    @test master_modes(Wm).n_z == 2 && size(master_modes(Wm).right, 2) == 6
    @test all(fm.masters.pointwise .<= fm.pointwise .* (1 + 1e-12))
    # (c) cloud_ladder on a two-rung word ladder
    sol2 = chain_solution(chain; order = 3, word_degree = 2)
    ladder = cloud_ladder(
        [
            (; W = sol2.W, R = sol2.R, label = "d = 2"), (;
                W = sol.W, R = sol.R, label = "d = 4")],
        chain.model; amplitudes = [0.02, 0.05], n_samples = 16)
    @test size(ladder.medians) == (2, 2, load_count(chain.model) + 1)
    @test ladder.labels == ["d = 2", "d = 4"]
    @test all(isfinite, ladder.medians)
    @printf("  M1 ladder (the full state, drift channel): d = 2: %.3e, %.3e; d = 4: %.3e, %.3e\n",
        ladder.medians[1, 1, 1], ladder.medians[1, 2, 1], ladder.medians[2, 1, 1],
        ladder.medians[2, 2, 1])
end

# C2: the graded sampler
# (`coordinate_weights`, q ∝ a^{w_q}) and cloud_ladder's per-channel target d + 2 − w_ℓ.
#   (d) all-ones weights are the unweighted cloud bit for bit;
#   (e) on a MasterSet chart (the chain, k = all) the weighted cloud is the chain smoke's
#       `graded_cloud` (draw at a, q scaled by a^(p−1), the same internals) bit for bit;
#   (f) the targets are d + 2 − w_ℓ with d the chart's weighted word degree (the always-stored
#       `(0)` does not count), the slopes are the log–log fits of the ladder's own medians, and an
#       amplitude cut reports no target.
@testset "C2: the graded sampler and the per-channel target" begin
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    p = 3
    mset = all_multiindices_up_to(3, p; min_degree = 1)
    rset = resonance_set_from_complex_normal_form_style(
        mset, Vector{ComplexF64}(chain.values[1:2]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    for target in 1:2
        RES.set_resonance!(rset, target, monomial_id(mset, SVector(0, 0, 1)), true)
    end
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    weights = regularity_letter_weights([0.5, 0.5])                      # [2, 1, 1]
    charts = map([1, 2]) do d
        W, R = solve_cohomological_problem(
            chain.model, ms, mset, rset; max_word_degree = d,
            letter_weights = weights, word_rule = :input, show_progress = false)
        (; W, R, label = "d = $d")
    end
    cw = master_set_coordinate_weights(ms, p; n_external = 1)
    @test cw == [1, 1, 3, 3, 3, 3, 1]
    amps = [0.02, 0.05]
    kwargs = (; amplitudes = amps, n_samples = 12, seed = 5)
    plain = cloud_ladder(charts, chain.model; kwargs...)
    ones_ = cloud_ladder(charts, chain.model; kwargs..., coordinate_weights = ones(Int, 7))
    @test isequal(ones_, plain)                                           # (d)
    graded = cloud_ladder(charts, chain.model; kwargs..., coordinate_weights = cw)
    # (e) the chain smoke's graded_cloud (examples/28_multiplicative_chain/checks/bundle_chart_smoke.jl)
    manual = similar(graded.medians)
    for (ci, c) in enumerate(charts), (ai, a) in enumerate(amps)

        rng = Xoshiro(5)
        plan = SignaturePlan(word_set(c.W))
        chen = ChenCache(Float64, plan)
        z = zeros(ComplexF64, 7)
        norms = [Float64[] for _ in 1:3]
        for _ in 1:12
            SIE._sample_stochastic_point!(z, a, rng)
            z[3:6] .*= a^(p - 1)
            sig = SIE._sample_signatures(plan, chen, a, SIE.RESIDUAL_PATH_STEPS, rng)
            r = stochastic_invariance_error_residual(chain.model, c.W, c.R, z, sig)
            foreach(ch -> push!(norms[ch], norm(@view r[:, :, ch])), 1:3)
        end
        foreach(ch -> (manual[ci, ai, ch] = nan_median(norms[ch])), 1:3)
    end
    @test graded.medians == manual
    @test graded.medians != plain.medians
    # a chart's own field overrides the keyword
    own = cloud_ladder([(; charts[1]..., coordinate_weights = cw)], chain.model; kwargs...)
    @test own.medians == graded.medians[1:1, :, :]
    # (f)
    @test graded.degrees == [1, 2]
    @test graded.letter_weights == [[2, 1, 1], [2, 1, 1]]
    @test graded.targets == [1 2 2; 2 3 3]                                # d + 2 − w_ℓ
    for c in 1:2, ch in 1:3

        hand = MORFETransientsWords.ExperimentControls.log_slope(
            amps, graded.medians[c, :, ch]; floor = 0.0, ceiling = Inf, keep = 2).slope
        @test graded.slopes[c, ch] ≈ hand
    end
    cut = cloud_ladder(charts[1:1], chain.model; kwargs..., path_amplitude = 0.05)
    @test all(isnan, cut.targets)
    table = format_cloud_ladder(graded; channel_names = ("drift", "gust", "param"))
    print(table)
    @test occursin("target d + 2 − w", table)
    @test_throws DimensionMismatch cloud_ladder(charts, chain.model; kwargs..., coordinate_weights = [
        1, 1, 3])
end

end # module
