module MastersChartTests

# The multi-master chart
# y = (z, q) — S1 `MasterSet` (the default is the single-master solve bit for bit), S2 the
# weighted grading (q to degree one), S3 the q-row gauge table in the resonance flags, and
# gate G2 on the two-dof chain: W(z, 0) is the single-master chart, R_q's linear part is
# λ_slave, and the q-linear empty-word slots — solved by this package's own bordered
# operator — equal MORFE's multi-master deterministic solve on the same weighted set (the
# independent oracle: a different assembly, second-order-free but a different code base).

using LinearAlgebra
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))
include(joinpath(@__DIR__, "chart_gauge_ablation.jl"))

# The z-only problem exactly as `chain_solution` builds it (normal-form style, e_σ flagged on
# the master rows: the projected gauge).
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

relgap(a, b) = norm(a .- b) / max(norm(b), eps())

@testset "S2: the weighted grading keeps q to degree one" begin
    p = 5
    mset = weighted_multiindex_set(4, p; monomial_weights = [1, 1, p, p])
    expected = Set{SVector{4, Int}}()
    for d in 1:p, a in 0:d

        push!(expected, SVector(a, d - a, 0, 0))
    end
    for d in 0:(p - 1), a in 0:d, j in (3, 4)
        push!(expected, SVector(a, d - a, j == 3, j == 4))
    end
    @test Set(mset.exponents) == expected
    @test length(mset) == 20 + 30
    @test MI.is_downward_closed(mset)
    # graded storage order (the solver's precondition)
    @test issorted([sum(α) for α in mset.exponents])
    # the default is the total-degree set, unchanged
    @test weighted_multiindex_set(3, 4) == all_multiindices_up_to(3, 4; min_degree = 1)
    @test weighted_multiindex_set(3, 4; monomial_weights = [1, 1, 1]) ==
          all_multiindices_up_to(3, 4; min_degree = 1)
    # through a MasterSet: (z, q, σ) with σ weighted like z
    chain = chain_model(; n = 3, kappa = 0.35)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    mw = master_set_multiindex_set(ms, 3; n_external = 1)
    @test all(α -> sum(α[3:6]) <= 1 && sum(α) <= 3, mw.exponents)
    @test count(α -> sum(α[3:6]) == 1, mw.exponents) ==
          4 * length(all_multiindices_up_to(3, 2; min_degree = 0))
end

@testset "S1: with q = ∅ the MasterSet path is the single-master solve, bit for bit" begin
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    mset, rset = z_problem(chain)
    W0, R0 = solve_cohomological_problem(chain.model, mset,
        Vector{ComplexF64}(chain.values[1:2]), chain.right[:, 1:2], chain.left[:, 1:2], rset;
        max_word_degree = 4, show_progress = false)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2)
    W1, R1 = solve_cohomological_problem(chain.model, ms, mset, rset;
        max_word_degree = 4, show_progress = false)
    @test coefficients(W1) == coefficients(W0)
    @test coefficients(R1) == coefficients(R0)
end

@testset "S3: the gauge table" begin
    chain = chain_model(; n = 2, masses = [1.0, 1.1], kappa = 0.35)
    mset_z, rset_z = z_problem(chain)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:4)
    mset = master_set_multiindex_set(ms, 3; n_external = 1)
    rset = master_set_gauge(mset, ms, rset_z)
    flags = rset.inner_resonances
    for (id, α) in enumerate(mset.exponents)
        qdeg = α[3] + α[4]
        if qdeg == 1
            @test flags[3, id] && flags[4, id]                   # q-linear: into R_q
        elseif α == SVector(0, 0, 0, 0, 1)
            @test flags[3, id] && flags[4, id]                   # the noise seed e_σ
        else
            @test !flags[3, id] && !flags[4, id]                 # pure z: stays in W
            zid = monomial_id(mset_z, SVector(α[1], α[2], α[5]))
            @test flags[1:2, id] == rset_z.inner_resonances[1:2, zid]
        end
    end
end

# G2 for the solve and for the chart-gauge ablation. Its empty-word statements —
# (a) at ∅, (b), (c) — are the gauge table's and hold for both; "over every word" is the gauge
# table at the letter words (the ablation), which the solve changes by design: there the kept
# band's letter content is in R (test_kept_letters.jl).
@testset "G2: two-dof chain, k = 1 — W(z, 0) is the single-master chart, R_q = λ_slave, the q-linear slots equal MORFE's multi-master solve" begin
    for gauge in (:ablation, :solve),
        (label, kwargs) in (("cubic + gust", (; kappa = 0.35)),
            ("cubic + quadratic + parametric",
            (; kappa = 0.35, kappa2 = 2.0, multiplicative = 0.3,
                localised = true, gust = false)))

        chain = chain_model(; n = 2, masses = [1.0, 1.1], kwargs...)
        mset_z, rset_z = z_problem(chain)
        ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:4)
        Wz, Rz = solve_cohomological_problem(chain.model, mset_z,
            Vector{ComplexF64}(chain.values[1:2]), chain.right[:, 1:2], chain.left[:, 1:2], rset_z;
            max_word_degree = 3, show_progress = false)
        t0 = time()
        W, R = (gauge === :solve ? solve_cohomological_problem : chart_gauge_ablation)(
            chain.model, ms,
            mset_z, rset_z; max_word_degree = 3, show_progress = false)
        cost = time() - t0
        mset = multiindex_set(W)
        words = word_set(W)
        words_z = word_set(Wz)
        empty = WD.EMPTY_WORD_ID
        drift = word_id(words, Word(0))
        # (a) W(z, 0): every pure-z monomial at the empty word is the single-master chart.
        gaps = Float64[]
        word_gaps = Float64[]
        for (id, α) in enumerate(mset.exponents)
            α[3] + α[4] == 0 || continue
            zid = monomial_id(mset_z, SVector(α[1], α[2], α[5]))
            push!(gaps, relgap(coefficients(W)[:, :, id, empty], coefficients(Wz)[
                :, :, zid, empty]))
            # at the words: identical where no additive seed enters (the parametric fixture)
            for (wid, w) in enumerate(words.words)
                wz = WD.find_in_set(words_z, w)
                push!(word_gaps,
                    norm(coefficients(W)[:, :, id, wid] .-
                         coefficients(Wz)[:, :, zid, wz]) /
                    max(norm(coefficients(Wz)[:, :, :, wz]), eps()))
            end
        end
        @printf("  G2 [%s, %s]: max gap W(z,0) at ∅ %.2e; over every word %.2e; solve %.2f s\n",
            label, gauge, maximum(gaps), maximum(word_gaps), cost)
        @test maximum(gaps) <= 1e-12
        (label == "cubic + gust" || gauge === :solve) || @test maximum(word_gaps) <= 1e-12
        # (b) R_q's linear part is λ_slave, diagonal.
        for j in 1:2
            unit = monomial_id(mset, SVector{5, Int}(ntuple(i -> i == 2 + j, 5)))
            @test coefficients(R)[2 + j, unit, drift] == chain.values[2 + j]
            @test all(iszero, coefficients(R)[setdiff(1:4, 2 + j), unit, drift])
        end
        # (c) the q-linear slots against MORFE's multi-master solve on the same weighted set.
        rset = master_set_gauge(mset, ms, rset_z)
        spectral = MORFE.SpectralDecomposition.SpectralData(;
            diagonal = ms.eigenvalues, right_modes = ms.right, left_modes = ms.left)
        Wm, Rm = MORFE.ParametrisationSolver.solve_parametrisation(
            chain.base, mset, spectral, rset;
            conjugate_permutation = nothing,
            options = MORFE.ParametrisationSolver.ParametrisationOptions(;
                show_progress = false))
        qlinear = [id
                   for (id, α) in enumerate(mset.exponents)
                   if α[3] + α[4] == 1 && sum(α) >= 2]
        gap_W = maximum(relgap(coefficients(W)[:, :, id, empty], Wm.poly.coefficients[:, :, id])
        for id in qlinear)
        gap_R = maximum(norm(coefficients(R)[:, id, drift] .- Rm.poly.coefficients[:, id]) /
                        max(norm(Rm.poly.coefficients[:, qlinear]), eps())
        for id in qlinear)
        gap_all = relgap(coefficients(W)[:, :, :, empty], Wm.poly.coefficients)
        @printf("  G2 [%s, %s]: q-linear slots vs MORFE multi-master: W %.2e, R %.2e (whole ∅ chart %.2e; %d slots)\n",
            label, gauge, gap_W, gap_R, gap_all, length(qlinear))
        @test gap_W <= 1e-10
        @test gap_R <= 1e-10
        @test gap_all <= 1e-10
    end
end

end # module
