module ControlsTests

# The controls of the multiplicative chapter.
#   control 1 — `deterministic_shadow(W, R; noise_column = :full)`: the deterministic chart
#               with the FULL one-letter column of R (the parametric projection).
# Control 2 (`QuasiStatic`, the parameter as an external coordinate held on its record) was
# removed with its evaluator.
# On an additive model control 1 is the old control to the bit; on the multiplicative chain
# it differs by exactly the level-1 parametric projection, and only there.

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

@testset "control 1: the full one-letter column" begin
    additive = chain_solution(chain_model(; n = 3, kappa = 0.35); order = 3, word_degree = 4)
    old = deterministic_shadow(additive.W, additive.R)
    new = deterministic_shadow(additive.W, additive.R; noise_column = :full)
    # Additive: the one-letter column has master-degree-0 entries only, so the two agree.
    @test coefficients(old.W) == coefficients(new.W)
    @test coefficients(old.R) == coefficients(new.R)
    @test_throws ArgumentError deterministic_shadow(additive.W, additive.R; noise_column = :none)

    multiplicative = chain_solution(
        chain_model(; n = 3, kappa = 0.35, multiplicative = 0.2);
        order = 3, word_degree = 4)
    W, R = multiplicative.W, multiplicative.R
    old_m = deterministic_shadow(W, R)
    new_m = deterministic_shadow(W, R; noise_column = :full)
    @test coefficients(old_m.W) == coefficients(new_m.W)
    words = word_set(W)
    letter_p = Int(WD.child_id(words, WD.EMPTY_WORD_ID, 2))     # the parametric letter's one-letter word
    letter_g = Int(WD.child_id(words, WD.EMPTY_WORD_ID, 1))     # the additive gust's
    drift = Int(WD.child_id(words, WD.EMPTY_WORD_ID, 0))
    diff = coefficients(new_m.R) .- coefficients(old_m.R)
    # The difference sits at the parametric letter's one-letter word only …
    for w in axes(diff, 3)
        w == letter_p && continue
        @test all(iszero, @view diff[:, :, w])
    end
    # … at master-degree ≥ 1 monomials (the level-1 parametric projection at z₁, z̄₁ and
    # the master-degree ≥ 1 part of the rest), and it is the solved coefficient itself.
    degrees = [sum(e[1:2]) for e in multiplicative.mset.exponents]
    for (m, d) in enumerate(degrees)
        if d == 0
            @test all(iszero, @view diff[:, m, letter_p])
        else
            @test diff[:, m, letter_p] == coefficients(R)[:, m, letter_p]
        end
    end
    z1 = monomial_id(multiplicative.mset, SVector(1, 0, 0))
    @test any(!iszero, @view coefficients(new_m.R)[1:2, z1, letter_p])   # the projection exists
    @test all(iszero, @view coefficients(old_m.R)[1:2, z1, letter_p])   # and the old control lacks it
    # Words of level ≥ 2 are zero in both, the drift word is the solve's in both.
    for w in axes(coefficients(R), 3)
        words.levels[w] >= 2 && @test all(iszero, @view coefficients(new_m.R)[:, :, w])
    end
    @test coefficients(new_m.R)[:, :, drift] == coefficients(R)[:, :, drift]
    @test coefficients(new_m.R)[:, :, letter_g] == coefficients(old_m.R)[:, :, letter_g]
end

@testset "zero_cross_terms: control row B" begin
    # Parametric (localised ground spring) + an additive gust: the chart has cross terms.
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    sol = chain_solution(chain; order = 3, word_degree = 4)
    W, R = sol.W, sol.R
    b = zero_cross_terms(W, R)
    det = deterministic_shadow(W, R; noise_column = :full)
    words = word_set(W)
    empty = WD.EMPTY_WORD_ID
    master_degree = [sum(e[1:2]) for e in sol.mset.exponents]
    cb, cw, cd = coefficients(b.W), coefficients(W), coefficients(det.W)
    # (i) the deterministic sector is the deterministic chart's, bit for bit
    @test cb[:, :, :, empty] == cd[:, :, :, empty]
    @test cb[:, :, :, empty] == cw[:, :, :, empty]
    # (ii) every cross term is zero …
    for w in axes(cb, 4), m in eachindex(master_degree)

        w == empty && continue
        master_degree[m] >= 1 && @test all(iszero, @view cb[:, :, m, w])
    end
    # … and the chart HAD cross terms to delete (the parametric level-1 word at e₁)
    letter_p = Int(WD.child_id(words, empty, 2))
    z1 = monomial_id(sol.mset, SVector(1, 0, 0))
    @test any(!iszero, @view cw[:, :, z1, letter_p])
    # (iii) the pure-history sector survives (the additive kick at e_σ)
    for w in axes(cb, 4), m in eachindex(master_degree)

        master_degree[m] == 0 && @test cb[:, :, m, w] == cw[:, :, m, w]
    end
    # (iv) R is untouched
    @test coefficients(b.R) == coefficients(R)
    # (v) on a parametric-only channel W_{0,I} = 0 identically: B is the deterministic chart
    #     with the full shallow R
    para = chain_solution(
        chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3,
            localised = true, amplitude = 0.0);
        order = 3,
        word_degree = 4)
    bp = zero_cross_terms(para.W, para.R)
    detp = deterministic_shadow(para.W, para.R; noise_column = :full)
    @test coefficients(bp.W) == coefficients(detp.W)
    @test coefficients(bp.R) == coefficients(para.R)
    # (vi) additive fixture: W_{0,I} intact — compare the history column against restrict_rows
    add = chain_solution(chain_model(; n = 3, kappa = 0.35); order = 3, word_degree = 4)
    ba = zero_cross_terms(add.W, add.R)
    sub = restrict_rows(ba.W, 1:size(coefficients(add.W), 1))
    for w in axes(coefficients(add.W), 4)
        w == empty && continue
        for m in eachindex(master_degree)
            master_degree[m] == 0 &&
                @test coefficients(sub)[:, :, m, w] == coefficients(add.W)[:, :, m, w]
        end
    end
end

end # module
