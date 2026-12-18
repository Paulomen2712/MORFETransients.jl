module ParametricLevel1Tests

# The level-1 parametric slots of the single-master chart, by hand (example 28's hand-derived
# coefficients), on the chain fixture with a localised parametric
# channel and an additive gust letter beside it — the complex-normal-form rule:
#   `R[1, e₁, (g_p)] = X₁ᴴL_gY₁`, `R[2, e₁, (g_p)] = 0`, `W_{e₁,(g_p)} = B⁻¹L_gY₁ − Y₁R₁`.
# The conjugate master row of a parametric letter is bordered on the `MasterSet` chart, where
# every letter word borders on every kept row (`test_kept_letters.jl`); the single-master chart
# follows the caller's resonance set.

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))

@testset "the level-1 parametric slots, by hand" begin
    chain = chain_model(; n = 3, kappa = 0.35, multiplicative = 0.3, localised = true)
    rom, nvar = 2, 3
    mset = all_multiindices_up_to(nvar, 3; min_degree = 1)
    values = Vector{ComplexF64}(chain.values[1:rom])
    Y = chain.right[:, 1:rom]
    X = chain.left[:, 1:rom]
    L_g = chain.model.diffusions[2].linear_terms[1]
    rs = resonance_set_from_complex_normal_form_style(mset, values, 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    sigma_id = monomial_id(mset, SVector(0, 0, 1))
    for target in 1:rom
        RES.set_resonance!(rs, target, sigma_id, true)
    end
    W, R = solve_cohomological_problem(chain.model, mset, values, Y, X, rs;
        max_word_degree = 4, show_progress = false)
    e1 = monomial_id(mset, SVector(1, 0, 0))
    r1 = X[:, 1]' * (L_g * Y[:, 1])
    r2 = X[:, 2]' * (L_g * Y[:, 1])
    @test abs(r2) > 1e-6                     # the conjugate projection is not empty here
    words = word_set(W)
    gp = Int(WD.child_id(words, WD.EMPTY_WORD_ID, 2))
    cR = coefficients(R)
    cW = coefficients(W)
    @test abs(cR[1, e1, gp] - r1) <= 1e-12 * abs(r1)
    @test iszero(cR[2, e1, gp])
    hand = chain.B1 \ (L_g * Y[:, 1]) .- Y[:, 1] .* r1
    @test maximum(abs, cW[:, 1, e1, gp] .- hand) <= 1e-12 * maximum(abs, hand)
end

end # module
