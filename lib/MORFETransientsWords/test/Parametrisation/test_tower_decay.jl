module TowerDecayTests

# The tower-decay diagnostic, and — on the linear additive chain — the
# additive theorem's tower itself (theory chapter, Proposition `additive`, eq. (2)):
#     W_{0,(ℓ 0^k)} = (A_⊥)^k Π_⊥ B⁻¹ G_ℓ,   Π_⊥ = I − Y_S X_Sᴴ B,   A_⊥ = Π_⊥ B⁻¹ A,
# with the level-1 master slot flagged (projected forcing). `γ = 0` is the σ monomial here:
# the additive scale is a frozen external coordinate, so the pure-history sector sits at e_σ.

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))

@testset "the additive tower is (A_⊥)^k Π_⊥ B⁻¹ G, and the report reads it" begin
    chain = chain_model(; n = 3, kappa = 0.0, amplitude = 1.0)
    sol = chain_solution(chain; order = 3, word_degree = 8)
    W = sol.W
    n = chain.n
    rom = 2
    B = chain.B1
    A = chain.A
    Y = chain.right[:, 1:rom]
    X = chain.left[:, 1:rom]
    P_perp = I - Y * (X' * B)
    A_perp = P_perp * (B \ A)
    G = ComplexF64[i == n + 1 ? 1.0 : 0 for i in 1:(2n)]
    w0 = P_perp * (B \ G)
    set = word_set(W)
    C = coefficients(W)
    e_sigma = monomial_id(sol.mset, SVector(0, 0, 1))
    id = Int(WD.child_id(set, WD.EMPTY_WORD_ID, 1))
    expected = copy(w0)
    k = 0
    while id != 0
        @test maximum(abs, C[:, 1, e_sigma, id] .- expected) <=
              1e-10 * max(maximum(abs, expected), 1e-300)
        id = Int(WD.child_id(set, id, 0))
        expected = A_perp * expected
        k += 1
    end
    @test k >= 3                       # (g), (g,0), (g,0,0) at least were read
    io = IOBuffer()
    rows = tower_decay_report(W; io, top = 3)
    text = String(take!(io))
    @test occursin("tower decay", text) && occursin("h_max", text)
    @test !isempty(rows)
    r = only(filter(x -> x.monomial == SVector(0, 0, 1), rows))
    @test all(>(0), r.ratios)
    # the report's ratios are the tower's own: ‖A_⊥^{k+1} w‖ / ((k+1) ‖A_⊥^k w‖)
    ws = [w0]
    for _ in 1:(length(r.norms) - 1)
        push!(ws, A_perp * ws[end])
    end
    for (k, ratio) in enumerate(r.ratios)
        @test ratio ≈ norm(ws[k + 1]) / (k * norm(ws[k])) rtol = 1e-8
    end
end

# G3: the drift-tail identity at a monomial γ ≠ e_σ,
#     W_{γ,P·0} = Π_S B⁻¹ L_γ W_{γ,P},   L_γ = A − ⟨γ,λ⟩ B   (formed explicitly),
# Π_S = I − Y_S X_Sᴴ B for the slot's border rows S. With every master row flagged at every
# monomial (built by hand: MORFE's graph style leaves the off-diagonal linear slots unflagged)
# S is the master pair and Π_S = Π_⊥ — the plan's statement; under normal-form style S is the
# resonant row only. On the linear chain with the parametric ground-spring letter alone and
# `:deep`. The identity is the drift-channel invariance equation at P·0 once the leading-drift
# words of W and R vanish (Theorem A, G4): the only shuffle of P·0's prefix with a live reduced
# factor is (P, ∅), whose reduced word is (0) — and ⟨γ,λ⟩ ≠ 0 is what the e_σ test above could
# not see (there L_γ = A).
@testset "G3: W_{γ,P·0} = Π_S B⁻¹ L_γ W_{γ,P} at γ ≠ e_σ (L_γ = A − ⟨γ,λ⟩B)" begin
    chain = chain_model(;
        n = 3, kappa = 0.0, multiplicative = 0.3, localised = true, gust = false)
    rom, nvar = 2, 3
    mset = all_multiindices_up_to(nvar, 2; min_degree = 1)
    λ = Vector{ComplexF64}(chain.values[1:rom])
    all_flagged = RES.empty_resonance_set(mset, rom)
    all_flagged.inner_resonances .= true
    normal_form = resonance_set_from_complex_normal_form_style(mset, λ, 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    B = chain.B1
    A = chain.A
    Y = chain.right[:, 1:rom]
    X = chain.left[:, 1:rom]
    P_perp = I - Y * (X' * B)
    for (label, resonance) in (("every master row flagged (Π_S = Π_⊥)", all_flagged),
        ("normal-form style", normal_form))
        W, R = solve_cohomological_problem(chain.model, mset, λ, chain.right[:, 1:rom],
            chain.left[:, 1:rom], resonance; max_word_degree = 7,
            show_progress = false)
        set = word_set(W)
        C = coefficients(W)
        checked = 0
        worst = 0.0
        for (γ, s_γ) in ((SVector(1, 0, 0), λ[1]), (SVector(0, 1, 0), λ[2]))
            m = monomial_id(mset, γ)
            S = findall(resonance.inner_resonances[:, m])
            P_S = I - Y[:, S] * (X[:, S]' * B)
            label == "normal-form style" || @test P_S ≈ P_perp
            L = A - s_γ * B
            id = Int(WD.child_id(set, WD.EMPTY_WORD_ID, 1))
            next = Int(WD.child_id(set, id, 0))
            while next != 0
                predicted = P_S * (B \ (L * C[:, 1, m, id]))
                gap = norm(C[:, 1, m, next] .- predicted) / max(norm(predicted), 1e-300)
                worst = max(worst, gap)
                checked += 1
                @test gap <= 1e-10
                id, next = next, Int(WD.child_id(set, next, 0))
            end
        end
        println("  G3 [", label, "]: ", checked,
            " tower rungs at γ = e_1, e_2; worst relative gap ", worst)
        # G4 on a deep R (example 21's R stops at level one): Theorem A on R here too.
        Rc = coefficients(R)
        drift = word_id(set, Word(0))
        leading = [id
                   for (id, w) in enumerate(set.words)
                   if !isempty(w) && first(WD.letters(w)) == 0 && id != drift]
        support = reduced_word_support(R)
        println("  G4 on this deep R [", label, "]: R occupies ",
            support.words, " words to level ",
            support.level, "; max |R| at the ", length(leading), " leading-drift words ",
            maximum(abs, Rc[:, :, leading]), " (max |R| ", maximum(abs, Rc), ")")
        @test support.level >= 3
        @test maximum(abs, Rc[:, :, leading]) <= 1e-14 * maximum(abs, Rc)
        @test checked == 6                     # (s)→(s,0)→(s,0,0)→(s,0,0,0) at e_1 and e_2
        # non-vacuous: the level-1 slot at e_1 is live and ⟨γ,λ⟩ matters (L_γ ≠ A)
        m1 = monomial_id(mset, SVector(1, 0, 0))
        w1 = Int(WD.child_id(set, WD.EMPTY_WORD_ID, 1))
        w10 = Int(WD.child_id(set, w1, 0))
        @test norm(C[:, 1, m1, w1]) > 1e-3
        @test norm(C[:, 1, m1, w10] .- P_perp * (B \ (A * C[:, 1, m1, w1]))) >
              1e-3 * norm(C[:, 1, m1, w10])
    end
end

end # module
