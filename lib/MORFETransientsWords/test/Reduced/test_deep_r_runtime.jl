# The deep-`R` runtime.
#
#   A2  `integrate_reduced_trajectory!` accepts a deep `R`: bit-identical to `integrate_reduced`
#       (the full Chen signature); the shallow fast path untouched
#   A3  against an independent plain loop over (z, J) (`test/Fitting/heun_oracle.jl`, no `src/`
#       call) on the slow–fast toy of example 40 with a hand-set deep `R`: 1e-12
#   A5  a (deep) solve on a two-dof parametric fixture (example 11's pencil, the
#       ground spring of mass 2 modulated — example 41's model) runs through A2 and satisfies
#       `P W(z, J) = z` in the graph style
#
# Runs standalone: `julia --project=test test/Reduced/test_deep_r_runtime.jl`.

using MORFE
using MORFETransients
using MORFETransientsWords
using MORFETransientsWords: integrate_reduced_trajectory, integrate_reduced_trajectory!
using Test
using LinearAlgebra
using Random
using Printf

include(joinpath(@__DIR__, "..", "Fitting", "heun_oracle.jl"))

const _DRMI = MORFE.Multiindices
const _DRWD = MORFETransientsWords.Words
const _DRRP = MORFETransientsWords.WordIntegration

deep_find_monomial(mset, γ) = _DRMI.find_in_set(mset, collect(Int, γ))::Int
deep_find_word(wset, w) = _DRWD.find_in_set(wset, Word(Tuple(w)))::Int

# The slow–fast toy of example 40 at β = 0.5: `R₀ = λz + β z³ Σ_M c_M J_M`, `R₁ = εz`, with the
# closed-form `c_M` of the β = 0 graph (`c_∅ = 1/(2λ − μ)`, words starting with the drift letter
# zero). Complete words to level 3, so `R` reads `J_M` for `M` up to level 2.
function deep_toy_terms(; λ = -0.1, μ = -1.0, ε = 0.3, β = 0.5, L = 3)
    c0 = 1 / (2λ - μ)
    c(M) = isempty(M) ? c0 :
           (M[1] == 0 ? 0.0 :
            c0 * (-2ε)^count(==(1), M) * (μ - 2λ)^count(==(0), M))
    terms = [(; c = [λ], γ = [1], word = [0]), (; c = [ε], γ = [1], word = [1])]
    for M in oracle_words(1, L - 1)
        cM = c(M)
        cM == 0 && continue
        push!(terms, (; c = [β * cM], γ = [3], word = vcat(M, 0)))
    end
    return terms
end

# Two channels, two variables, words to level 3: prefixes that are not suffix-closed within
# the prefix set (`(1, 0)` needs `(0)` as a Chen factor), cross-channel words, a constant.
const DEEP_TWO_CHANNEL_TERMS = [
    (; c = [-0.4, 0.1], γ = [1, 0], word = [0]),
    (; c = [0.05, -0.3], γ = [0, 1], word = [0]),
    (; c = [0.2, 0.0], γ = [1, 0], word = [1]),
    (; c = [0.0, 0.15], γ = [0, 0], word = [2]),
    (; c = [0.3, -0.2], γ = [2, 1], word = [1, 0]),
    (; c = [-0.1, 0.25], γ = [1, 0], word = [2, 1]),
    (; c = [0.4, 0.1], γ = [1, 1], word = [1, 0, 2]),
    (; c = [0.05, 0.05], γ = [0, 0], word = [0, 2, 1])
]

function deep_container(terms, d, p, L, noise)
    mset = _DRMI.all_multiindices_up_to(d, p)
    wset = words_up_to_level(noise, L)
    W = StochasticParametrisation(
        DenseStratonovichPolynomial(
            zeros(d, 1, length(mset), length(wset)), mset, wset), 0)
    for j in 1:d
        W.poly.coefficients[
            j, 1, deep_find_monomial(mset, [i == j ? 1 : 0 for i in 1:d]), 1] = 1
    end
    R = StochasticReducedDynamics(
        DenseStratonovichPolynomial(
            zeros(d, length(mset), length(wset)), mset, wset), 0)
    oracle_to_container!(
        R.poly.coefficients, terms, mset, wset, deep_find_monomial, deep_find_word)
    return W, R
end

@testset "Deep-R runtime" begin
    @testset "A3: deep R against the plain (z, J) loop" begin
        rng = MersenneTwister(5)
        terms = deep_toy_terms()
        W, R = deep_container(terms, 1, 3, 3, 1)
        @test reduced_word_support(R).level == 3
        n, h = 2000, 5e-4
        X, _ = oracle_sine_driver(rng; amplitude = 1.0)
        inc = oracle_increments(X, h, n)
        for T in (Float64, ComplexF64)
            cache = IntegrationCache(T, W, R)
            z = integrate_reduced_trajectory(R, T[0.3], inc, cache)
            Zo, _, _ = oracle_heun(terms, [0.3], inc, 1, 3; restart_steps = n, T)
            err = maximum(abs, z .- Zo) / maximum(abs, Zo)
            @printf("  A3 (%s, one window): max |z_A2 − z_oracle| / max |z| = %.2e\n", T,
                err)
            @test err <= 1e-12
        end
    end

    @testset "A2: bit-identical to integrate_reduced (the full Chen signature)" begin
        rng = MersenneTwister(6)
        cases = (
            ("toy, 1 channel", deep_toy_terms(), 1, 3, 3, 1, [0.3]),
            ("2 channels, 2 variables", DEEP_TWO_CHANNEL_TERMS, 2, 3, 3, 2, [0.2, -0.1])
        )
        for (name, terms, d, p, L, noise, z0) in cases
            W, R = deep_container(terms, d, p, L, noise)
            n, h = 1500, 1e-3
            inc = zeros(noise + 1, n)
            inc[1, :] .= h
            inc[2:end, :] .= 0.5 .* sqrt(h) .* randn(rng, noise, n)
            for T in (Float64, ComplexF64)
                cache = IntegrationCache(T, W, R)
                full, _ = integrate_reduced(R, T.(z0), inc, cache)
                deep = integrate_reduced_trajectory(R, T.(z0), inc, cache)
                @test deep == full
            end
            # the closure the deep path carries, against the word set it reads from
            plan, targets = _DRRP._deep_signature_plan(R, word_set(R))
            @printf("  A2 (%s): %d of %d words carried (the substring closure of R's prefixes)\n",
                name, length(plan.word_set), length(word_set(R)))
            @test length(plan.word_set) < length(word_set(R))
            @test all(>(0), targets)
        end

        # The shallow path is the old one: a level-1 R takes it, and it still equals the full form.
        shallow_terms = [t for t in DEEP_TWO_CHANNEL_TERMS if length(t.word) == 1]
        W, R = deep_container(shallow_terms, 2, 3, 3, 2)
        @test _DRRP._support_level(R, word_set(R)) == 1
        inc = zeros(3, 800)
        inc[1, :] .= 1e-3
        inc[2:3, :] .= 0.03 .* randn(rng, 2, 800)
        cache = IntegrationCache(ComplexF64, W, R)
        full, _ = integrate_reduced(R, ComplexF64[0.2, -0.1], inc, cache)
        @test integrate_reduced_trajectory(R, ComplexF64[0.2, -0.1], inc, cache) == full
    end

    @testset "A5: a :deep solve runs through A2; P W(z, J) = z in the graph style" begin
        # Example 11's pencil (two unit masses, ground springs 1, coupling 17.5, Rayleigh
        # (3/175, 1/350), the cubic 7.7 on mass 1), first order in (q, v), with the ground
        # spring of mass 2 modulated: `k_g,2 → k_g,2 (1 + ε Ẋ)`, the letter `−ε K_p q ∘ dX` on the
        # momentum rows (example 41's model; see its README for why mass 2's ground spring).
        kg, kc, κ, ε = 1.0, 17.5, 7.7, 0.1
        Mm = Matrix{Float64}(I, 2, 2)
        K = [kg+kc -kc; -kc kg+kc]
        C = (3 / 175) .* Mm .+ (1 / 350) .* K
        B1 = ComplexF64[I(2) zeros(2, 2); zeros(2, 2) Mm]
        A = ComplexF64[zeros(2, 2) I(2); -K -C]
        Kp = [0.0 0.0; 0.0 kg]
        LG = ComplexF64[zeros(2, 2) zeros(2, 2); -ε .* Kp zeros(2, 2)]
        cubic = MultilinearMap((r, a, b, c) -> (r[3] -= κ * a[1] * b[1] * c[1]), (3,);
            fully_asymmetric = false)
        base = NthOrderModel((-A, B1), (cubic,))
        model = StochasticFullOrderModel(base, (LoadContribution(base; linear_terms = (LG,)),))
        values, right = eigen(Matrix(A), Matrix(B1))
        left = inv(Matrix(B1) * right)'
        slowest = sortperm(abs.(values))[1:2]             # the slow pair
        slot = slowest[findfirst(i -> imag(values[i]) > 0, slowest)]
        y = right[:, slot]
        y = y * (conj(y[1]) / abs(y[1]))
        x = left[:, slot]
        x = x / conj(x' * B1 * y)
        λm = ComplexF64[values[slot], conj(values[slot])]
        Y = hcat(y, conj(y))
        Xl = hcat(x, conj(x))
        mset = _DRMI.all_multiindices_up_to(2, 3; min_degree = 1)
        res = resonance_set_from_graph_style(mset, λm, ComplexF64[], ComplexF64[], 1e-10)
        res.inner_resonances .= true            # graph style at every word, degree 1 included
        t_solve = @elapsed begin
            W, R = solve_cohomological_problem(model, mset, λm, Y, Xl, res;
                max_word_degree = 6, letter_weights = [2, 2], word_rule = :all,
                show_progress = false)
        end
        support = reduced_word_support(R)
        @printf("  A5: solved in %.1f s; R carries %d words, deepest %s (level %d)\n",
            t_solve, support.words, string(support.deepest_word), support.level)
        @test support.level >= 2

        # P W(z, J) = z slot by slot: e_j at (e_j, ∅), zero elsewhere
        P = Xl' * B1
        Cw = coefficients(W)
        worst = 0.0
        for w in axes(Cw, 4), m in axes(Cw, 3)

            target = zeros(ComplexF64, 2)
            if w == 1 && sum(mset.exponents[m]) == 1
                target[findfirst(==(1), mset.exponents[m])] = 1
            end
            worst = max(worst, norm(P * vec(Cw[:, :, m, w]) - target))
        end
        @printf("  A5: max over slots ‖P W_{γ,I} − [γ = e_j, I = ∅] e_j‖ = %.2e\n", worst)
        @test worst <= 1e-10

        # through A2, against the full signature, and P W(z, J) = z along the path
        rng = MersenneTwister(8)
        n, h = 1000, 1e-3
        Xd, _ = oracle_sine_driver(rng; amplitude = 0.5)
        inc = oracle_increments(Xd, h, n)
        cache = IntegrationCache(W, R)
        z0 = ComplexF64[0.05, 0.05]
        full, sig = integrate_reduced(R, z0, inc, cache)
        deep = integrate_reduced_trajectory(R, z0, inc, cache)
        @test deep == full
        states = reconstruct_trajectory(W, full, sig, cache)
        along = maximum(k -> norm(P * vec(states[:, :, k]) - full[:, k]), 1:(n + 1))
        @printf("  A5: along the path max ‖P W(z_k, J_k) − z_k‖ = %.2e (|z| ≤ %.2e)\n",
            along, maximum(abs, full))
        @test along <= 1e-10

        # the coefficient table for examples 41–42: R's deep slots
        words = word_set(R)
        println("  A5 coefficient table — R on the master row 1, words of level ≥ 2 (|c| > 1e-12):")
        rows = 0
        for w in eachindex(words.words), (m, e) in enumerate(mset.exponents)

            words.levels[w] >= 2 || continue
            c = coefficients(R)[1, m, w]
            abs(c) > 1e-12 || continue
            rows += 1
            rows <= 24 &&
                @printf("    %-14s z^%-8s %+.6e %+.6ei\n", string(words.words[w]),
                    string(Tuple(e)), real(c), imag(c))
        end
        println("    ($rows deep entries on row 1)")
        @test rows > 0
    end
end
