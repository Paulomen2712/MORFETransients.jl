module TheoremATests

# Theorem A: every
# time-leading word `(0)·J`, `J ≠ ∅`, is zero, so the word-set builder drops the ones the set does not
# need for closure and the solver writes the zeros of the rest without solving them.
#
#   T-A1  the reduction on a hand-counted set, and on the capped family C(L, 2) → A(L, 2),
#         |A(L, 2)| = (L + 1)(L + 3) (1 763 at L = 40);
#   T-A2  the chain (three masses, cubic, a parametric and an additive letter) and example 28's chain
#         (six masses, quadratic + cubic, the parametric BV letter): solved the old way (rule off),
#         every time-leading coefficient of W and R is exactly zero; solved the new way, the set is
#         the old set's reduction and every coefficient on it is bit-identical.

using LinearAlgebra
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "..", "Propagation", "chain_fixture.jl"))

const WD = MORFETransientsWords.Words

function subsequence_closed(set)
    words = Set(collect.(WD.letters.(set.words)))
    for w in words, mask in 0:(2 ^ length(w) - 1)

        u = [w[i] for i in eachindex(w) if (mask >> (i - 1)) & 1 == 1]
        u in words || return false
    end
    return true
end

@testset "T-A1: the reduction keeps the closure and drops the rest" begin
    old = try
        WD._THEOREM_A[] = false
        words_up_to_degree(1, 4)
    finally
        WD._THEOREM_A[] = true
    end
    new = words_up_to_degree(1, 4)
    dropped = sort([collect(WD.letters(w))
                    for w in old.words if WD.find_in_set(new, w) === nothing])
    @test dropped == [[0, 0], [0, 1, 1]]          # (1,0,0) and (1,0,1,1) are above degree 4
    @test WD.find_in_set(new, Word(0, 1)) !== nothing    # kept: a substring of (1, 0, 1)
    @test length(new) == length(old) - 2
    @test new == drop_time_leading_words(old)
    @test subsequence_closed(new)
    @test !is_time_leading(Word(0)) && !is_time_leading(Word()) &&
          is_time_leading(Word(0, 0))
    # The capped family of the chain study: words over {0, X} with ≤ 2 X letters and ≤ L dt letters.
    for L in (4, 6)
        capped = Word[]
        for n_x in 0:2, n_t in 0:L,
            positions in Iterators.product(ntuple(_ -> 0:n_t, n_x)...)
            issorted(positions) || continue
            w = Int[]
            k = 1
            for t in 0:n_t
                while k <= n_x && positions[k] == t
                    push!(w, 1)
                    k += 1
                end
                t < n_t && push!(w, 0)
            end
            push!(capped, Word(w))
        end
        C = WordSet(unique(capped); noise_count = 1, letter_weights = [2, 2])
        A = drop_time_leading_words(C)
        @test length(A) == (L + 1) * (L + 3)
        @test subsequence_closed(C) && subsequence_closed(A)
        @test all(
            w -> !is_time_leading(w) || WD.find_in_set(A, w) === nothing ||
                 count(==(1), WD.letters(w)) <= 1,
            C.words)
    end
end

function both_ways(solve)
    old = try
        WD._THEOREM_A[] = false
        solve()
    finally
        WD._THEOREM_A[] = true
    end
    return old, solve()
end

function check_both(label, old, new)
    set_o, set_n = word_set(old.W), word_set(new.W)
    Wo, Ro, Wn, Rn = coefficients(old.W), coefficients(old.R), coefficients(new.W),
    coefficients(new.R)
    leading = [id for (id, w) in enumerate(set_o.words) if is_time_leading(w)]
    @test !isempty(leading)
    @test all(iszero, Wo[:, :, :, leading])                      # Theorem A, exactly
    @test all(iszero, Ro[:, :, leading])
    @test all(iszero, Wo[:, :, :, WD.find_in_set(set_o, Word(0))])  # the time word's chart coefficient
    @test set_n == drop_time_leading_words(set_o)
    ids_o = [WD.find_in_set(set_o, w) for w in set_n.words]
    @test Wn == Wo[:, :, :, ids_o]                                # bit-identical on the kept words
    @test Rn == Ro[:, :, ids_o]
    @printf("  T-A2 %s: %d words → %d (%d time-leading dropped, %d kept as zeros); max |W| %.3e\n",
        label,
        length(set_o), length(set_n), length(set_o) - length(set_n),
        count(is_time_leading, set_n.words),
        maximum(abs, Wo))
end

@testset "T-A2: time-leading coefficients are zero, the kept ones bit-identical" begin
    # The chain: three masses, cubic on mass 1, a parametric (multiplicative) and an additive letter.
    chain = chain_model(;
        n = 3, kappa = 0.35, multiplicative = 0.3, localised = true, gust = true)
    mset = all_multiindices_up_to(3, 3; min_degree = 1)
    λ = Vector{ComplexF64}(chain.values[1:2])
    rs = resonance_set_from_complex_normal_form_style(mset, λ, 1.0e-10; external_eigenvalues = ComplexF64[0])
    old, new = both_ways(() -> NamedTuple{(:W, :R)}(solve_cohomological_problem(
        chain.model, mset, λ,
        chain.right[:, 1:2], chain.left[:, 1:2], rs; max_word_degree = 6, show_progress = false)))
    check_both("chain (gust + parametric, degree 6)", old, new)

    # Example 28's chain: six masses, quadratic + cubic on mass 1, the parametric BV ground-spring letter.
    n = 6
    masses = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8]
    M = diagm(masses)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 4.0
        if i < n
            K[i, i] += 18.0
            K[i + 1, i + 1] += 18.0
            K[i, i + 1] -= 18.0
            K[i + 1, i] -= 18.0
        end
    end
    A = ComplexF64[zeros(n, n) I(n); -K -(0.04M + 0.002K)]
    B = ComplexF64[I(n) zeros(n, n); zeros(n, n) M]
    cubic = MLM.MultilinearMap((r, a, b, c) -> (r[n + 1] -= 0.35 * a[1] * b[1] * c[1]),
        (3,); fully_asymmetric = false)
    quadratic = MLM.MultilinearMap((r, a, b) -> (r[n + 1] -= 8.0 * a[1] * b[1]), (2,); fully_asymmetric = false)
    base = NthOrderModel((-A, B), (quadratic, cubic))
    vals, right = eigen(A, B)
    o = sortperm(abs.(vals))
    vals, right = vals[o], right[:, o]
    for j in axes(right, 2)
        right[:, j] .*= conj(right[1, j]) / abs(right[1, j])
    end
    left = inv(B * right)'
    Kp = zeros(n, n)
    Kp[1, 1] = 4.0
    model = StochasticFullOrderModel(base,
        (LoadContribution(base;
            linear_terms = (ComplexF64[zeros(n, n) zeros(n, n); -0.3 .* Kp zeros(n, n)],)),))
    mset28 = all_multiindices_up_to(2, 3; min_degree = 1)
    λ28 = Vector{ComplexF64}(vals[1:2])
    rs28 = resonance_set_from_complex_normal_form_style(mset28, λ28, 1.0e-10)
    old, new = both_ways(() -> NamedTuple{(:W, :R)}(solve_cohomological_problem(
        model, mset28, λ28, right[:, 1:2],
        left[:, 1:2], rs28; max_word_degree = 8, letter_weights = [2, 2], show_progress = false)))
    check_both("page 28's chain (parametric BV letter, level 4)", old, new)
end

end # module
