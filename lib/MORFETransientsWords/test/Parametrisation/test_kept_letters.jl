module KeptLettersTests

# The MasterSet solve borders
# every letter word on every kept row. On page 28's chain in the chain smoke's form (three masses
# here, quadratic + cubic on mass 1, the localised ground spring on two letters — white and
# bounded-variation — graded [2, 1, 2], `word_rule = :input`):
#
#   (a) at every monomial and every word carrying a letter, the chart's kept-band content
#       `X_keptᴴ B W_{γ,I}` is zero to round-off (k = all, and k = 1 of 2), against
#       the content the chart-gauge ablation (`chart_gauge_ablation.jl`) leaves there
#       (non-vacuous). The empty word and the deterministic `R` at `(0)` are the ablation's bit
#       for bit (the gauge table still decides them: G2's `W(z, 0)` statement is untouched);
#   (b) k = all: with nothing left in the letter words the chart is the projected SDE on
#       `(z, q)` — every `W` letter word and every `R` word of level ≥ 2 vanish (derived in the
#       MasterSet docstring's terms: channel m at `J_(ℓ)` reads `0 = B[D_yW_∅ R_(ℓ,m) + W_(ℓ,m)]`);
#   (c) the ablation is the earlier solve bit for bit (the internals with the gauge table);
#   (d) with q = ∅ the ablation and the solve are both the single-master solve.
# Gates G1 and G2 are the files `test_masters_gate1.jl`, `test_masters_chart.jl`,
# `test_masters_wired.jl`.

using LinearAlgebra
using Test
using Printf
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chart_gauge_ablation.jl"))

function smoke_chain(; n = 3)
    masses = [1.0, 1.1, 0.9][1:n]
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
    C = 0.04 * M + 0.002 * K
    B1 = ComplexF64[I(n) zeros(n, n); zeros(n, n) M]
    A = ComplexF64[zeros(n, n) I(n); -K -C]
    Kp = zeros(n, n)
    Kp[1, 1] = 4.0
    cubic = MLM.MultilinearMap(
        (r, a, b, c) -> (r[n + 1] -= 0.35 * a[1] * b[1] * c[1]), (3,);
        fully_asymmetric = false)
    quadratic = MLM.MultilinearMap((r, a, b) -> (r[n + 1] -= 8.0 * a[1] * b[1]), (2,);
        fully_asymmetric = false)
    base = NthOrderModel((-A, B1), (quadratic, cubic))
    L_W = ComplexF64[zeros(n, n) zeros(n, n); -0.4 .* Kp zeros(n, n)]
    L_B = ComplexF64[zeros(n, n) zeros(n, n); -0.3 .* Kp zeros(n, n)]
    model = StochasticFullOrderModel(base,
        (LoadContribution(base; linear_terms = (L_W,)),
            LoadContribution(base; linear_terms = (L_B,))))
    values, right = eigen(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B1))
    order = sortperm(abs.(values))
    values, right = values[order], right[:, order]
    for j in axes(right, 2)
        y = right[:, j]
        right[:, j] = y * (conj(y[1]) / abs(y[1]))
    end
    left = inv(Matrix{ComplexF64}(B1) * right)'
    return (; model, base, A, B1, n, values, right, left)
end

const WEIGHTS = regularity_letter_weights([0.5, 1.0])                 # [2, 1, 2]
const P = 3

function z_problem(chain)
    mset = all_multiindices_up_to(2, P; min_degree = 1)
    rset = resonance_set_from_complex_normal_form_style(mset, Vector{ComplexF64}(chain.values[1:2]), 1.0e-10)
    return mset, rset
end

function solve(chain, ms, mset, rset; d = 3, kwargs...)
    solve_cohomological_problem(chain.model, ms, mset, rset;
        max_word_degree = d, letter_weights = WEIGHTS, word_rule = :input, show_progress = false, kwargs...)
end
function ablation(chain, ms, mset, rset; d = 3, kwargs...)
    chart_gauge_ablation(chain.model, ms, mset, rset;
        max_word_degree = d, letter_weights = WEIGHTS, word_rule = :input, show_progress = false, kwargs...)
end

# max over (monomial, letter word) of ‖X_keptᴴ B W_{γ,I}‖, optionally restricted by monomial degree
function kept_content(W, chain, ms; degrees = nothing)
    XB = ms.left' * chain.B1
    words = word_set(W)
    mset = multiindex_set(W)
    C = coefficients(W)
    worst = 0.0
    for (wid, w) in enumerate(words.words), (mid, α) in enumerate(mset.exponents)

        any(!=(0), WD.letters(w)) || continue
        degrees === nothing || sum(α) in degrees || continue
        worst = max(worst, norm(XB * C[:, 1, mid, wid]))
    end
    return worst
end

@testset "C1: every kept-band letter content is in R" begin
    chain = smoke_chain()
    mset_z, rset_z = z_problem(chain)
    for k in (2, 1)                                                      # k = all (two slave pairs), k = 1 of 2
        ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:(2 + 2k))
        t_red = @elapsed (Wr, Rr) = solve(chain, ms, mset_z, rset_z)
        t_chart = @elapsed (Wc, Rc) = ablation(chain, ms, mset_z, rset_z)
        scale = maximum(abs, coefficients(Wc))
        reduced = kept_content(Wr, chain, ms)
        chart = kept_content(Wc, chain, ms)
        @printf("  C1(a) k = %d: max ‖X_keptᴴ B W_{γ,I}‖ over letter words — the solve %.2e, the chart-gauge ablation %.2e (max|W| %.2e); solves %.2f / %.2f s\n",
            k, reduced, chart, scale, t_red, t_chart)
        @test chart >= 1e-3 * scale                                        # non-vacuous
        @test reduced <= 1e-12 * chart
        empty = WD.EMPTY_WORD_ID
        drift = word_id(word_set(Wr), Word(0))
        @test coefficients(Wr)[:, :, :, empty] == coefficients(Wc)[:, :, :, empty]
        @test coefficients(Rr)[:, :, drift] == coefficients(Rc)[:, :, drift]
        if k == 2
            # (b) k = all: the projected SDE on (z, q)
            words = word_set(Wr)
            letter_ids = [id
                          for (id, w) in enumerate(words.words)
                          if any(!=(0), WD.letters(w))]
            deep_ids = [id for (id, w) in enumerate(words.words) if WD.level(w) >= 2]
            W_letters = maximum(abs, coefficients(Wr)[:, :, :, letter_ids])
            R_deep = maximum(abs, coefficients(Rr)[:, :, deep_ids])
            R_level1 = maximum(abs, coefficients(Rr)[:, :, setdiff(letter_ids, deep_ids)])
            @printf("  C1(b) k = all: max |W| at %d letter words %.2e; max |R| at %d words of level ≥ 2 %.2e (level 1: %.2e)\n",
                length(letter_ids), W_letters, length(deep_ids), R_deep, R_level1)
            @test W_letters <= 1e-12 * scale
            @test R_deep <= 1e-12 * R_level1
            @test R_level1 > 0.1
        end
    end
end

@testset "C1: the chart-gauge ablation is the solve of 2026-09-26, bit for bit" begin
    chain = smoke_chain()
    mset_z, rset_z = z_problem(chain)
    ms = MasterSet(chain.values, chain.right, chain.left; z = 1:2, q = 3:6)
    Wc, Rc = ablation(chain, ms, mset_z, rset_z)
    # (c) the internals with the gauge table — the path of the earlier MasterSet solve
    mset = master_set_multiindex_set(ms, P)
    res = master_set_gauge(mset, ms, rset_z)
    Wz, Rz = SPM._deterministic_seed(
        chain.model, mset_z, ms.eigenvalues[1:2], ms.right[:, 1:2],
        ms.left[:, 1:2], rset_z; show_progress = false)
    W0, R0 = SPM._embed_master_set_seed(Wz, Rz, ms, mset, 1)
    W0, R0 = SPM._extend_deterministic_solution(
        chain.model, W0, R0, ms.left, ms.left_derivatives, res;
        max_word_degree = 3, letter_weights = WEIGHTS, word_rule = :input,
        conjugate_permutation = nothing, show_progress = false, truncation_report = false,
        master_set = ms)
    @test coefficients(Wc) == coefficients(W0)
    @test coefficients(Rc) == coefficients(R0)
    # (d) q = ∅: both are the single-master solve, verbatim
    ms0 = MasterSet(chain.values, chain.right, chain.left; z = 1:2)
    Wa, _ = solve(chain, ms0, mset_z, rset_z; d = 2)
    Wb, _ = ablation(chain, ms0, mset_z, rset_z; d = 2)
    @test coefficients(Wa) == coefficients(Wb)
end

end # module
