# test_fit_6_stage.jl — Chapter 7, step 6 (refinement and the stage returned) and the impact rule of the records.
# Guards
#   (a) `identify(...; returned = :best_validation)` (the default): the model returned is the stage of least
#       validation loss among `fit.stages`, and each stage's stored validation loss is that model's free-run loss on the validation
#       records; `returned = :last` returns the joint refinement;
#   (b) the impact rule (`sampling = :hit`, src `_word_values`): a word of one repeated letter jumps by (ΔB)²/2 at a hit of size ΔB
#       (0.125, 0.5, 1.125 for ΔB = 0.5, 1, 1.5), the iterated integral of the jump (eq. (D.2), Appendix D.1, An impact as the limit
#       of pulses); at the rate 0 it is X²/2 exactly for any train of hits (Marcus' rule), and the shuffle Z_(1,2) + Z_(2,1) = X₁X₂
#       holds for hits of two letters at different samples and at the same sample, where the straight path gives each ordering half of
#       Δ₁Δ₂. Words of three and four letters (Appendix D.1): at one hit of both letters a word of k letters jumps by Δ₁ᵃΔ₂ᵇ/k!
#       (the straight path, as the online propagation), and for any train of jumps the words with a letters 1 and b letters 2 sum
#       to X₁ᵃX₂ᵇ/(a! b!); also at nonzero rates (Δ³/6) and for a nest on a product.
@testset "Step 6 (refinement, stage returned; the impact rule)" begin
    # ---- (a) the cubic oscillator of step 4 rung down from hits, with validation records; the adopted call (candidates from the
    # truncation specification, one cap raised at a time, resonant terms in the joint refinement, the stage best on validation)
    h = 0.1
    n = 1000
    rec(hits) = fs_duffing_record(hits, h, n)
    low = [rec([(0, 0.02)])]
    high = [rec([(0, 0.15)]), rec([(0, 0.25)])]
    val = [rec([(0, 0.1)]), rec([(0, 0.2)]),
        rec([(0, 0.12), (400, 0.1)]), rec([(0, 0.05), (300, -0.15)])]
    fit = FP.identify(vcat(low, high); low, high, validation = val,
        pairs = 1, real_words = 0, sampling = :hit)
    vs = [s.validation for s in fit.stages]
    @info "step 6: stages (stage, validation)" [(s.stage, s.validation) for s in fit.stages] fit.returned_stage
    @test length(fit.stages) == length(fit.models) >= 3                     # linear, mixed, joint (no separate resonant stage)
    @test fit.returned_stage == fit.stages[argmin(vs)].stage
    @test fit.model === fit.models[argmin(vs)]
    for (s, m) in zip(fit.stages, fit.models)
        @test isapprox(s.validation, FP.simulation_loss(m, val; sensor_weights = fit.weights); rtol = 1e-10)
    end
    @test minimum(vs) < 0.01 * vs[1]        # the nonlinear stages far better on validation than the linear one (step 0: 2.2e-5 against 0.073)
    # :last always returns the joint refinement (the same call, no readout blocks for speed)
    fl = FP.identify(vcat(low, high); low, high, validation = val, pairs = 1,
        real_words = 0, sampling = :hit, candidates = :none,
        returned = :last)
    @test fl.returned_stage == "joint" && fl.model === fl.final

    # ---- (b) the impact rule on the words
    n = 20
    k0 = 5
    one_hit(ΔB) = (q1 = zeros(2, n); q1[1, :] .= h; q1[2, k0 + 1] = ΔB; q1)
    for (ΔB, want) in ((0.5, 0.125), (1.0, 0.5), (1.5, 1.125))
        Z = FP._word_values([FP.WordSpec(:one, 1, 0.0), FP.WordSpec(:nest, 1, 1, 0.0)], one_hit(ΔB), h, :hit)
        @test all(iszero, Z[2, 1:k0])                                       # nothing before the hit (sample k0 is column k0 + 1)
        @test all(z -> isapprox(z, want; atol = 1e-15), Z[2, (k0 + 1):end])  # the jump, held (rate 0)
        # at nonzero rates the jump is still (ΔB)²/2, then the outer word decays at its own rate
        μa, μb = complex(-0.4, 1.1), complex(-0.7, 0.0)
        Zr = FP._word_values([FP.WordSpec(:one, 1, μa), FP.WordSpec(:nest, 1, 1, μb)], one_hit(ΔB), h, :hit)
        @test isapprox(Zr[2, k0 + 1], want; atol = 1e-15)
        @test isapprox(Zr[2, k0 + 4], want * exp(3μb * h); rtol = 1e-13)
    end
    # a train of hits of unequal sizes, rate 0: the word is X²/2 at every sample (ΔZ = (X⁻ + ΔB/2) ΔB = Δ(X²/2))
    rng = MersenneTwister(6127)
    n = 200
    p = zeros(3, n)
    p[1, :] .= h
    for k in randperm(rng, n)[1:30]
        p[2, k] = randn(rng)
    end
    for k in randperm(rng, n)[1:30]
        p[2, k] == 0 && (p[3, k] = randn(rng))
    end   # letter 2 never at a sample of letter 1
    W = [FP.WordSpec(:one, 1, 0.0), FP.WordSpec(:nest, 1, 1, 0.0),
        FP.WordSpec(:one, 2, 0.0), FP.WordSpec(:nest, 1, 2, 0.0),
        FP.WordSpec(:nest, 3, 1, 0.0)]
    Z = real.(FP._word_values(W, p, h, :hit))
    X1 = cumsum(vcat(p[2, :], 0.0))
    X2 = cumsum(vcat(p[3, :], 0.0))       # under :hit the reading at k holds step k's jump
    @test maximum(abs.(Z[1, :] .- X1)) < 1e-12
    @test maximum(abs.(Z[2, :] .- X1 .^ 2 ./ 2)) < 1e-12 * max(1, maximum(X1 .^ 2))
    @test maximum(abs.(Z[4, :] .+ Z[5, :] .- X1 .* X2)) <
          1e-12 * max(1, maximum(abs.(X1 .* X2)))
    # two letters that jump at the SAME sample: taken along the straight path, each ordering takes half of Δ₁Δ₂, so the
    # shuffle Z_(1,2) + Z_(2,1) = X₁X₂ holds at every sample; one hit of both letters gives Z_(1,2) = Z_(2,1) = Δ₁Δ₂/2
    q = zeros(3, 20)
    q[1, :] .= h
    q[2, 6] = 0.7
    q[3, 6] = -1.3
    Zq = real.(FP._word_values(W, q, h, :hit))
    @test isapprox(Zq[4, 6], 0.7 * -1.3 / 2; atol = 1e-15) &&
          isapprox(Zq[5, 6], 0.7 * -1.3 / 2; atol = 1e-15)
    ps = copy(p)
    for k in randperm(rng, n)[1:30]
        ps[2, k] = randn(rng)
        ps[3, k] = randn(rng)
    end   # 30 samples where both letters jump
    Zs = real.(FP._word_values(W, ps, h, :hit))
    Y1 = cumsum(vcat(ps[2, :], 0.0))
    Y2 = cumsum(vcat(ps[3, :], 0.0))
    @test count(k -> ps[2, k] != 0 && ps[3, k] != 0, 1:n) >= 20
    @test maximum(abs.(Zs[2, :] .- Y1 .^ 2 ./ 2)) < 1e-12 * max(1, maximum(Y1 .^ 2))
    @test maximum(abs.(Zs[4, :] .+ Zs[5, :] .- Y1 .* Y2)) <
          1e-12 * max(1, maximum(abs.(Y1 .* Y2)))
    # words of three and four letters (Appendix D.1): the jump is that of the straight path between the two states, as in the
    # online propagation. Every word over the letters {1, 2} up to four letters, rate 0, named by its letters ("121" = Z_(1,2,1)).
    names = ["1", "2"]
    WL = [FP.WordSpec(:one, 1, 0.0), FP.WordSpec(:one, 2, 0.0)]
    for len in 2:4
        for (ia, u) in collect(enumerate(names))
            length(u) == len - 1 || continue
            for l in 1:2
                push!(WL, FP.WordSpec(:nest, ia, l, 0.0))
                push!(names, u * string(l))
            end
        end
    end
    @test length(WL) == 30
    idx = Dict(u => i for (i, u) in enumerate(names))
    # one hit of both letters from rest: a word of k letters, a of them 1 and b of them 2, jumps by Δ₁ᵃ Δ₂ᵇ / k!
    # (k equal letters Δᵏ/k!; mixed letters the product shared equally among the orderings)
    Δ1, Δ2 = 0.7, -1.3
    qb = zeros(3, 12)
    qb[1, :] .= h
    qb[2, 4] = Δ1
    qb[3, 4] = Δ2   # not q1: one_hit's closure assigns q1
    Z1 = FP._word_values(WL, qb, h, :hit)
    for u in names
        a = count(==('1'), u)
        b = count(==('2'), u)
        @test isapprox(Z1[idx[u], 4], Δ1^a * Δ2^b / factorial(length(u)); atol = 1e-15)
    end
    @test isapprox(Z1[idx["111"], 4], Δ1^3 / 6; atol = 1e-15) &&
          isapprox(Z1[idx["2222"], 4], Δ2^4 / 24; atol = 1e-15)
    # a train of jumps, some of one letter, some of both at the same sample: for every count (a, b) with a + b = 3 or 4, the words
    # with a letters 1 and b letters 2 sum to X₁ᵃ X₂ᵇ / (a! b!) at every sample (the shuffle identity, words of any length)
    rng4 = MersenneTwister(8627)
    n4 = 120
    p4 = zeros(3, n4)
    p4[1, :] .= h
    for k in randperm(rng4, n4)[1:25]
        p4[2, k] = randn(rng4)
    end
    for k in randperm(rng4, n4)[1:25]
        p4[3, k] = randn(rng4)
    end
    @test count(k -> p4[2, k] != 0 && p4[3, k] != 0, 1:n4) >= 3
    Z4 = real.(FP._word_values(WL, p4, h, :hit))
    X1 = cumsum(vcat(p4[2, :], 0.0))
    X2 = cumsum(vcat(p4[3, :], 0.0))
    for len in 3:4, a in 0:len

        b = len - a
        S = sum(Z4[idx[u], :] for u in names if length(u) == len && count(==('1'), u) == a)
        want = X1 .^ a .* X2 .^ b ./ (factorial(a) * factorial(b))
        @test maximum(abs.(S .- want)) < 1e-11 * max(1, maximum(abs.(want)))
    end
    # nonzero rates: three equal letters still jump by Δ³/6 at one hit
    Wr = [FP.WordSpec(:one, 1, complex(-0.4, 1.1)), FP.WordSpec(:nest, 1, 1, -0.7),
        FP.WordSpec(:nest, 2, 1, complex(-0.2, 0.5))]
    @test isapprox(FP._word_values(Wr, one_hit(1.5), h, :hit)[3, k0 + 1], 1.5^3 / 6; atol = 1e-14)
    # a nest on a product: Z_((1)(2), 1) = Z_(1,2,1) + Z_(2,1,1), one hit of both letters from rest Δ₁²Δ₂/3
    WP = vcat(WL, [FP.WordSpec(:product, 1, 2)])
    push!(WP, FP.WordSpec(:nest, length(WP), 1, 0.0))
    @test isapprox(FP._word_values(WP, qb, h, :hit)[end, 4], Δ1^2 * Δ2 / 3; atol = 1e-15)
    ZP = real.(FP._word_values(WP, p4, h, :hit))
    @test maximum(abs.(ZP[end, :] .- Z4[idx["121"], :] .- Z4[idx["211"], :])) <
          1e-11 * max(1, maximum(abs.(ZP[end, :])))
end
