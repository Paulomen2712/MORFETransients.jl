# test_fit_5_words.jl — Chapter 7, step 5 (coefficients with words). Guards
#   (a) `keep_block` (the keep rule of Appendix C.3, `rule = :raw`): keep iff the mean gain over the validation records exceeds 2 sd/√N
#       and 0, no floor; it must keep a planted word and refuse a word of pure noise (an input the readings do not read);
#   (b) `spec_candidates`: the number of words and blocks a truncation generates, derived here by formula (extending the D4 count of
#       test/fitting_fitted_parametrisation.jl to word degree 3, to letter caps, and to masters with monomial degrees 0 … 3);
#   (c) the guard of the caps search (and of the degree walk): a raise whose real coefficients per sensor (2 × blocks) reach the
#       number of training samples has no unique solve and is not tried (`_cap_search` / `_nested_spec`, note "skipped: more
#       coefficients than samples").
@testset "Step 5 (coefficients with words): keep rule, candidates, the samples guard" begin
    # ---- (a) the keep rule itself
    kb(em, ep) = FP.keep_block(em, ep; rule = :raw)
    @test kb([1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]).keep                 # equal gains: sd = 0, mean > 0
    @test !kb([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]).keep                # no gain
    @test !kb([1.0, 1.0, 1.0, 1.0], [1.2, 1.1, 1.3, 1.1]).keep                # a loss
    @test !kb([1.0, 1.0, 1.0, 1.0], [0.2, 1.3, 0.2, 1.3]).keep                # mean gain 0.25 < 2 sd/√4 = 0.64
    @test kb([1.0, 1.0, 1.0, 1.0], [0.6, 0.7, 0.6, 0.7]).keep                 # mean 0.35 > 2 × 0.058/2
    @test kb(fill(1.0, 4), fill(1.0 - 1e-6, 4)).keep                           # no 1 % floor: a tiny sure gain is kept
    @test kb([1.0], [0.999]).keep && !kb([1.0], [1.001]).keep                  # one record: sd = 0, the sign decides
    r = kb([1.0, 2.0, 3.0], [0.5, 1.0, 2.0])
    @test r.gain ≈ 5 / 6 && r.sd ≈ std([0.5, 1.0, 1.0])

    # ---- (a) on records: a model with no masters, three letters, readings = a planted nest of letters 1 and 2 plus 1 % noise;
    # letter 3 is an input the readings do not read. Planted word: kept. Pure-noise word (letter 3): refused. The refusal is a
    # statistical decision: with the irrelevant coefficient fitted on the training records the validation loss can only rise in
    # expectation, so a gain passes 2 sd/√N (Student's t with 3 degrees of freedom above 2, p ≈ 0.07) at most that often; over 20
    # seeds at most 4 acceptances are allowed (P(Bin(20, 0.07) ≥ 5) ≈ 1.5 %).
    h = 0.05
    n = 300
    L = 3
    m0 = FP.IdentifiedModel(h, ComplexF64[], zeros(ComplexF64, 0, L),
        zeros(ComplexF64, 1, 0), zeros(ComplexF64, 0, 0),
        ComplexF64[], zeros(ComplexF64, 1, 0, L), FP.IdentificationBlock[],
        Vector{ComplexF64}[], FP.WordSpec[], 1, 4, :midpoint)
    words = [
        FP.WordSpec(:one, 1, -1.0), FP.WordSpec(:nest, 1, 2, 0.0), FP.WordSpec(:one, 3, -1.0)]
    blk(w) = FP.IdentificationBlock(:W, 0, Int[], w, 0)
    planted = FP.Identification._with(m0; words, blocks = [blk(2)], coef = [ComplexF64[0.5]])
    accepted_noise = 0
    planted_kept = 0
    for seed in 1:20
        rng = MersenneTwister(5000 + seed)
        pth() = vcat(fill(h, 1, n), sqrt(h) .* randn(rng, L, n))
        recs = [(p = pth();
                    (; t = collect(0:n) .* h, Y = FP.simulate(planted, p), path = p))
                for _ in 1:8]
        recs = [fs_noisy(r, 0.01, rng) for r in recs]
        tr, va = recs[1:4], recs[5:8]
        S = FP.sensor_weights(tr)
        base = FP.Identification._with(m0; words)
        with_planted = FP.Identification._solve_readout(
            FP.Identification._with(base; blocks = [blk(2)], coef = [ComplexF64[0]]), 1:1, tr)
        e0 = FP.record_losses(base, va; sensor_weights = S)
        e1 = FP.record_losses(with_planted, va; sensor_weights = S)
        planted_kept += kb(e0, e1).keep
        with_noise = FP.Identification._solve_readout(
            FP.Identification._with(base; blocks = [blk(2), blk(3)], coef = [
                ComplexF64[0], ComplexF64[0]]),
            1:2,
            tr)
        e2 = FP.record_losses(with_noise, va; sensor_weights = S)
        accepted_noise += kb(e1, e2).keep
    end
    @info "step 5: planted word kept $planted_kept/20, noise word accepted $accepted_noise/20"
    @test planted_kept == 20
    @test accepted_noise <= 4

    # ---- (b) the count of candidates, by formula. Words (every weight 1, no caps): n₁ = L·r one-letter words over the rate set of r
    # rates; degree 2: nests n₁·L·r and products n₁(n₁+1)/2; degree 3: nests n₂·L·r and products n₁·n₂ (a word of degree 1 times
    # one of degree 2). Without masters every word is one block.
    m2l = FP.IdentifiedModel(h, ComplexF64[], zeros(ComplexF64, 0, 2),
        zeros(ComplexF64, 1, 0), zeros(ComplexF64, 0, 0),
        ComplexF64[], zeros(ComplexF64, 1, 0, 2), FP.IdentificationBlock[],
        Vector{ComplexF64}[], FP.WordSpec[], 1, 4, :midpoint)
    Lw, rr = 2, 2                                              # rates {−1, 0}
    n1 = Lw * rr
    n2 = n1 * Lw * rr + n1 * (n1 + 1) ÷ 2
    n3 = n2 * Lw * rr + n1 * n2
    w3, b3, d3 = FP.spec_candidates(m2l, FP.TruncationSpec(rates = [-1.0], word_degree = 3, ladder = [
        1, 2, 3]))
    @test length(w3) == n1 + n2 + n3 == 238
    @test [count(==(k), d3) for k in 1:3] == [n1, n2, n3]
    @test count(w -> w.kind === :product, w3) == n1 * (n1 + 1) ÷ 2 + n1 * n2
    # letter caps [1, 1], degree 2: each letter at most once — nests only into the other letter (n₁·(L−1)·r), products only of
    # two different letters ((n₁/2)² = r²)
    wc, _, dc = FP.spec_candidates(m2l, FP.TruncationSpec(rates = [-1.0], word_degree = 2, letter_cap = [
        1, 1]))
    @test length(wc) == n1 + n1 * (Lw - 1) * rr + rr^2 == 16
    # masters: n_m = 2 masters (rates λ₁, λ₂), one letter, word degree 1, master degree 3; the rate set {λ₁, λ₂, 0}: n₁ = 3 words.
    # Blocks: for each monomial degree p = 0 … 3, the C(2n_m + p − 1, p) monomials z^γ times each word (degree p + 1), and for
    # p ≥ 2 the monomial alone, one of each conjugate pair: (C(2n_m + p − 1, p) + s_p)/2 with s_p the self-conjugate ones
    # (γ_j = γ_{n_m + j}: C(n_m + p/2 − 1, p/2) for even p, none for odd p). The linear part (|γ| = 1 alone) is not a candidate.
    nm = 2
    λm = ComplexF64[complex(-0.01, 1.0), complex(-0.02, 1.7)]
    mm = FP.IdentifiedModel(h, λm, zeros(ComplexF64, nm, 1),
        fill(complex(1 / sqrt(2)), 1, nm), zeros(ComplexF64, nm, nm),
        ComplexF64[], zeros(ComplexF64, 1, 0, 1), FP.IdentificationBlock[],
        Vector{ComplexF64}[], FP.WordSpec[], 1, 4, :midpoint)
    wm, bm, dm = FP.spec_candidates(mm, FP.TruncationSpec(word_degree = 1, master_degree = 3))
    nw = length(wm)
    @test nw == 3
    nmono(p) = binomial(2nm + p - 1, p)
    sconj(p) = iseven(p) ? binomial(nm + p ÷ 2 - 1, p ÷ 2) : 0
    alone(p) = p >= 2 ? (nmono(p) + sconj(p)) ÷ 2 : 0
    @test length(bm) == sum(nmono(p) * nw + alone(p) for p in 0:3) == 121
    @test count(b -> b.word == 0, bm) == alone(2) + alone(3) == 6 + 10
    @test !any(b -> b.word == 0 && sum(b.γ) <= 1, bm)
    @test all(d == sum(b.γ) + (b.word == 0 ? 0 : 1) for (b, d) in zip(bm, dm))
    # a monomial cap: words of degree ≤ 0 on the cubic monomials leaves the cubic monomials alone
    _, bk, _ = FP.spec_candidates(mm,
        FP.TruncationSpec(word_degree = 1, master_degree = 3, monomial_cap = Dict(3 => 0)))
    @test length(bk) == 121 - nmono(3) * nw

    # ---- (c) a raise with more coefficients than samples is not tried. One training record of n = 6 steps: 7 samples. From the
    # empty model, a single letter's first raise has 2 blocks (one-letter words at rates −1 and 0; 4 real coefficients < 7) and is
    # solved; every raise of round 2 has ≥ 9 blocks (≥ 18 ≥ 7 real coefficients) and must be skipped, unsolved.
    ns = 6
    rng = MersenneTwister(77)
    tiny(nn) = (p = vcat(fill(h, 1, nn), sqrt(h) .* randn(rng, 2, nn));
        (; t = collect(0:nn) .* h,
            Y = FP.simulate(
                FP.Identification._with(m2l;
                    words = [FP.WordSpec(:one, 1, -1.0)], blocks = [blk(1)], coef = [ComplexF64[0.3]]),
                p),
            path = p))
    trs = [tiny(ns)]
    vas = [tiny(40), tiny(40)]
    nsamp = ns + 1
    cur, lev = FP.Identification._cap_search(
        m2l, FP.TruncationSpec(rates = [-1.0]), trs, vas, FP.sensor_weights(trs))
    skipped = filter(l -> startswith(l.note, "skipped: more coefficients than samples"), lev)
    @test !isempty(skipped)
    @test all(l -> 2l.blocks >= nsamp && isnan(l.e_plus) && !l.keep && !l.taken, skipped)
    @test all(l -> l.note == "" && 2l.blocks < nsamp, filter(l -> !startswith(l.note, "skipped"), lev))
    @test any(l -> l.note == "", lev)                                  # the admissible first raises were tried
    # the degree walk has the same guard, and stops there
    _, levd = FP.Identification._nested_spec(
        m2l, FP.TruncationSpec(rates = [-1.0], search = :degree, ladder = [1, 2]),
        trs, vas, FP.sensor_weights(trs))
    @test levd[end].blocks * 2 >= nsamp &&
          startswith(levd[end].note, "skipped: more coefficients than samples")
end
