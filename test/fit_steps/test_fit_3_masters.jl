# test_fit_3_masters.jl — Chapter 7, step 3 (the masters). Guards `split_test` (the split test, Section 7.3) as `identify` calls it:
# the linear blocks on low-amplitude records, again on high-amplitude records from the low rates, pairs matched by frequency, a pair
# a master iff its phase T_rec |Δ Im λ| or decay T_rec |Δ Re λ| exceeds `tol` and its share of the response exceeds `share`.
#
# The model is built so the answer is fixed by physics: the two masses with a cubic COUPLING spring κ(x1 − x2)³ (fit_models.jl).
# That spring does not act on the in-phase coordinate, so the in-phase pair is exactly linear at every amplitude (its shift is
# zero up to the fit's leakage), while the out-of-phase pair's frequency rises by ≈ 12κσ²/(2√3) (σ = rms of q2): at the high
# records' σ ≈ 0.14 that is ≈ 0.07 rad/s for the stationary estimate (measured: 0.050 rad/s, 5.0 rad over T_rec = 100 s,
# ten times the largest tol 0.5; the in-phase pair 4.5e-4 rad). Both pairs carry far more than 2 % of the response (by the modal
# variances 1/(c_j ω_j²) ≈ 86 % / 14 %; measured 89 % / 11 %). So the split test must keep
# the out-of-phase pair and no other, for every tol in {0.25, 0.5} rad and share in {0.5, 1, 2} % (the range of
# thresholds studied for the fit).
@testset "Step 3 (masters): the split test on the two masses with a cubic coupling spring" begin
    h = 0.1
    n = 1000
    Trec = n * h
    κ = 1.0
    rng = MersenneTwister(31127)
    low = [fs_tm_record(0.015 .* randn(rng, n), h, κ) for _ in 1:2]
    high = [fs_tm_record(0.3 .* randn(rng, n), h, κ) for _ in 1:2]
    S = FP.sensor_weights(vcat(low, high))              # identify's weights: the training records (here low ∪ high)
    lo = FP.identify_linear_part(low; pairs = 2, real_words = 0, sensor_weights = S)
    hi = FP.identify_linear_part(
        high; pairs = 2, rates = lo.λ, real_rates = lo.ρ, sensor_weights = S)
    λt = fs_tm_eigs()
    # the low records are near-linear: their rates are the eigenvalues to 1e-3 relative (the out-of-phase shift there is ~1e-4)
    @test all(abs(sort(lo.λ; by = imag)[j] - λt[j]) <= 1e-3 * abs(λt[j]) for j in 1:2)
    q_in = argmin(abs.(imag.(lo.λ) .- imag(λt[1])))
    q_out = argmin(abs.(imag.(lo.λ) .- imag(λt[2])))
    @test q_in != q_out
    rows0 = FP.split_test(lo, hi; T_rec = Trec, records = low, sensor_weights = S)
    # by physics: the in-phase pair does not move (phase and decay far below the smallest tol 0.25), the out-of-phase pair moves by
    # well above the largest tol 0.5 (bound 1.0 = 2 × 0.5), and both shares are well above the largest share 2 % (bound 5 %)
    @test rows0[q_in].phase < 0.1 && rows0[q_in].decay < 0.1
    @test rows0[q_out].phase > 1.0
    @test rows0[q_out].freq_high > rows0[q_out].freq_low                 # a hardening spring raises the frequency
    @test all(r -> r.share > 0.05, rows0)
    @info "step 3: split rows (pair, freq_low, freq_high, phase, decay, share)" [(r.pair,
                                                                                     r.freq_low,
                                                                                     r.freq_high,
                                                                                     r.phase,
                                                                                     r.decay,
                                                                                     r.share)
                                                                                 for r in rows0] "rms of q2 on the high records" [sqrt(sum(
                                                                                                                                      abs2,
                                                                                                                                      (r.Y[
                                                                                                                                          1, :] .-
                                                                                                                                       r.Y[
                                                                                                                                          2, :]) ./
                                                                                                                                      sqrt(2)) /
                                                                                                                                       size(
                                                                                                                                      r.Y,
                                                                                                                                      2))
                                                                                                                                  for r in high]
    @test isapprox(sum(r.share for r in rows0), 1.0; atol = 1e-12)       # no real words: the pairs' shares add to one
    for tol in (0.25, 0.5), share in (0.005, 0.01, 0.02)

        rows = FP.split_test(
            lo, hi; T_rec = Trec, tol, share, records = low, sensor_weights = S)
        @test [r.pair for r in rows if r.master] == [q_out]
        @test !any(r -> r.fallback_used, rows)
    end
end
