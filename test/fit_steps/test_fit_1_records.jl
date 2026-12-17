# test_fit_1_records.jl — Chapter 7, step 1 (records and their words). Guards `_word_values` (eq. (7.2)) and `simulate` under
# the midpoint step (`sampling = :midpoint`, CHOICES D2): from the increments of a sampled smooth driver they must reproduce the
# convolution of one letter, Z(t) = ∫₀ᵗ e^{μ(t−s)} dX(s), and the nested convolution of two letters,
# Z₂(t) = ∫₀ᵗ e^{μ₂(t−s)} Z₁(s) dX₂(s), to second order in the step (the error falls by 4 when h halves); the old end-of-step
# convention (`:end`) only to first order. At the rate 0 the midpoint words are the iterated integrals exactly (trapezoidal sums
# telescope): Z_(1,1) = X₁²/2 and the shuffle Z_(1,2) + Z_(2,1) = X₁X₂ to round-off, for any path.
@testset "Step 1 (records): words of a sampled driver, midpoint step" begin
    ν1, ν2 = 1.3, 0.7
    X1(t) = sin(ν1 * t) / ν1                       # ẋ1 = cos(ν1 t)
    X2(t) = (1 - cos(ν2 * t)) / ν2                 # ẋ2 = sin(ν2 t)
    ẋ1(t) = cos(ν1 * t)
    ẋ2(t) = sin(ν2 * t)
    T = 10.0
    function path(h)                               # the exact increments of the sampled driver
        n = round(Int, T / h)
        t = collect(0:n) .* h
        return vcat(fill(h, 1, n), permutedims(diff(X1.(t))), permutedims(diff(X2.(t))))
    end
    μ1 = complex(-0.3, 2.0)
    μ2 = complex(-0.5, 0.0)
    # the one-letter convolution in closed form: ∫₀ᵗ e^{μ(t−s)} cos(νs) ds
    Zc(t, μ, ν) = 0.5 * ((cis(ν * t) - exp(μ * t)) / (im * ν - μ) +
                   (cis(-ν * t) - exp(μ * t)) / (-im * ν - μ))
    # the nested convolution by RK4 on its linear ODE Z₁' = μ₁Z₁ + ẋ₁, Z₂' = μ₂Z₂ + Z₁ẋ₂, 256 steps per 0.1 (error ~1e-13),
    # recorded on the common grid t = 0, 0.1, …, 10
    h0 = 0.1
    n0 = round(Int, T / h0)
    hf = h0 / 256
    F(t, z) = [μ1 * z[1] + ẋ1(t), μ2 * z[2] + z[1] * ẋ2(t)]
    ref = zeros(ComplexF64, 2, n0 + 1)
    z = zeros(ComplexF64, 2)
    tt = 0.0
    for k in 1:n0
        for _ in 1:256
            k1 = F(tt, z)
            k2 = F(tt + hf / 2, z .+ hf / 2 .* k1)
            k3 = F(tt + hf / 2, z .+ hf / 2 .* k2)
            k4 = F(tt + hf, z .+ hf .* k3)
            z = z .+ hf / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
            tt += hf
        end
        ref[:, k + 1] .= z
    end
    tgrid = collect(0:n0) .* h0
    # the reference itself against the closed form (it is the yardstick of the nest)
    @test maximum(abs.(ref[1, :] .- Zc.(tgrid, μ1, ν1))) < 1e-10

    words = [FP.WordSpec(:one, 1, μ1), FP.WordSpec(:nest, 1, 2, μ2)]
    function errs(h, sampling)
        Z = FP._word_values(words, path(h), h, sampling)
        idx = 1:round(Int, h0 / h):size(Z, 2)                      # the common grid
        return (maximum(abs.(Z[1, idx] .- Zc.(tgrid, μ1, ν1))),
            maximum(abs.(Z[2, idx] .- ref[2, :])))
    end
    hs = [0.1, 0.05, 0.025]
    em = [errs(h, :midpoint) for h in hs]
    ee = [errs(h, :end) for h in hs]
    # second order: each halving of h divides the error by 4 (Euler–Maclaurin: the midpoint error has only even powers of h, so the
    # ratio is 4(1 + O(h²)); band 3.6 … 4.4 = order 2 ± 0.15)
    for w in 1:2, i in 1:2

        @test 3.6 < em[i][w] / em[i + 1][w] < 4.4
    end
    # the end-of-step convention is first order (ratio 2(1 + O(h)); band 1.6 … 2.4) and at h = 0.025 several times worse
    for w in 1:2, i in 1:2

        @test 1.6 < ee[i][w] / ee[i + 1][w] < 2.4
    end
    @test all(ee[3][w] > 5 * em[3][w] for w in 1:2)
    @info "step 1: midpoint error ratios (word, nest)" [em[i][w] / em[i + 1][w]
                                                        for i in 1:2, w in 1:2] "end-of-step ratios" [ee[i][w] /
                                                                                                      ee[i + 1][w]
                                                                                                      for i in 1:2,
    w in 1:2]

    # simulate of one linear master (λ = μ₁, load b on letter 1, Φ = 1/√2: y = √2 Re z) is the same convolution: it equals the word
    # (read through b) up to RK4's error on the drift, ((|λ| h/4)^5/120 per substep, ≤ 1e-8 relative over the record)
    h = 0.05
    p = path(h)
    b = 0.7 - 0.2im
    m = FP.IdentifiedModel(h, [μ1], ComplexF64[b 0.0],
        fill(complex(1 / sqrt(2)), 1, 1), zeros(ComplexF64, 1, 1),
        ComplexF64[], zeros(ComplexF64, 1, 0, 2), FP.IdentificationBlock[],
        Vector{ComplexF64}[], FP.WordSpec[], 1, 4, :midpoint)
    Y = FP.simulate(m, p)
    Zw = FP._word_values(words[1:1], p, h, :midpoint)
    yw = sqrt(2) .* real.(b .* Zw[1, :])
    @test maximum(abs.(Y[1, :] .- yw)) <= 1e-6 * maximum(abs.(yw))
    # and so the free run converges to the closed form at second order
    function ef(hh)
        mh = FP.IdentifiedModel(
            hh, m.λ, m.B, m.Φ, m.G, m.μ, m.A, m.blocks, m.coef, m.words, 1, 4, :midpoint)
        YY = FP.simulate(mh, path(hh))
        idx = 1:round(Int, h0 / hh):size(YY, 2)
        return maximum(abs.(YY[1, idx] .- sqrt(2) .* real.(b .* Zc.(tgrid, μ1, ν1))))
    end
    @test 3.6 < ef(0.05) / ef(0.025) < 4.4

    # rate 0: the midpoint words are the iterated integrals exactly, for any path (a rough random one here)
    rng = MersenneTwister(1127)
    n = 400
    hh = 0.05
    pr = vcat(fill(hh, 1, n), sqrt(hh) .* randn(rng, 2, n))
    w0 = [
        FP.WordSpec(:one, 1, 0.0), FP.WordSpec(:nest, 1, 1, 0.0), FP.WordSpec(:one, 2, 0.0),
        FP.WordSpec(:nest, 1, 2, 0.0), FP.WordSpec(:nest, 3, 1, 0.0)]
    Z0 = real.(FP._word_values(w0, pr, hh, :midpoint))
    Xa = vcat(0.0, cumsum(pr[2, :]))
    Xb = vcat(0.0, cumsum(pr[3, :]))
    @test maximum(abs.(Z0[1, :] .- Xa)) < 1e-12 && maximum(abs.(Z0[3, :] .- Xb)) < 1e-12
    @test maximum(abs.(Z0[2, :] .- Xa .^ 2 ./ 2)) < 1e-12 * max(1, maximum(Xa .^ 2))
    @test maximum(abs.(Z0[4, :] .+ Z0[5, :] .- Xa .* Xb)) <
          1e-12 * max(1, maximum(abs.(Xa .* Xb)))
end
