# test_results_functions.jl — functions behind the thesis's results that had no test
# (less what test/fit_steps covers). Each a small
# analytic case that checks what the function must return. Models: fit_models.jl (the linear two masses, simulated exactly).
using Test, LinearAlgebra, Random, Statistics, MORFETransients
isdefined(@__MODULE__, :FP) || @eval const FP = MORFETransients.Identification
isdefined(@__MODULE__, :fs_tm_linear_record) ||
    include(joinpath(@__DIR__, "..", "fit_steps", "fit_models.jl"))

@testset "Functions behind the results (Part C2)" begin
    h = 0.1
    n = 800
    rng = MersenneTwister(271127)
    λt = fs_tm_eigs()
    tr = [fs_noisy(fs_tm_linear_record(randn(rng, n), h), 0.01, rng) for _ in 1:3]
    va = [fs_noisy(fs_tm_linear_record(randn(rng, n), h), 0.01, rng) for _ in 1:5]

    # ---- 1. the walk over the number of pairs (identify, step 0; D16): on the linear two masses with 1 % noise, every count of the
    # grid 0:4 is tested from the model that reads zero; the two pairs are kept, the third and fourth fit noise and are refused
    fit = FP.identify(tr; low = tr, high = tr, validation = va,
        pairs = 0:4, real_words = 0, candidates = :none)
    @test [c.pairs for c in fit.pairs_curve] == [0, 1, 2, 3, 4]
    @test !fit.pairs_curve[1].accepted                               # zero pairs reads zero: no gain over the zero model
    @test fit.pairs_curve[2].accepted && fit.pairs_curve[3].accepted
    @test fit.pairs == 2 && !fit.pairs_at_edge
    @test issorted([c.validation for c in fit.pairs_curve[1:3]]; rev = true)
    @test all(abs(sort(fit.low.λ; by = imag)[j] - λt[j]) < 5e-3 * abs(λt[j]) for j in 1:2)
    # records that do not respond to the input (noise only): no count is accepted, the walk keeps zero pairs
    tz = [(; t = r.t, path = r.path, Y = 0.01 .* randn(rng, size(r.Y))) for r in tr]
    vz = [(; t = r.t, path = r.path, Y = 0.01 .* randn(rng, size(r.Y))) for r in va]
    fz = FP.identify(tz; low = tz, high = tz, validation = vz,
        pairs = 0:2, real_words = 0, candidates = :none)
    @test fz.pairs == 0 && !any(c -> c.accepted, fz.pairs_curve)

    # ---- 2. default_candidates (stage 3, D15): counts from the construction, nm masters, L letters, degree 3
    function model_with(nm, L; N = 2)
        FP.IdentifiedModel(h, ComplexF64[complex(-0.01j, j) for j in 1:nm],
            ones(ComplexF64, nm, L), ones(ComplexF64, N, nm),
            zeros(ComplexF64, nm, nm), ComplexF64[], zeros(ComplexF64, N, 0, L),
            FP.IdentificationBlock[], Vector{ComplexF64}[], FP.WordSpec[],
            zeros(N, L), Int[], 1, 2, :midpoint)
    end
    # monomials of degree p in 2nm variables, one of each conjugate pair: (C(2nm+p−1, p) + self-conjugate) / 2
    nmono(nm, p) = (binomial(2nm + p - 1, p) +
                    (iseven(p) ? binomial(nm + p ÷ 2 - 1, p ÷ 2) : 0)) ÷ 2
    for (nm, L) in ((1, 1), (2, 2), (1, 3)), nests in (:two_loads, :all, :none)

        w, b = FP.default_candidates(model_with(nm, L); degree = 3, nests)
        prods = L * nm * (nm + 1) ÷ 2 + L * (L - 1) ÷ 2 * nm^2
        nn = nests === :none ? 0 : nests === :all ? L^2 * nm^2 : L * (L - 1) * nm^2
        @test length(w) == L * nm + prods + nn
        @test length(b) ==
              sum(nmono(nm, p) for p in 2:3) + L * nm^2 + L * nm + prods + nn + L * nm^2
        @test count(x -> x.kind === :one, w) == L * nm &&
              count(x -> x.kind === :product, w) == prods &&
              count(x -> x.kind === :nest, w) == nn
        @test count(x -> x.place === :R, b) == L * nm + L * nm^2          # z_j ΔX^l and the drift Z_(lμ_m) in R
        @test all(x -> x.kind !== :nest || x.letter != w[x.a].letter || nests === :all, w)
    end
    @test FP.default_candidates(model_with(2, 2); nests = :two_loads)[1] |> length == 22   # the case worked by hand: 4 + 10 + 8
    @test isempty(FP.default_candidates(model_with(0, 1))[2])                # no master: nothing to try

    # ---- 3. delay_rule (D22): q + 1 = 2⌈(2 pairs + 2)/N⌉, at most a quarter of the samples, at least 1
    @test FP.delay_rule(2, 1, 1000) == 11 && FP.delay_rule(2, 3, 1000) == 3 &&
          FP.delay_rule(8, 1, 40) == 10 && FP.delay_rule(0, 4, 1000) == 1
    @test FP.delay_rule(1, 2, 3) == 1

    # ---- 4. student_t95: the table and the Cornish–Fisher tail (t_{0.95}(100) = 1.660234, t_{0.95}(1000) = 1.646379)
    @test FP.student_t95(1) == 6.3138 && FP.student_t95(30) == 1.6973
    @test abs(FP.student_t95(100) - 1.660234) < 1e-4 &&
          abs(FP.student_t95(1000) - 1.646379) < 1e-5
    @test issorted([FP.student_t95(ν) for ν in 1:200]; rev = true)
    @test_throws ArgumentError FP.student_t95(0)

    # ---- 5. record_shares: each record's part of Σ‖S y‖²; records Y, 2Y, 3Y share 1 : 4 : 9 at any weights
    r1 = tr[1]
    rr = [(; r1..., Y = c .* r1.Y) for c in (1.0, 2.0, 3.0)]
    for S in ([1.0, 1.0], [3.0, 0.5])
        @test FP.record_shares(rr; sensor_weights = S) ≈ [1, 4, 9] ./ 14 rtol = 1e-12
    end

    # ---- 6. trim_samples: the fraction of embedded samples of smallest weighted norm, over all records
    ya = (; t = collect(0:9) .* h, path = vcat(fill(h, 1, 9), zeros(1, 9)),
        Y = reshape(collect(1.0:10.0), 1, :))
    yb = (; ya..., Y = reshape(collect(11.0:20.0), 1, :) .* -1)
    @test FP.delay_hankel(ya.Y, 0) == ya.Y
    k = FP.trim_samples([ya, yb]; fraction = 0.3, delays = 0, sensor_weights = [1.0])
    @test k[1] == (1:10 .<= 6) && !any(k[2])                             # the 6 = ⌈0.3 · 20⌉ smallest norms are |y| = 1 … 6
    k2 = FP.trim_samples([ya, yb]; fraction = 0.75, delays = 0, sensor_weights = [1.0])
    @test all(k2[1]) && k2[2] == (1:10 .<= 5)
    @test all(all, FP.trim_samples([ya, yb]; fraction = 1.0, delays = 2, sensor_weights = [1.0]))

    # ---- 7. trim_fraction: the fraction chosen in [lo, hi] is the curve's least validation loss, and its fit is the linear start
    # at that fraction (noise-free linear records: every fraction finds the two rates)
    trc = [fs_tm_linear_record(randn(rng, 400), h) for _ in 1:2]
    vac = [fs_tm_linear_record(randn(rng, 400), h) for _ in 1:2]
    tf = FP.trim_fraction(
        trc, vac; pairs = 2, delays = 5, lo = 0.2, hi = 1.0, iterations = 4, real_words = 0)
    @test 0.2 <= tf.fraction <= 1.0 && tf.loss == minimum(last.(tf.curve)) &&
          (tf.fraction, tf.loss) in tf.curve
    @test any(f -> f == 0.2, first.(tf.curve)) && any(f -> f == 1.0, first.(tf.curve))  # both ends evaluated
    @test all(abs(sort(tf.fit.λ; by = imag)[j] - λt[j]) < 1e-6 * abs(λt[j]) for j in 1:2)

    # ---- 8. predict: the free run from rest, and with readings the start fitted to the first K readings
    m = fit.linear
    @test FP.predict(m, va[1].path) == FP.simulate(m, va[1].path)
    lin = FP.identify_linear_part(trc; pairs = 2, real_words = 0)
    mm = FP._from_linear(lin, [1], h)                                          # one master (the first pair), the other a word
    z0 = [0.3 - 0.2im]
    Yz = FP.simulate(mm, trc[1].path; z0)
    Yp = FP.predict(mm, trc[1].path; readings = Yz, K = 30)
    @test maximum(abs.(Yp .- Yz)) < 1e-8 * maximum(abs.(Yz))
    @test maximum(abs.(FP.predict(mm, trc[1].path) .- Yz)) > 1e-3 * maximum(abs.(Yz))   # from rest it is another run

    # ---- 9. convolution_step_weights: exact for a quadratic input, h' = μh + f over one step and over its half (series and recurrence)
    for μ in (complex(-0.3, 2.0), complex(-0.05, 0.1), -40.0 + 0im), hs in (0.1, 0.01)

        E, Eh, w, v = MORFETransients.OnlineIntegration.convolution_step_weights(μ, hs)
        x = μ * hs
        # the exact integrals in BigFloat (in Float64 the closed forms lose digits to cancellation at small |μh|: run 1 of the group)
        X = big(x)
        Mu = big(μ)
        c(z) = ComplexF64(z)
        @test E ≈ exp(x) && Eh ≈ exp(x / 2)
        @test isapprox(w[1] + w[2] + w[3], c((exp(X) - 1) / Mu); rtol = 1e-12)                       # f = 1
        @test isapprox(w[2] * hs / 2 + w[3] * hs, c((exp(X) - 1 - X) / Mu^2); rtol = 1e-12)          # f = t
        @test isapprox(
            w[2] * hs^2 / 4 + w[3] * hs^2, c(2 * (exp(X) - 1 - X - X^2 / 2) /
                                             Mu^3); rtol = 1e-12)   # f = t²
        @test isapprox(v[1] + v[2] + v[3], c((exp(X / 2) - 1) / Mu); rtol = 1e-12)
        @test isapprox(v[2] * hs / 2 + v[3] * hs, c((exp(X / 2) - 1 - X / 2) / Mu^2); rtol = 1e-12)
        @test isapprox(v[2] * hs^2 / 4 + v[3] * hs^2,
            c(2 * (exp(X / 2) - 1 - X / 2 - X^2 / 8) / Mu^3); rtol = 1e-12)
    end

    # ---- 10–12. the swimmer (ExampleModels): the resistance is symmetric positive definite and mirror-symmetric; the full
    # equations at small angles give ẋ = φᵀ ∂A_x φ̇ to second order; the polynomial model's rates are −k/g of G0 and 0
    EM = MORFETransients.ExampleModels
    φ = [0.11, -0.07]
    Rp = EM.swimmer_resistance(φ)
    Rm = EM.swimmer_resistance(-φ)
    Rfull = [Rp.M Rp.N; Rp.N' Rp.P]
    @test norm(Rfull - Rfull') < 1e-14 * norm(Rfull) &&
          minimum(eigvals(Symmetric(Rfull))) > 0
    @test norm(Rp.S - Rm.S) < 1e-12 * norm(Rp.S) &&
          norm(Rp.A[1, :] .+ Rm.A[1, :]) < 1e-12 * norm(Rp.A[1, :])
    @test norm(Rp.A + Rp.M \ Rp.N) < 1e-12 * norm(Rp.A)
    sm = EM.swimmer_model()
    @test sort(real.(sm.rates)) ≈ sort(vcat(-sm.k ./ eigvals(Symmetric(sm.G0)), 0.0))
    @test maximum(real.(sm.rates[1:2])) ≈ -1.0                             # the slowest shape rate is 1/T, T = 1
    τ = [0.4, -0.25]
    for ε in (1e-2, 1e-3)
        s = [0.0, 0.0, 0.0, ε * 0.8, -ε * 0.5]
        ṡ = EM.swimmer_full_rhs(s, τ; c = sm.c, k = sm.k)
        φs = s[4:5]
        φ̇ = ṡ[4:5]
        @test norm((EM.swimmer_resistance(φs).S + sm.c * I) * φ̇ .- (τ .- sm.k .* φs)) <
              1e-12
        # θ = 0 here, so ẋ = ξ₁ = A_x(φ)φ̇ = φᵀ ∂A_x(0) φ̇ (1 + O(φ²)): A_x is odd in φ (mirror symmetry), so A_x(0) = 0 and no
        # quadratic term; the model's Q adds −A_θᵀA_y, the part through θ, which is zero at θ = 0
        dA = (EM.swimmer_resistance([1e-6, 0]).A[1, :] .-
              EM.swimmer_resistance([-1e-6, 0]).A[1, :]) ./ 2e-6
        dB = (EM.swimmer_resistance([0, 1e-6]).A[1, :] .-
              EM.swimmer_resistance([0, -1e-6]).A[1, :]) ./ 2e-6
        x2 = dot(φs, [dA'; dB'] * φ̇)
        @test abs(ṡ[1] - x2) < 10 * ε^2 * abs(x2) + 1e-14
    end
    @test norm(sm.Q .- (let dA = zeros(2, 2), A0 = EM.swimmer_resistance([0.0, 0.0]).A
        for j in 1:2
            e = zeros(2)
            e[j] = 1e-4
            dA[j, :] = (EM.swimmer_resistance(e).A[1, :] .-
                        EM.swimmer_resistance(-e).A[1, :]) ./ 2e-4
        end
        dA .- A0[3, :] * A0[2, :]'
    end)) < 1e-6 * norm(sm.Q)
end
