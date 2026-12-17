# test_word_moments.jl — `word_moments`, Appendix D.6's mean and variance from the words of up to three letters.
# (a) analytic: one mode under an additive letter, dx = λx dt + g dB: the variance is the isometry g²(e^{2λt} − 1)/(2λ) of
#     Appendix D.6 (Moments without sampling) and nothing else; a linear load that multiplies the state, dx = λx dt + γ x ∘ σ dB,
#     has E x = x0 e^{(λ+σ²γ²/2)t}: the mean shift to order σ² is x0 (σ²γ²/2) t e^{λt};
# (b) Example D.1 (ex:chain-moments, Mean and variance of a chain without sampling): page 10's six-mass chain, a Brownian letter
#     on mass 1's ground spring at three times its nominal strength, five master periods, from the master pair. The curves of the stored example
#     (oracle/word_moments_six_5T1_s3.csv) are reproduced from the model's coefficients; against its 10 000 stored sampled paths the
#     variance of up to three letters is closer than one letter's, and inside the stored deviations.
using MORFETransients.ResponseStatistics: word_moments
using LinearAlgebra, Test

@testset "word_moments (Appendix D.6, Example D.1)" begin
    # ---- (a) analytic cases
    λ, gl, x0, tend, n = -0.3, 0.8, 0.0, 4.0, 400
    r = word_moments(
        fill(λ, 1, 1), [gl], zeros(1, 1), [x0], 1.0, tend, n; readouts = ones(1, 1))
    want = gl^2 .* (exp.(2λ .* r.t) .- 1) ./ (2λ)
    @test maximum(abs.(r.variance_one_letter[1, :] .- want)) < 1e-10
    @test all(iszero, r.variance_two_letters) && all(iszero, r.variance_three_letters) &&
          all(iszero, r.mean_shift)
    γ, σ, x0 = 0.5, 0.2, 1.3
    r = word_moments(
        fill(λ, 1, 1), [0.0], fill(γ, 1, 1), [x0], σ, tend, n; readouts = ones(1, 1))
    @test maximum(abs.(r.mean0[1, :] .- x0 .* exp.(λ .* r.t))) < 1e-10
    @test maximum(abs.(r.mean_shift[1, :] .- x0 * σ^2 * γ^2 / 2 .* r.t .* exp.(λ .* r.t))) <
          1e-10
    # the variance of the linear multiplicative letter, exactly x0² e^{2λt}(e^{(2σ²γ²)t} − e^{σ²γ²t}) (Itô form, drift λ + σ²γ²/2),
    # to order σ⁴: one letter σ²γ²x0² t e^{2λt}, two and three letters (3/2)σ⁴γ⁴x0² t² e^{2λt}
    @test maximum(abs.(r.variance_one_letter[1, :] .-
                       σ^2 * γ^2 * x0^2 .* r.t .* exp.(2λ .* r.t))) < 1e-10
    @test maximum(abs.(r.variance_two_letters[1, :] .+ r.variance_three_letters[1, :] .-
                       1.5 * σ^4 * γ^4 * x0^2 .* r.t .^ 2 .* exp.(2λ .* r.t))) < 1e-10

    # ---- (b) Example D.1: the model, as s0_chain_moments.py builds it (page 10's chain rescaled to ω_max = 4π/10)
    masses = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8]
    kg, kc, al28, be28 = 4.0, 18.0, 0.04, 0.002
    k2_28, k3_28 = 8.0, 0.35
    ε = 0.3
    nm = length(masses)
    M = Diagonal(masses)
    K28 = zeros(nm, nm)
    for i in 1:nm
        K28[i, i] += kg
        i < nm && (K28[i, i] += kc; K28[i + 1, i + 1] += kc;
            K28[i, i + 1] -= kc; K28[i + 1, i] -= kc)
    end
    s_ = (4π / 10) / sqrt(maximum(eigvals(Symmetric(K28), Symmetric(Matrix(M)))))
    a_ = s_^2
    K = a_ .* K28
    C = s_ * al28 .* M .+ (be28 / s_) .* K
    κ2, κ3 = a_ * k2_28, a_ * k3_28
    Minv = inv(Matrix(M))
    N = 2nm
    A = [zeros(nm, nm) I; -Minv*K -Minv*C]
    G = zeros(N, N)
    G[(nm + 1):end, 1:nm] .= -ε .* Minv[:, 1:1] .* (a_ * kg) .* [1.0 zeros(1, nm - 1)]   # −ε M⁻¹ K_p, K_p = a kg e₁e₁ᵀ
    H = zeros(N, N, N)
    H[nm + 1, 1, 1] = -2κ2 / masses[1]                  # f(x) = A x − (κ2 x₁² + κ3 x₁³)/m₁ in mass 1's row
    T = zeros(N, N, N, N)
    T[nm + 1, 1, 1, 1] = -6κ3 / masses[1]
    ev, Φ = eigen(A)
    ord = sortperm(abs.(ev))
    ev, Φ = ev[ord], Φ[:, ord]
    Ψ = inv(Φ)
    i1 = findfirst(e -> imag(e) > 0, ev)
    λ1 = ev[i1]
    φ1 = Φ[:, i1] ./ Φ[1, i1]
    ψ1 = Ψ[i1, :] .* Φ[1, i1]
    T1 = 2π / imag(λ1)
    ωmax = maximum(abs.(ev))
    TWp = 3π / ωmax
    σ = 0.3 / (ε * sqrt(TWp)) * 3                                            # three times the nominal strength
    TW = 5T1
    nsteps = Int(ceil(TW / (2π / ωmax / 60) / 100)) * 100
    xs0 = 2 .* real.(0.1 .* φ1)                                              # start on the master pair, x₁(0) = 0.2
    R = vcat(real.(ψ1)', [1.0 zeros(1, N - 1)], [zeros(1, nm - 1) 1.0 zeros(1, nm)])   # master Re z, mass 1, the tip
    # the stored curves
    path = joinpath(@__DIR__, "oracle", "word_moments_six_5T1_s3.csv")
    ls = [l for l in readlines(path) if !startswith(l, "#")]
    hd = split(ls[1], ",")
    D = Dict(h => [parse(Float64, split(l, ",")[j]) for l in ls[2:end]]
    for (j, h) in enumerate(hd))
    @test nsteps == length(D["t"]) - 1 == 1300
    @test isapprox(
        T1, parse(Float64, match(r"T1 = ([0-9.eE+-]+)", readlines(path)[1]).captures[1]);
        rtol = 1e-12)
    w = word_moments(A, zeros(N), G, xs0, σ, TW, nsteps; H, T, readouts = R)
    @test maximum(abs.(w.t .- D["t"])) < 1e-12 * TW
    k0 = nsteps ÷ 10 + 1                                                     # t ≥ 0.5 T1, as the stored comparison
    for (j, o) in enumerate(("master_Re_z", "x1", "tip"))
        relmax(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
        @test relmax(w.mean0[j, :], D["cf_$(o)_mean0"]) < 1e-9
        @test relmax(w.mean_shift[j, :], D["cf_$(o)_mean_shift"]) < 1e-9
        @test relmax(w.variance_one_letter[j, :], D["cf_$(o)_var_lin"]) < 1e-9
        @test relmax(w.variance_two_letters[j, :] .+ w.variance_three_letters[j, :], D["cf_$(o)_var_mix"]) <
              1e-9
        # against the 10 000 stored sampled paths (Stratonovich Heun): the variance of up to three letters within 2.5 % of the
        # sampled variance (stored: 1.1 %, 1.9 %, 2.4 %), the one-letter variance farther in rms, the mean shift inside two
        # standard errors at every time after 0.5 T1
        vmc = D["mc_$(o)_var"][k0:end]
        rr(v) = sqrt(sum(abs2, v[k0:end] .- vmc) / sum(abs2, vmc))
        @test maximum(abs.(w.variance[j, k0:end] .- vmc)) / maximum(vmc) < 0.025
        @test rr(w.variance[j, :]) < rr(w.variance_one_letter[j, :])
        @test all(abs.(w.mean_shift[j, k0:end] .- D["mc_$(o)_shift"][k0:end]) .<=
                  2 .* D["mc_$(o)_se_mean"][k0:end])
        # a Gaussian band: the variance from the coefficients inside two standard errors of the sampled one at most times
        @test count(abs.(w.variance[j, k0:end] .- vmc) .<=
                    2 .* D["mc_$(o)_se_var"][k0:end]) >= 0.9 * length(vmc)
    end
    # (the example's figure numbers at five periods, tip mean shift −3.1e-4 and variance 3.26e-4, are the last samples of the
    # stored curves cf_tip_mean_shift (−3.094e-4) and cf_tip_var_lin + cf_tip_var_mix (3.264e-4), which the loop above
    # matches to 1e-9; their second check was removed on 13 December 2026, test review (c))
end
