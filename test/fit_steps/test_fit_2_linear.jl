# test_fit_2_linear.jl — Chapter 7, step 2 (the linear part). Guards `identify_linear_part` (step 2 of Section 7.3, Identification
# workflow: the delay-embedded subspace start, then the rates refined on the free-run loss with the amplitudes by variable
# projection): on records of the LINEAR two masses (2 DOF, damped, a held force on mass 1) the two pairs' rates must be the model's
# eigenvalues.
#
# Why exactly: a held force (zero-order hold) gives over one step ∫ e^{μ(t_{k+1}−s)} f_k ds = e^{μh/2} f_k h · sinh(μh/2)/(μh/2), so
# each midpoint word is the exact convolution times a constant per rate; the readings of a linear model from rest are exactly
# Σ_q 2 Re(R_q · convolution at λ_q) (partial fractions of a strictly proper transfer function). The free-run loss therefore has a
# zero at the true eigenvalues; noise-free, the fit must land there to the solver's precision. With 1 % white sensor noise the
# free-run (output-error) loss is a consistent estimate; its minimum is the noise floor σ² = 1e-4.
@testset "Step 2 (linear part): the rates of the linear two masses" begin
    λt = fs_tm_eigs()                                     # −0.01 ± 0.99995i, −0.02 ± 1.7320i
    h = 0.1
    n = 1000
    rng = MersenneTwister(20261127)
    recs = [fs_tm_linear_record(randn(rng, n), h) for _ in 1:3]
    lin = FP.identify_linear_part(recs; pairs = 2, real_words = 0)
    λf = sort(lin.λ; by = imag)
    @test length(λf) == 2 && isempty(lin.ρ)
    # noise-free: the exact minimiser; tolerance 1e-7 |λ| (Levenberg–Marquardt's stop near a zero residual is far below it)
    for j in 1:2
        @test abs(λf[j] - λt[j]) <= 1e-7 * abs(λt[j])
    end
    @test lin.loss < 1e-12
    # 1 % sensor noise on every sensor (fixed seed). Tolerances from the estimator's spread, σ/√N ≈ 0.01/√6000 ≈ 1.3e-4 of the signal:
    # frequencies to 2e-3 relative (15× that scale), decays to 20 % (the decay is 1 % and 1.2 % of |λ|, so the same absolute error
    # is ~100× larger relative to it), and the loss at its minimum equals the noise floor 1e-4 to ±10 % (the sample variance of
    # 6000 noise values has a relative spread of √(2/6000) ≈ 1.8 %; the fitted parameters remove a negligible 8/6000)
    rn = [fs_noisy(r, 0.01, rng) for r in recs]
    ln = FP.identify_linear_part(rn; pairs = 2, real_words = 0)
    λn = sort(ln.λ; by = imag)
    for j in 1:2
        @test abs(imag(λn[j]) - imag(λt[j])) <= 2e-3 * imag(λt[j])
        @test abs(real(λn[j]) - real(λt[j])) <= 0.2 * abs(real(λt[j]))
    end
    @test 0.9e-4 <= ln.loss <= 1.1e-4
    @info "step 2: |Δλ|/|λ| noise-free" abs.(λf .- λt) ./ abs.(λt) "1 % noise: ΔIm/Im, ΔRe/|Re|, loss" (abs.(imag.(λn .-
                                                                                                                   λt)) ./
                                                                                                        imag.(λt)) (abs.(real.(λn .-
                                                                                                                               λt)) ./
                                                                                                                    abs.(real.(λt))) ln.loss
end
