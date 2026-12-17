module SweepReadingTests

using LinearAlgebra
using Test

using MORFE
using MORFETransients
using MORFETransientsWords
# `cubic_linear_ratio` is a figure metric: examples/common/FigureMetrics.jl
isdefined(Main, :FigureMetrics) ||
    Base.include(Main, joinpath(
        @__DIR__, "..", "..", "..", "..", "examples", "common", "FigureMetrics.jl"))
using Main.FigureMetrics: cubic_linear_ratio

# The two readings a page takes of its own sweep — `log_slope` and `cubic_linear_ratio`.
# Neither is a residual and neither is drawn; both are printed beside a sweep to say what
# the sweep is a statement about. Asserted here on synthetic data with a
# known answer, so a failure names the metric rather than a page.

@testset "log_slope" begin
    @testset "a synthetic power law fits its exponent exactly" begin
        # Exact, to 1e-12, because there is nothing to estimate: the points lie on the
        # line the fit is looking for, and a least-squares slope through collinear data is
        # that line. Anything looser here would be hiding an arithmetic defect behind a
        # tolerance chosen for noisy data.
        amplitudes = [1.0, 0.5, 0.25, 0.125, 0.0625]
        for exponent in (1.0, 2.0, 3.0, 4.5, 6.0)
            values = 0.037 .* amplitudes .^ exponent
            fit = log_slope(amplitudes, values; floor = 0.0, ceiling = Inf,
                keep = length(amplitudes))
            @test fit.slope≈exponent atol=1e-12
            @test fit.points == length(amplitudes)
        end
    end

    @testset "the floor and the ceiling are what the fit is for" begin
        # Three regimes on one ladder, which is the shape of every convergence sweep the
        # pages draw: a saturated top, a clean power law, and a roundoff floor at the
        # bottom. Only the middle one carries a rate.
        amplitudes = [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
        clean = 0.02 .* amplitudes .^ 3
        ladder = copy(clean)
        ladder[1] = 4.0                      # past E = 1: saturated, biases the slope up
        ladder[end] = 1.0e-11                # at the integrator floor: biases it down
        # Fitted over the whole ladder the answer is neither 3 nor close to it.
        whole = log_slope(amplitudes, ladder; floor = 0.0, ceiling = Inf,
            keep = length(amplitudes)).slope
        @test !isapprox(whole, 3.0; atol = 0.3)
        # Gated, it is exactly 3: the four surviving points are collinear in log-log.
        gated = log_slope(amplitudes, ladder; floor = 1.0e-8, ceiling = 0.5, keep = 4)
        @test gated.slope≈3.0 atol=1e-12
        @test gated.points == 4
        # `keep` takes the *last* usable samples — the asymptotic end of an amplitude
        # sweep — not the first.
        @test log_slope(amplitudes, ladder; keep = 2).points == 2
        rising = [0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0]
        mixed = [0.02 * rising[1]^3, 0.02 * rising[2]^3, (0.4 .* rising[3:end])...]
        @test log_slope(rising, mixed; keep = 2).slope≈3.0 atol=1e-12
        @test log_slope(reverse(rising), reverse(mixed); keep = 2).slope≈3.0 atol=1e-12
    end

    @testset "too few usable points is NaN, not a throw" begin
        # A quantity that is identically zero across the ladder has no rate, and that is a
        # property of the model — an unforced channel — rather than a caller error.
        @test isnan(log_slope([1.0, 0.5, 0.25], zeros(3)).slope)
        @test log_slope([1.0, 0.5, 0.25], zeros(3)).points == 0
        @test isnan(log_slope([1.0, 0.5, 0.25], [1.0e-3, 0.0, 0.0]).slope)
        @test isnan(log_slope([1.0, 0.5], [Inf, NaN]).slope)
        # Two identical abscissae carry no slope either: the denominator is zero.
        @test isnan(log_slope([0.5, 0.5], [1.0e-3, 2.0e-3]; floor = 0.0,
            ceiling = Inf, keep = 2).slope)
    end

    @testset "it is the fit the residual sweeps report" begin
        # `ResidualSampling._least_squares_slope` delegates here, which is the whole point
        # of the promotion: one implementation, and the floor logic left where it belongs.
        @test log_slope === MORFETransientsWords.ExperimentControls.log_slope
        @test :log_slope in names(MORFETransientsWords)
    end
end

@testset "cubic_linear_ratio" begin
    @testset "a hand-computed value, at the peak and nowhere else" begin
        K = [2.0 -1.0; -1.0 2.0]
        kappa = 0.35
        # Three instants; column 2 has the largest displacement norm
        # (`sqrt(0.5^2 + 0.1^2) = 0.5099` against 0.1 and 0.2), so it is the one read.
        # There `(K x)_1 = 2(0.5) - 1(0.1) = 0.9` and the cubic force is
        # `0.35 * 0.5^3 = 0.04375`, so the ratio is `0.04375 / 0.9`.
        trajectory = [0.1 0.5 0.2;
                      0.0 0.1 0.0]
        @test cubic_linear_ratio(trajectory, K, kappa)≈0.04375 / 0.9 atol=1e-14
        # Complex storage is read by its real part, which is what a full-order trajectory
        # held in a complexified companion state needs.
        @test cubic_linear_ratio(ComplexF64.(trajectory), K, kappa) ==
              cubic_linear_ratio(trajectory, K, kappa)
        # The second degree of freedom at the same instant: `(K x)_2 = -0.5 + 0.2 = -0.3`,
        # cubic `0.35 * 0.1^3 = 3.5e-4`.
        @test cubic_linear_ratio(trajectory, K, kappa; dof = 2)≈3.5e-4 / 0.3 atol=1e-14
    end

    @testset "the peak instant is not the ratio of two maxima" begin
        # The distinction the metric exists for. Here the cubic force is largest at one
        # instant and the linear force at another, so a ratio of separately-taken maxima
        # reports a number no state of the system ever had.
        K = [1.0 0.0; 0.0 1.0]
        kappa = 1.0
        trajectory = [2.0 0.5;
                      0.0 8.0]
        # Column 2 has the larger norm, so the reading is at `x = (0.5, 8.0)`:
        # `1.0 * 0.5^3 / 0.5 = 0.25`.
        @test cubic_linear_ratio(trajectory, K, kappa)≈0.25 atol=1e-14
        # The ratio of maxima would be `max(|x_1|^3) / max(|x_1|) = 8 / 2 = 4`, which is
        # sixteen times larger and describes no instant.
        @test cubic_linear_ratio(trajectory, K, kappa) != 4.0
    end

    @testset "no linear force at the peak has no ratio" begin
        # `NaN` rather than an infinity: the ratio has no value there, and a page that
        # printed `Inf` would be reporting an infinitely nonlinear response.
        K = [0.0 0.0; 0.0 1.0]
        @test isnan(cubic_linear_ratio([0.3 0.7; 0.0 0.0], K, 0.35))
        @test :cubic_linear_ratio in names(Main.FigureMetrics)     # a figure metric since S5
    end
end

end # module SweepReadingTests
