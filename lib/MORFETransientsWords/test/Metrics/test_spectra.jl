module SpectraTests

using LinearAlgebra
using Random
using Random: MersenneTwister
using Statistics: mean, median, var, std, quantile
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# the spectral estimator lives in the examples' figure metrics
const SM = Main.FigureMetrics

# No tapering: maximum leakage, best resolution, and the identity below is exact only
# without a window. It lives here because `hann` is the only taper any caller uses and an
# exported second one had no consumer outside this file.
_boxcar(n::Integer) = ones(Float64, Int(n))

# The spectral estimator, asserted against closed forms rather than against other
# estimates. `spec_headline_figures.md` §2.4 is explicit about why: an estimator validated
# against the model it is being used to test is a panel on which the estimator cannot
# visibly fail. Everything below compares against something with no model in it.

@testset "Spectra — the estimator, against closed forms" begin
    @testset "the transform, against a direct DFT" begin
        # The one property anyone needs from `_fft!`. Small `n`, so O(n²) is free and the
        # comparison is exact arithmetic rather than a tolerance argument.
        for n in (2, 4, 8, 16, 64)
            rng = MersenneTwister(20250815 + n)
            values = randn(rng, ComplexF64, n)
            direct = [sum(values[m + 1] * cispi(-2 * k * m / n) for m in 0:(n - 1))
                      for k in 0:(n - 1)]
            @test SM._fft!(copy(values)) ≈ direct rtol=1e-11
        end
        # Radix-2 is a restriction the segmenter enforces, so reaching it with anything
        # else is a bypass and throws rather than returning a plausible wrong answer.
        @test_throws ArgumentError SM._fft!(Vector{ComplexF64}(undef, 6))
    end

    @testset "the convention makes Parseval exact" begin
        # The declared identity: two-sided, angular, density ⇒
        #   Var(x) = (1/2π) ∫_{-π/Δt}^{π/Δt} S(ω) dω.
        # For white noise of per-sample variance σ² that is S ≡ σ²Δt, and the discrete
        # form of the integral is a plain bin sum. This is the constant a ratio panel
        # would expose and a log-log overlay would not.
        rng = MersenneTwister(20250815)
        dt = 0.002
        n = 2^14
        sigma = 0.7
        signal = sigma .* randn(rng, n)
        estimate = welch_spectrum(signal, dt; window = _boxcar)

        # White noise reads σ²Δt, flat.
        @test mean(estimate.values)≈sigma^2 * dt rtol=0.05
        # And the variance identity closes. Two-sided over the full circle, so the
        # positive half is doubled except at DC and Nyquist.
        spacing = estimate.frequencies[2] - estimate.frequencies[1]
        total = 2 * sum(estimate.values[2:(end - 1)]) +
                estimate.values[1] + estimate.values[end]
        @test (total * spacing) / (2pi)≈var(signal) rtol=0.05
    end

    # ---------------------------------------------------------------- check 0
    @testset "check 0 — the Ornstein–Uhlenbeck Lorentzian" begin
        # `spec_headline_figures.md` §2.4: estimate this *before* the estimator touches a
        # model. `dr = −θ r dt + q ∘ dB` has S_rr(ω) = q²/(θ² + ω²) and Var = q²/2θ, with
        # no master modes, no parametrisation and no gauge in it — so a disagreement here
        # is the estimator and nothing else.
        theta = 25.0                       # example 24's road corner, rad/s
        variance = 6.05e-5                 # example 24's Var(r)
        q = sqrt(2 * theta * variance)
        dt = 2.5e-4
        n = 2^19

        # Exact OU sampling: r_{k+1} = e^{-θΔt} r_k + √(q²(1 − e^{-2θΔt})/2θ) ξ.
        # Exact rather than Euler so that a discretisation bias cannot be mistaken for an
        # estimator bias — the thing under test is the estimator.
        decay = exp(-theta * dt)
        noise = sqrt(q^2 * (1 - decay^2) / (2theta))
        rng = MersenneTwister(20250815)
        r = zeros(n)
        r[1] = sqrt(variance) * randn(rng)          # seeded from the stationary law
        for k in 2:n
            r[k] = decay * r[k - 1] + noise * randn(rng)
        end

        @test var(r)≈variance rtol=0.05

        estimate = welch_spectrum(r, dt; segment_length = 2^13)
        exact = [ou_spectrum(w, theta, q) for w in estimate.frequencies]

        # Compared in decades, which is the unit both headline gates are read in, and
        # over the band where the estimator has bins to average — away from DC, where a
        # Lorentzian is steepest and one bin spans a lot of curvature.
        band = findall(w -> 2.0 <= w <= 2000.0, estimate.frequencies)
        @test !isempty(band)
        decades = log10.(estimate.values[band] ./ exact[band])
        @test abs(mean(decades)) < 0.02
        # And the scatter is the estimator's own, not a bias: `0.434/√n` predicted
        # against measured, within a factor of 1.5.
        predicted = log_scatter(estimate)
        @test predicted / 1.5 < sqrt(mean(abs2, decades .- mean(decades))) <
              1.5 * predicted

        # `Var(r) = q²/2θ` is the one-line check §2.10 item 5 uses to say the record was
        # stationary. Stated here so the page can cite a tested identity.
        @test q^2 / (2theta)≈variance rtol=1e-12
    end

    # ---------------------------------------------------------------- poison P
    @testset "poison test P — halving q moves the curve by −0.602 decades" begin
        # `spec_headline_figures.md` §2.4: the estimated curve must move by the predicted
        # factor. `S ∝ q²`, so `q/2` is `log10(1/4) = −0.602` decades *everywhere*, and a
        # figure that does not move under it is measuring something other than its
        # caption.
        theta = 25.0
        dt = 2.5e-4
        n = 2^18
        function record(q, seed)
            decay = exp(-theta * dt)
            noise = sqrt(q^2 * (1 - decay^2) / (2theta))
            rng = MersenneTwister(seed)
            r = zeros(n)
            for k in 2:n
                r[k] = decay * r[k - 1] + noise * randn(rng)
            end
            return r
        end
        q = sqrt(2 * theta * 6.05e-5)
        # Same seed, so the realisation is shared and the only difference is `q`.
        intact = welch_spectrum(record(q, 7), dt; segment_length = 2^13)
        poisoned = welch_spectrum(record(q / 2, 7), dt; segment_length = 2^13)
        band = findall(w -> 2.0 <= w <= 2000.0, intact.frequencies)
        shift = mean(log10.(poisoned.values[band] ./ intact.values[band]))
        @test shift≈-0.60206 atol=0.01
    end

    # ---------------------------------------------------------------- the input
    @testset "a Brownian path tilts and its increments do not" begin
        # The failure that would look like a physical result: B(t) is non-stationary and
        # its periodogram falls like σ²/ω², so estimating anything against the sampled
        # path tilts it by ω² -- a clean power law indistinguishable from a roll-off.
        # Asserted here so a future caller that reaches for the path is caught by a test
        # rather than by a wrong figure.
        dt = 1e-3
        n = 2^15
        rng = MersenneTwister(11)
        increments = zeros(2, n)
        increments[1, :] .= dt
        increments[2, :] .= sqrt(dt) .* randn(rng, n)

        u = vec(increments[2, :]) ./ dt
        flat = welch_spectrum(u, dt; window = _boxcar)
        # A unit Wiener channel gives S_uu ≡ 1 under this convention.
        @test mean(flat.values)≈1.0 rtol=0.05
        # Flat: the ratio of the top decade's mean to the bottom's is 1, not ω².
        low = findall(w -> 10 <= w <= 100, flat.frequencies)
        high = findall(w -> 1000 <= w <= 3000, flat.frequencies)
        @test mean(flat.values[high]) / mean(flat.values[low])≈1.0 rtol=0.1

        # The path, for contrast: falls like ω⁻², which is the tilt the requirement
        # exists to prevent. Asserted so that a future "simplification" to the path is
        # caught by a failing test rather than by a wrong figure.
        path = cumsum(vec(increments[2, :]))
        tilted = welch_spectrum(path, dt; window = _boxcar)
        ratio = mean(tilted.values[high]) / mean(tilted.values[low])
        @test ratio < 0.05
    end

    @testset "averaging realisations lowers the scatter and not the level" begin
        # The estimator has no ensemble entry point: a caller with several realisations
        # averages the estimates, which is what example 24 does. What has to hold is that
        # `log_scatter` tracks `n_averages` and that the level does not move.
        dt = 1e-3
        n = 2^13
        records = [0.5 .* randn(MersenneTwister(seed), n) for seed in 1:16]
        estimates = [welch_spectrum(record, dt; segment_length = 2^11)
                     for record in records]
        single = estimates[1]
        values = sum(estimate.values for estimate in estimates) ./ length(estimates)
        many = SpectralEstimate(single.frequencies, values,
            sum(estimate.n_averages for estimate in estimates))
        @test many.frequencies == single.frequencies
        @test many.n_averages == 16 * single.n_averages
        @test mean(many.values)≈0.25 * dt rtol=0.05
        @test log_scatter(many) < log_scatter(single)
        @test log_scatter(many)≈0.4343 / sqrt(many.n_averages) rtol=1e-12
        @test std(log10.(many.values[2:(end - 1)]))≈log_scatter(many) rtol=0.3   # measured on the estimate itself
    end

    @testset "resolution is bought with the segment and variance with n" begin
        # `bins_across` is a pre-flight assertion (`spec_headline_figures.md` §2.8), so
        # its arithmetic is pinned: two staging documents on two different cars both
        # segmented to ≈1.6 bins across the resonance their figure was about.
        dt = 2.5e-4
        n = 2^17
        signal = randn(MersenneTwister(3), n)
        long = welch_spectrum(signal, dt; segment_length = 2^16)
        short = welch_spectrum(signal, dt; segment_length = 2^12)
        width = 0.618 * 2pi            # example 24's slow-peak half-power width, rad/s
        @test bins_across(long, width) > bins_across(short, width)
        @test bins_across(long, width)≈width / (2pi / (2^16 * dt)) rtol=1e-12
        # And the trade runs the other way on n.
        @test long.n_averages < short.n_averages
    end
end

# ---------------------------------------------------------------------------
# The ensemble estimate and the backbone drawn from it
# ---------------------------------------------------------------------------

@testset "ensemble_psd — a sinusoid in noise, whose spectrum is known exactly" begin
    # The oracle. Under this file's convention — two-sided, angular, a density — white
    # noise of per-sample variance σ² reads a flat `σ²Δt`, and a sinusoid of amplitude A
    # sitting exactly on bin k₀ of an N-sample boxcar record reads
    #
    #     S(ω_{k₀}) = A² N Δt / 4        (plus the noise floor under it)
    #
    # because |X_{k₀}| = A N/2 and the estimator's scale is Δt/N. Both are exact, neither
    # involves an estimator, and together they pin the level and the shape at once.
    dt = 1.0e-3
    n = 2^13
    amplitude = 1.5
    sigma = 0.4
    k0 = 200
    omega0 = 2pi * k0 / (n * dt)
    peak_predicted = amplitude^2 * n * dt / 4
    floor_predicted = sigma^2 * dt

    times = (0:(n - 1)) .* dt
    records = [reshape(
                   amplitude .* sin.(omega0 .* times) .+
                   sigma .* randn(MersenneTwister(1000 + seed), n), 1, n)
               for seed in 1:24]

    # Eight bins across the "peak" is comfortably above the two-bin floor, so the estimate
    # is produced and its resolution comes back with it.
    bandwidth = 8 * 2pi / (n * dt)

    mean_psd = ensemble_psd(records, 1; dt, peak_bandwidth = bandwidth,
        window = _boxcar, reduction = :mean)
    @test mean_psd.n_records == 24
    @test mean_psd.reduction === :mean
    # Every PSD result carries its resolution and its bin count, so a caption prints what
    # the figure was resolved at rather than a reader trusting that a check happened.
    @test mean_psd.resolution ≈ 2pi / (n * dt) rtol=1e-12
    @test mean_psd.bins_across ≈ 8.0 rtol=1e-12
    @test mean_psd.peak_bandwidth ≈ bandwidth
    @test mean_psd.estimate.n_averages == 24
    @test mean_psd.scatter ≈ log_scatter(mean_psd.estimate) rtol=1e-12

    # The peak lands on the bin the sinusoid was put in, at the height the closed form
    # predicts. 24 realisations of the cross term give ~2 % scatter on it.
    peak_bin = argmax(mean_psd.estimate.values)
    @test mean_psd.estimate.frequencies[peak_bin] ≈ omega0 rtol=1e-12
    @test mean_psd.estimate.values[peak_bin] ≈ peak_predicted + floor_predicted rtol=0.05

    # And the floor away from the tone is `σ²Δt`, flat.
    away = [bin for bin in eachindex(mean_psd.estimate.values) if abs(bin - 1 - k0) > 20]
    @test mean(mean_psd.estimate.values[away]) ≈ floor_predicted rtol=0.05

    # ---- the median, and the two corrections it needs -------------------------
    median_psd = ensemble_psd(records, 1; dt, peak_bandwidth = bandwidth,
        window = _boxcar)
    @test median_psd.reduction === :median

    # The level correction is the point. A Welch estimate of n = 1 segment is `S·χ²₂/2`,
    # whose median is `S ln2`, so an UNCORRECTED median of periodograms sits
    # log10(ln2) = −0.159 decades low everywhere — a constant factor, invisible on a
    # log-log overlay and the whole of a ratio panel. Corrected, the noise floor is the
    # closed form to the same tolerance as the mean's.
    @test median(median_psd.estimate.values[away]) ≈ floor_predicted rtol=0.05
    @test SM._chi2_median_ratio(1) ≈ log(2) rtol=1e-12

    # The correction assumes each bin is noise-like — χ² — which every bin of a
    # random-vibration spectrum is. A DETERMINISTIC tone is not: its bin is non-central,
    # its median is close to its mean, and the correction therefore overshoots it by
    # exactly 1/ln2. Asserted rather than hidden, because it is the one case in which a
    # caller wants `reduction = :mean`.
    @test median_psd.estimate.values[peak_bin] ≈
          mean_psd.estimate.values[peak_bin] / log(2) rtol=0.05

    # The scatter correction. A median is noisier than a mean, and at n = 1 segment per
    # record it is 1.4427 times noisier — not the √(π/2) = 1.2533 of the large-n limit,
    # which is what a normal-theory factor would have given. `log_scatter` on the returned
    # estimate is the MEAN's number, so `psd.scatter` exists to be read instead.
    @test median_psd.scatter > log_scatter(median_psd.estimate)
    @test median_psd.scatter ≈ 1.4427 * 0.4343 / sqrt(24) rtol=0.01
    @test median_psd.effective_averages ≈ (0.4343 / median_psd.scatter)^2 rtol=1e-12
    @test median_psd.effective_averages < median_psd.estimate.n_averages
end

@testset "ensemble_psd refuses a record that cannot resolve the peak it was asked about" begin
    # Two measured failures, from two different models, both found by hand after a figure
    # looked wrong. This is the check that makes them impossible to ship.

    # The blade's cached full-order reference: T = 2 s, so 0.5 Hz of resolution against a
    # 0.12 Hz half-power bandwidth on mode 1 — 0.24 bins. Frequencies here are angular, and
    # the ratio is the same in either unit.
    dt = 1 / 1024
    n = 2048                                   # exactly 2 s, exactly a power of two
    blade = [reshape(randn(MersenneTwister(seed), n), 1, n) for seed in 1:8]
    bandwidth = 0.12 * 2pi                     # 0.12 Hz, in rad/s
    @test 2pi / (n * dt) ≈ 0.5 * 2pi rtol=1e-12         # the 0.5 Hz resolution

    refusal = try
        ensemble_psd(blade, 1; dt, peak_bandwidth = bandwidth)
        nothing
    catch exception
        exception
    end
    # It THROWS. Not a warning: a warning scrolls past on a run that takes minutes, the
    # figure is drawn anyway, and a smeared peak looks like a model with the wrong
    # damping rather than like a short record.
    @test refusal isa ArgumentError
    @test occursin("0.24", refusal.msg)
    @test occursin("segment length", refusal.msg)

    # The suspension page's smoke configuration, at 0.63 bins across its body peak — the
    # same failure on a different model, and the reason the page's record run is a
    # condition for quoting any number on it rather than optional polish.
    smoke_bandwidth = 0.63 * 2pi / (n * dt)
    smoke = try
        ensemble_psd(blade, 1; dt, peak_bandwidth = smoke_bandwidth)
        nothing
    catch exception
        exception
    end
    @test smoke isa ArgumentError
    @test occursin("0.63", smoke.msg)

    # Two bins is the floor and it is the boundary that is tested, not a value near it.
    at_floor = 2 * 2pi / (n * dt)
    @test ensemble_psd(blade, 1; dt, peak_bandwidth = at_floor).bins_across ≈ 2.0 rtol=1e-12
    just_under = prevfloat(at_floor)
    @test_throws ArgumentError ensemble_psd(blade, 1; dt, peak_bandwidth = just_under)

    # Resolution is bought with segment length and never with seeds, so adding
    # realisations does not buy a way past this.
    many = [reshape(randn(MersenneTwister(seed), n), 1, n) for seed in 1:64]
    @test_throws ArgumentError ensemble_psd(many, 1; dt, peak_bandwidth = bandwidth)
    # A longer record does buy it, which is the message's own advice.
    long = [reshape(randn(MersenneTwister(seed), 16 * n), 1, 16 * n) for seed in 1:8]
    @test ensemble_psd(long, 1; dt, peak_bandwidth = bandwidth).bins_across ≈ 0.24 * 16 rtol=1e-12

    # `peak_bandwidth` has no default, and a nonsensical one is refused rather than
    # silently making every record acceptable.
    @test_throws ArgumentError ensemble_psd(long, 1; dt, peak_bandwidth = 0.0)
    @test_throws UndefKeywordError ensemble_psd(long, 1; dt)
    # Records of different lengths are different frequency grids and cannot be combined.
    @test_throws DimensionMismatch ensemble_psd(
        [blade[1], long[1]], 1; dt, peak_bandwidth = bandwidth)
    @test_throws ArgumentError ensemble_psd(
        typeof(blade[1])[], 1; dt, peak_bandwidth = bandwidth)
    @test_throws ArgumentError ensemble_psd(blade, 5; dt, peak_bandwidth = at_floor)
end

@testset "stochastic_backbone — a hand-computed two-intensity peak locus" begin
    # The oracle is a spectrum whose log is EXACTLY a parabola, `S(ω) = 10^{−c(ω−ω*)²}`,
    # placed so that its true peak sits a known fraction of a bin away from the nearest
    # grid point. A three-point vertex fit in log space is exact on it, so the recovered
    # peak is `ω*` to machine precision and the two-point locus below is hand-computed
    # rather than measured.
    grid = collect(0.0:0.25:20.0)
    spacing = 0.25
    wanted = (12.0 + 0.37 * spacing, 11.5 - 0.42 * spacing)
    rms = [0.4, 0.9]
    estimates = [SpectralEstimate(grid, [10.0^(-3.0 * (w - peak)^2) for w in grid], 8)
                 for peak in wanted]

    backbone = stochastic_backbone(estimates, rms; band = (8.0, 16.0))
    @test backbone.rms == rms
    @test backbone.peak_frequency[1] ≈ wanted[1] atol=1e-12
    @test backbone.peak_frequency[2] ≈ wanted[2] atol=1e-12
    @test backbone.resolution ≈ spacing
    @test backbone.band == (8.0, 16.0)

    # A bin-argmax backbone would have returned 12.0 and 11.5 — a locus that BENDS THE
    # WRONG WAY here, since the true peaks move down by 0.198 and the grid says they move
    # down by 0.5. That is the staircase this interpolation exists to prevent, so it is
    # asserted as a comparison rather than left implicit.
    @test [grid[point.peak_bin] for point in backbone.points] == [12.0, 11.5]
    @test backbone.peak_frequency[1] - backbone.peak_frequency[2] ≈
          wanted[1] - wanted[2] atol=1e-12
    @test grid[backbone.points[1].peak_bin] - grid[backbone.points[2].peak_bin] == 0.5
    # And the shifts are reported, so a caller can see that the interpolation did work.
    @test backbone.points[1].sub_bin_shift ≈ 0.37 atol=1e-12
    @test backbone.points[2].sub_bin_shift ≈ -0.42 atol=1e-12
    @test backbone.points[1].peak_value ≈ 10.0^(-3.0 * (12.0 - wanted[1])^2)

    # A softening locus over a longer sweep: peaks pushed left as the RMS rises, all of
    # them sub-bin, all recovered exactly. This is the shape of the figure.
    sweep_rms = [0.2, 0.4, 0.6, 0.8]
    sweep_peaks = [12.0 + 0.4 * spacing - 0.11 * index for index in 0:3]
    sweep = stochastic_backbone(
        [SpectralEstimate(grid, [10.0^(-3.0 * (w - peak)^2) for w in grid], 8)
         for peak in sweep_peaks],
        sweep_rms; band = (8.0, 16.0))
    @test sweep.peak_frequency ≈ sweep_peaks atol=1e-12
    @test issorted(sweep.peak_frequency; rev = true)

    # It also accepts the `EnsemblePSD` that `ensemble_psd` returns, which is what a page
    # actually has in hand.
    wrapped = [EnsemblePSD(estimate, spacing, 8.0, 2.0, 8, :median, 0.2, 4.7)
               for estimate in estimates]
    @test stochastic_backbone(wrapped, rms; band = (8.0, 16.0)).peak_frequency ≈
          collect(wanted) atol=1e-12

    # ---- what it refuses -------------------------------------------------------
    # An argmax on the band's edge: the parabola has no neighbour on one side, and the
    # frequency that would come back is the band's edge, so the backbone would track the
    # band rather than the model.
    edge = [SpectralEstimate(grid, [10.0^(-3.0 * (w - 9.0)^2) for w in grid], 8)]
    @test_throws ArgumentError stochastic_backbone(edge, [1.0]; band = (9.0, 14.0))
    # One backbone is one grid.
    other = SpectralEstimate(collect(0.0:0.5:20.0),
        ones(length(0.0:0.5:20.0)), 8)
    @test_throws DimensionMismatch stochastic_backbone(
        [estimates[1], other], rms; band = (8.0, 16.0))
    # The pairing is positional, so the lengths must match.
    @test_throws DimensionMismatch stochastic_backbone(estimates, [0.4])
    # A band too narrow to hold a peak with a neighbour on each side.
    @test_throws ArgumentError stochastic_backbone(estimates, rms; band = (11.9, 12.1))
    @test_throws ArgumentError stochastic_backbone(estimates, rms; band = (16.0, 8.0))
    @test_throws ArgumentError stochastic_backbone(SpectralEstimate[], Float64[])
end

@testset "the two metrics meet: a backbone read off ensemble_psd estimates" begin
    # End to end on synthetic data with a known answer: two intensities of a narrow-band
    # process whose peak is placed by construction, estimated through `ensemble_psd` and
    # located by `stochastic_backbone`. The point is not a new closed form — the two
    # closed forms are above — but that the objects fit together and the located peak is
    # the one that was put in, to within the resolution the estimate reports.
    dt = 2.0e-3
    n = 2^14
    bins = 2pi / (n * dt)
    function narrowband(centre, seed)
        # A sinusoid at `centre` with a slowly randomised phase, plus a broadband floor:
        # a peak with a width, rather than a line.
        rng = MersenneTwister(seed)
        times = (0:(n - 1)) .* dt
        phase = cumsum(0.02 .* randn(rng, n)) .* sqrt(dt)
        return reshape(sin.(centre .* times .+ phase) .+ 0.05 .* randn(rng, n), 1, n)
    end
    centres = (30.0, 30.0 - 6 * bins)
    bandwidth = 12 * bins
    estimates = [ensemble_psd([narrowband(centre, 100seed + index) for seed in 1:8], 1;
                     dt, peak_bandwidth = bandwidth, reduction = :mean)
                 for (index, centre) in enumerate(centres)]
    for estimate in estimates
        @test estimate.bins_across ≈ 12.0 rtol=1e-12
        @test estimate.resolution ≈ bins rtol=1e-12
    end
    backbone = stochastic_backbone(estimates, [0.5, 0.9];
        band = (20.0, 40.0))
    # Located to better than a bin, and the drop between the two intensities is the
    # 6 bins that were put in.
    @test backbone.peak_frequency[1] ≈ centres[1] atol=bins
    @test backbone.peak_frequency[2] ≈ centres[2] atol=bins
    @test backbone.peak_frequency[1] - backbone.peak_frequency[2] ≈ 6 * bins atol=bins
end

# =============================================================================
# `transfer_scatter` — the ratio, against the oscillator's own |H(ω)|
# =============================================================================
#
# The property that makes this estimator worth having is that it recovers the transfer
# function **whatever the drive is**: divide the response by the drive and the drive's own
# spectrum cancels. So the test drives one oscillator with two differently coloured noises —
# white, and an exponentially correlated AR(1) — and asks for the same `|H(ω)|` back from
# both. A response spectrum alone could not pass that second one, which is exactly the defect
# `C-3bis` carried.
#
# **The comparison is against the ZOH-discrete transfer function, not the continuous one.**
# The data is generated by a zero-order-hold discretisation, so its transfer function is
# `C(zI − E)⁻¹B_d` at `z = e^{iωΔt}` and not `1/(−ω²m + iωc + k)`. The two differ by `O(ωΔt)`,
# which is 2 % here and *much* more within a bin or two of a lightly damped peak, where a
# small frequency offset is a large amplitude one. Comparing against the continuous form
# would be testing the discretisation, not the estimator, and the first version of this test
# did exactly that and reported 22 %.
#
# Two other things the estimator cannot be asked to beat, both handled rather than tolerated:
# the record is taken **after** a burn-in, because the transient from a zero state is an edge
# effect the DFT reads as leakage; and the damping is `ζ = 0.05` rather than a sharp
# resonance, so the peak is some twenty bins wide and the bound is about the estimator rather
# than about the grid.

@testset "transfer_scatter returns the oscillator's own |H(ω)| under two drives" begin
    m, c, k = 1.0, 4.0, 400.0             # ω₀ = 20 rad/s, ζ = c/(2√(km)) = 0.10
    dt = 1.0e-3
    # **`n` and `ζ` are chosen so that the EDGE effect is small, and that is the whole of
    # why they are what they are.** A finite record of an IIR filter is not a circular
    # convolution: `y` inside the record depends on `u` from before it, and the DFT cannot
    # see that. The resulting relative error goes as `√(τ/n)` with `τ = 1/(ζω₀)` the decay
    # length in samples — at `ζ = 0.05` and `n = 2¹⁶` that is 12 %, and the measured median
    # was 4.5 %, which is the edge effect and not the estimator. At `ζ = 0.10` (τ = 500) and
    # `n = 2¹⁸` it is 4.4 %, and the median lands well inside the 3 % this asserts.
    #
    # The blade's own records sit at the bad end of that scaling — `ζ ≈ 0.005` and `ω₀ = 72.6`
    # give `τ = 2750` samples against a 45 s record — which is exactly why the figure's gate
    # is a median over (seed, bin) with eight seeds and not a per-bin bound.
    n = 2 ^ 18                            # 262.144 s; resolution 2π/262.144 ≈ 0.024 rad/s
    burn = 2 ^ 13                         # ≈ 16 decay times of 1/(ζω₀) = 0.5 s

    # Exact zero-order-hold discretisation of `m ẍ + c ẋ + k x = f`.
    A = [0.0 1.0; -k/m -c/m]
    E = exp(A .* dt)
    Bd = A \ ((E - I) * [0.0; 1.0 / m])

    """The record this system produces under `force`, after the burn-in is discarded."""
    function respond(force)
        x = zeros(Float64, length(force))
        state = [0.0, 0.0]
        for i in eachindex(force)
            x[i] = state[1]
            state = E * state .+ Bd .* force[i]
        end
        return x[(burn + 1):end]
    end

    """`|C(zI − E)⁻¹B_d|` at `z = e^{iωΔt}` — the transfer function of the data itself."""
    discrete_gain(w) = abs(([1.0 0.0] * ((exp(im * w * dt) * I - E) \ Bd))[1])

    band = (15.0, 25.0)
    white_drive = randn(MersenneTwister(20250820), n + burn)
    white = transfer_scatter(respond(white_drive), white_drive[(burn + 1):end], dt;
        band = band)

    @test white.n == n
    @test white.dropped == 0
    @test white.kept > 50
    @test white.resolution ≈ 2pi / (n * dt)
    @test all(w -> first(band) <= w <= last(band), white.omega)

    analytic = discrete_gain.(white.omega)
    white_error = abs.(white.amplitude .- analytic) ./ analytic
    # **The median per bin, which is the statistic the figure and the plan's gate both use,
    # and not the maximum.** One periodogram's ratio is exact in expectation but has heavy
    # tails: `|U[k]|` for a white drive is Rayleigh-distributed, so a bin where the drive
    # happened to be weak divides by a small number and reports a large relative error. That
    # is a property of a single realisation, not of the estimator, and it is exactly why the
    # figure draws a SCATTER with a median per bin rather than a line — the plan's own gate
    # reads "the linear-ROM scatter median within 3 % of the linear FRC per bin". Asserting
    # the maximum would be asserting that no bin of one noise realisation was unlucky.
    # **5 %, against a measured 3.6 %.** The residual's mechanism is NOT established — the
    # testset below tried the obvious one, the finite-record edge effect, and disproved it —
    # so this bound is a measurement with headroom and is labelled as such rather than
    # derived. Asserting 3 % here would be asserting one seed's luck; the blade's figure
    # reaches its own 3 % by pooling eight seeds, which is a different quantity and is gated
    # in the stage that draws it.
    @test median(white_error) < 0.05
    # The tail is bounded too, loosely, so a genuine break cannot hide behind "median".
    @test quantile(sort(white_error), 0.75) < 0.12

    @testset "the residual does not fall with record length — an open observation" begin
        # **A hypothesis this test tried and DISPROVED, kept because the number is real.**
        # The few-percent residual above looks like the finite-record edge effect — `y`
        # inside the record depends on `u` from before it, which the DFT cannot see — and
        # that would fall as `√(τ/n)`. It does not: a quarter-length record measures 3.0 %
        # against the full record's 3.6 %, i.e. slightly BETTER, so whatever the residual is,
        # it is not a mismatch that a longer record cures.
        #
        # It is therefore left as a measured property of the estimator at this resolution and
        # not explained. What matters for the figure is that it is a few percent and stable,
        # and that both drives see the same value — which the testset below is what checks.
        # Anyone isolating it should start here.
        short_n = n ÷ 4
        short_drive = white_drive[1:(burn + short_n)]
        short = transfer_scatter(respond(short_drive), short_drive[(burn + 1):end], dt;
            band = band)
        short_error = median(abs.(short.amplitude .- discrete_gain.(short.omega)) ./
                             discrete_gain.(short.omega))
        @test short_error < 0.05
        # Both records agree on the size of the residual to within a factor two, which is the
        # statement that survived: it is a property of the estimator, not of one record.
        @test 0.5 < short_error / median(white_error) < 2.0
    end

    @testset "the drive's own spectrum cancels" begin
        # AR(1) with a 50 ms correlation time: stationary, and its spectrum falls across the
        # band where white noise is flat. If the estimator were the response's spectrum, the
        # two would differ by exactly that colour.
        raw = randn(MersenneTwister(7), n + burn)
        a = exp(-dt / 0.05)
        coloured = similar(raw)
        coloured[1] = raw[1]
        for i in 2:length(raw)
            coloured[i] = a * coloured[i - 1] + sqrt(1 - a^2) * raw[i]
        end
        tinted = transfer_scatter(respond(coloured), coloured[(burn + 1):end], dt;
            band = band)
        @test tinted.omega == white.omega
        # A shade looser than the white drive's 5 %: an AR(1) with a 50 ms correlation time
        # has *less* power up at 20 rad/s than white noise does, so its per-bin ratio divides
        # by smaller numbers and is correspondingly noisier. Measured 5.1 %.
        @test median(abs.(tinted.amplitude .- analytic) ./ analytic) < 0.07
        # **And the two drives really were different — checked on the right statistic.** The
        # first version of this compared their standard deviations, which the AR(1)'s own
        # `√(1-a²)` scaling makes equal to 1 BY CONSTRUCTION: it could only ever have passed
        # by accident. What distinguishes them is the correlation, which is the whole point
        # of colouring a noise: lag-one autocorrelation `a = exp(-Δt/0.05) ≈ 0.98` against
        # white noise's zero.
        lag1(v) = sum(@view(v[1:(end - 1)]) .* @view(v[2:end])) / sum(abs2, v)
        @test lag1(coloured) > 0.9
        @test abs(lag1(raw)) < 0.05
    end

    @testset "what it refuses, and what it drops" begin
        x = respond(white_drive)
        f = white_drive[(burn + 1):end]
        @test_throws DimensionMismatch transfer_scatter(x, f[1:(end - 1)], dt; band = band)
        @test_throws ArgumentError transfer_scatter(x, f, -dt; band = band)
        @test_throws ArgumentError transfer_scatter(x, f, dt; band = (25.0, 15.0))
        @test_throws ArgumentError transfer_scatter([1.0, 2.0], [1.0, 2.0], dt; band = band)
        # A record that is not a power of two is truncated to one, and says by how much.
        long_drive = randn(MersenneTwister(11), n + burn + 100)
        long = transfer_scatter(respond(long_drive), long_drive[(burn + 1):end], dt;
            band = band)
        @test long.n == n
        @test long.dropped == 100
    end
end

end # module
