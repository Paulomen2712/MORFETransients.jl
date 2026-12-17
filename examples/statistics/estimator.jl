# estimator.jl: the package's one spectral estimator against its exact expectation.
#
#     julia --project=examples examples/statistics/estimator.jl
#
# A stationary process with a line spectrum: three cosines at incommensurate frequencies, each with a random phase, so that
# line i carries the variance (one-sided line mass) m_i. `welch_density` estimates the one-sided spectral density from sampled
# records; `expected_welch` gives the exact mean of that estimate from the line masses alone, window leakage and the removal
# of each segment's mean included. The mean over the records and the exact mean meet within the sampling floor of the records,
# in the one metric `band_error`. The transforms the estimator rests on are checked against a direct sum.
# No data, no full model; a few seconds.

using MORFETransients.ResponseStatistics: dft, welch_density, expected_welch, band_error, sampling_floor
using Random: Xoshiro
using Printf: @printf

# the line spectrum: frequencies (radians per unit time) and line masses (units²)
const ω_lines = [1.0, 2.3 * sqrt(2), 4.1 * sqrt(3)]
const masses = [1.0, 0.3, 0.05]
const dt = 0.05          # sample step
const n = 2^13           # samples per record
const nseg = 256         # samples per Welch segment
const records = 20

rng = Xoshiro(2026)
t = (0:(n - 1)) .* dt
paths = [sum(sqrt(2 * m) .* cos.(w .* t .+ 2π * rand(rng)) for (w, m) in zip(ω_lines, masses)) for _ in 1:records]

ω, S = welch_density(reduce(vcat, permutedims.(paths)), dt, nseg)       # one row per record
mean_S = vec(sum(S; dims = 1)) ./ records
se = sqrt.(vec(sum(abs2, S .- mean_S'; dims = 1)) ./ (records - 1)) ./ sqrt(records)
E = expected_welch(ω_lines, masses, dt, nseg)

ω_hi = 10.0
@printf("Welch density of %d records of %d samples, segments of %d: band 0 < ω ≤ %.0f\n", records, n, nseg, ω_hi)
@printf("variance: sampled %.4f, lines %.4f\n", sum(sum(abs2, p .- sum(p) / n) / n for p in paths) / records,
        sum(masses))
@printf("band error of the mean against the exact mean %.1e, sampling floor %.1e\n",
        band_error(mean_S, E, ω, ω_hi), sampling_floor(se, E, ω, ω_hi))
for (w, m) in zip(ω_lines, masses)
    k = argmin(abs.(ω .- w))
    @printf("line at ω = %.3f: density at its bin, sampled %.4f, exact %.4f\n", w, mean_S[k], E[k])
end

# the transforms: a length that is not a power of two (Bluestein) and one that is (radix 2), against the direct sum
direct(x) = [sum(x[j + 1] * cispi(-2 * j * k / length(x)) for j in 0:(length(x) - 1)) for k in 0:(length(x) - 1)]
for len in (37, 64)
    x = randn(rng, len) .+ im .* randn(rng, len)
    @printf("dft of length %d against the direct sum: largest difference %.1e\n", len, maximum(abs.(dft(x) .- direct(x))))
end
