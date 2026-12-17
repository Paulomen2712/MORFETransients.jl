# The one estimator (Welch, periodic Hann, half overlap, segment mean removed, zero padding), its exact expectation for a line
# spectrum, the band error and the sampling floor. Units: densities per unit of ANGULAR frequency, one-sided.

"""
    periodic_hann(n) -> Vector{Float64}

The periodic Hann window `0.5 − 0.5 cos(2πk/n)`, `k = 0 … n−1` (scipy's `get_window("hann", n)`).
"""
periodic_hann(n::Integer) = [0.5 - 0.5 * cospi(2k / n) for k in 0:(n - 1)]

"""
    welch_density(y, dt, nseg; pad = 4) -> (ω, S)

One-sided Welch spectral density of the record `y` (a vector, or a matrix with one record per ROW), sampled at `dt`: periodic Hann
segments of `nseg` samples, half overlap, each segment's mean removed, zero-padded to `pad·nseg`. `ω` in radians per unit time,
`S` in units² per (radian per unit time); a matrix gives one row of `S` per record. This is `scipy.signal.welch` (density scaling)
divided by 2π on the angular axis.
"""
function welch_density(y::AbstractMatrix{<:Real}, dt::Real, nseg::Integer; pad::Integer = 4)
    nfft = pad * nseg
    win = periodic_hann(nseg)
    scale = 1 / ((1 / dt) * sum(abs2, win))
    step = nseg ÷ 2
    nrec = size(y, 2)
    starts = 1:step:(nrec - nseg + 1)
    isempty(starts) &&
        throw(ArgumentError("welch_density: record shorter than one segment"))
    nk = nfft ÷ 2 + 1
    S = zeros(size(y, 1), nk)
    for r in axes(y, 1), s in starts

        seg = @view y[r, s:(s + nseg - 1)]
        μ = sum(seg) / nseg
        X = rdft((seg .- μ) .* win, nfft)
        for k in 1:nk
            S[r, k] += abs2(X[k])
        end
    end
    S .*= scale / length(starts)
    S[:, 2:end] .*= 2
    iseven(nfft) && (S[:, end] ./= 2)
    ω = [2π * k / (nfft * dt) for k in 0:(nk - 1)]
    return ω, S ./ (2π)
end
function welch_density(y::AbstractVector{<:Real}, dt::Real, nseg::Integer; pad::Integer = 4)
    (r = welch_density(reshape(collect(y), 1, :), dt, nseg; pad = pad); (r[1], vec(r[2])))
end

"""
    expected_welch(ω_lines, masses, dt, nseg; pad = 4) -> Vector{Float64}

The exact mean of [`welch_density`](@ref) for a stationary process whose one-sided spectrum is the line masses `masses` (units²)
at `ω_lines` (the line at ω = 0 is a centred mass): autocovariance on the segment's lags, the window's lag product folded onto the
padded transform, and the correction for each segment's own mean removed. A closed form spectrum and a sampled one are compared
through the same estimator this way, window leakage and demeaning included on both sides.
"""
function expected_welch(ω_lines::AbstractVector{<:Real}, masses::AbstractVector{<:Real},
        dt::Real, nseg::Integer; pad::Integer = 4)
    n = nseg
    nfft = pad * nseg
    cov = [sum(masses[i] * cos(ω_lines[i] * τ * dt) for i in eachindex(masses))
           for τ in 0:(n - 1)]
    win = periodic_hann(n)
    scov = vcat(reverse(cov[2:end]), cov)                              # lags −(n−1) … (n−1)
    wcorr = convolve(win, reverse(win))
    lagprod = wcorr .* scov
    cfft = zeros(nfft)
    for (i, ℓ) in enumerate((1 - n):(n - 1))
        cfft[mod(ℓ, nfft) + 1] += lagprod[i]
    end
    raw = real.(rdft(cfft, nfft))
    cs = cumsum(vcat(0.0, scov))
    cm = [(cs[i + n] - cs[i]) / n for i in 1:n]                          # numpy fftconvolve(scov, ones(n), 'valid') / n
    wf = rdft(win, nfft)
    corr = -2 .* real.(conj.(wf) .* rdft(win .* cm, nfft)) .+ abs2.(wf) .* (sum(cm) / n)
    p = (raw .+ corr) .* dt ./ (2π * sum(abs2, win))
    p[2:end] .*= 2
    iseven(nfft) && (p[end] /= 2)
    return p
end

"""
    band_error(S, Sref, ω, ω_hi; ω_lo = 0) -> Float64

The one metric: `∫|S − Sref| dω / ∫Sref dω` over `ω_lo < ω ≤ ω_hi` (on the estimator's grid).
"""
function band_error(S::AbstractVector, Sref::AbstractVector,
        ω::AbstractVector, ω_hi::Real; ω_lo::Real = 0)
    m = (ω .> ω_lo) .& (ω .<= ω_hi)
    return sum(abs.(S[m] .- Sref[m])) / sum(Sref[m])
end

"""
    sampling_floor(se, Sref, ω, ω_hi; ω_lo = 0) -> Float64

The reference's sampling floor in the same metric: `∫SE dω / ∫Sref dω` (one standard error of the path mean).
"""
function sampling_floor(se::AbstractVector, Sref::AbstractVector,
        ω::AbstractVector, ω_hi::Real; ω_lo::Real = 0)
    band_error(se .+ Sref, Sref, ω, ω_hi; ω_lo = ω_lo)
end
