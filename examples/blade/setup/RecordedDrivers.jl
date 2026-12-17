"""
Module `RecordedDrivers` — recorded (and declared-synthetic) driver signals for the FEM beam and blade.
Loaders, the IEC 61400-1 extreme operating gust, the time scaling and the
letter normalisation; no FEM, no MORFE: every function works on plain `(t, x)` arrays.

| function | returns |
|:--|:--|
| `load_borealis(path)` | `(t, a)` [s, m/s²] of a Borealis `AccGM*.txt` (two columns, t and a in g) |
| `load_at2(path)` | `(t, a)` of a PEER NGA `.AT2` file (4 header lines, NPTS and DT in line 4, a in g) |
| `load_knet(path)` | `(t, a)` of a K-NET / KiK-net ASCII file (17 header lines, counts × scale factor in gal, mean removed) |
| `load_wind(path)` | `(; t, u, ubar)` streamwise wind [m/s], linear trend over the record removed (`u = ubar + fluctuation`) |
| `synthesise_kaimal(TI, ū, fs, T; seed)` | `(; t, u, ubar)` IEC Kaimal turbulence (random phases); `write_wind` marks the file SYNTHETIC |
| `iec_eog(t; Vhub, class)` | the extreme operating gust V(t) (duration 10.5 s from t = 0) |
| `time_scale(t, x, κ)` | `(t ./ κ, x)`: the record on the model's time axis; κ = model frequency ÷ record frequency |
| `kappa_resonant(t, x, ω₁, ratio)` | κ putting the record's Welch-PSD peak at `ratio · ω₁` (rad/s), and the peak [Hz] |
| `strong_motion_window(t, a; lo, hi)` | `(t_lo, t_hi)` of the Arias intensity between `lo` and `hi` of its total |
| `as_letter(t, x)` | `(; t, b, scale, increments, integrals)`: max abs b = 1, Δb and ∫b dt per step (trapezoid, exact for PL) |
| `resample_linear(t, x, tq)` | the piecewise-linear interpolant of `(t, x)` at `tq` |
| `welch_psd(x, fs)`, `psd_peak`, `psd_slope`, `pvariation` | the roughness diagnostics |

Conventions. Time in seconds, acceleration in m/s² (1 g = 9.81 m/s², the order's value), wind in m/s. A record is read
piecewise linear between its samples (the FOM's increments and the rows' drivers read the same interpolant).
"""
module RecordedDrivers

using Statistics: mean
using Random: MersenneTwister, rand
using FFTW: fft, ifft, rfft
using LinearAlgebra: dot

export GRAV, load_borealis, load_at2, load_knet, load_wind, synthesise_kaimal, write_wind,
       iec_eog, time_scale,
       kappa_resonant, kappa_quasistatic, strong_motion_window, arias, as_letter,
       resample_linear, welch_psd, psd_peak,
       psd_slope, pvariation, record_summary

"""1 g in m/s²."""
const GRAV = 9.81

# ═════════════════════════════════════════════════════════════════════════════
# loaders
# ═════════════════════════════════════════════════════════════════════════════

function _numbers(line)
    [parse(Float64, s) for s in split(strip(replace(line, ',' => ' '))) if !isempty(s)]
end
function _isnumeric_line(line)
    s = split(strip(replace(line, ',' => ' ')))
    return !isempty(s) && all(x -> tryparse(Float64, x) !== nothing, s)
end
_uniform_dt(t) = (t[end] - t[1]) / (length(t) - 1)

"""
    load_borealis(path) -> (t, a)

A Borealis `AccGM*.txt` record (Zhong & Christopoulos): two whitespace columns, time [s] and acceleration [g]. Returns the
acceleration in m/s². Errors if the time column is not uniform to 1e-6 relative.
"""
function load_borealis(path::AbstractString)
    rows = [_numbers(l) for l in eachline(path) if _isnumeric_line(l)]
    t = [r[1] for r in rows]
    a = [r[2] for r in rows] .* GRAV
    dt = _uniform_dt(t)
    maximum(abs, diff(t) .- dt) <= 1e-6 * dt + 1e-9 ||
        error("load_borealis: non-uniform time column in $path")
    return t .- t[1], a
end

"""
    load_at2(path) -> (t, a)

A PEER NGA `.AT2` file: three free header lines, the fourth carrying NPTS and DT (either `NPTS= 4000, DT= .0050 SEC` or the
old `4000  .0050  NPTS, DT`), then the acceleration in g, several values per line. Returns m/s².
"""
function load_at2(path::AbstractString)
    lines = readlines(path)
    length(lines) >= 5 || error("load_at2: $path is too short")
    h = uppercase(lines[4])
    mn = match(r"NPTS\s*=\s*(\d+)", h)
    md = match(r"DT\s*=\s*([0-9.Ee+\-]+)", h)
    if mn === nothing || md === nothing
        v = _numbers(replace(h, r"[A-Z,]" => " "))
        length(v) >= 2 ||
            error("load_at2: cannot read NPTS, DT from line 4 of $path: '$(lines[4])'")
        npts = round(Int, v[1])
        dt = v[2]
    else
        npts = parse(Int, mn.captures[1])
        dt = parse(Float64, md.captures[1])
    end
    vals = Float64[]
    for l in lines[5:end]
        isempty(strip(l)) && continue
        append!(vals, _numbers(l))
    end
    length(vals) >= npts ||
        error("load_at2: $path has $(length(vals)) values for NPTS = $npts")
    a = vals[1:npts] .* GRAV
    return collect(0:(npts - 1)) .* dt, a
end

"""
    load_knet(path) -> (t, a)

A K-NET / KiK-net ASCII file: 17 header lines (`Sampling Freq(Hz)`, `Scale Factor  <num>(gal)/<den>` among them), then
integer counts, several per line. a = counts × num/den [gal], the mean removed (K-NET's convention), → m/s² (× 0.01).
"""
function load_knet(path::AbstractString)
    lines = readlines(path)
    length(lines) > 17 || error("load_knet: $path is too short")
    hdr = lines[1:17]
    fs = nothing
    sc = nothing
    for l in hdr
        if startswith(l, "Sampling Freq")
            m = match(r"([0-9.]+)\s*Hz", l)
            m === nothing || (fs = parse(Float64, m.captures[1]))
        elseif startswith(l, "Scale Factor")
            m = match(r"([0-9.Ee+\-]+)\s*\(gal\)\s*/\s*([0-9.Ee+\-]+)", l)
            m === nothing ||
                (sc = parse(Float64, m.captures[1]) / parse(Float64, m.captures[2]))
        end
    end
    fs === nothing && error("load_knet: no 'Sampling Freq' line in the header of $path")
    sc === nothing && error("load_knet: no 'Scale Factor' line in the header of $path")
    vals = Float64[]
    for l in lines[18:end]
        isempty(strip(l)) && continue
        append!(vals, _numbers(l))
    end
    a = vals .* sc
    a .-= mean(a)
    return collect(0:(length(a) - 1)) ./ fs, a .* 0.01
end

"""
    load_wind(path; column = nothing) -> (; t, u, ubar, raw_mean)

A sonic-anemometer series: comment lines (`#`, `%`) and one optional header row are skipped; the first numeric column is
time [s], the streamwise component is `column` (1-based among all columns; default: the second, or the one whose header
contains `u`/`streamwise`/`ws`). The linear trend over the whole record is removed and the mean ū kept:
`u = ū + (u_raw − trend)`.
"""
function load_wind(path::AbstractString; column::Union{Nothing, Integer} = nothing)
    header = String[]
    rows = Vector{Float64}[]
    for l in eachline(path)
        s = strip(l)
        (isempty(s) || startswith(s, "#") || startswith(s, "%")) && continue
        if _isnumeric_line(s)
            push!(rows, _numbers(s))
        elseif isempty(rows) && isempty(header)
            header = [lowercase(strip(x)) for x in split(replace(s, ',' => ' '))]
        end
    end
    isempty(rows) && error("load_wind: no numeric rows in $path")
    col = column
    if col === nothing
        col = 2
        for (i, h) in enumerate(header)
            (h == "u" || occursin("streamwise", h) || h == "ws" || startswith(h, "u_") ||
             startswith(h, "u[")) && (col = i; break)
        end
    end
    t = [r[1] for r in rows]
    u = [r[col] for r in rows]
    t .-= t[1]
    raw_mean = mean(u)
    A = hcat(ones(length(t)), t)
    c = A \ u
    ubar = raw_mean
    return (; t, u = ubar .+ (u .- A * c), ubar, raw_mean)
end

"""
    synthesise_kaimal(TI, ū, fs, T; seed, L = 340.2) -> (; t, u, ubar, sigma, L)

Streamwise turbulence with the IEC 61400-1 Kaimal spectrum `S(f) = 4σ²(L/ū) / (1 + 6fL/ū)^(5/3)`, σ = TI·ū, integral
length L = 8.1 Λ₁ (Λ₁ = 42 m, hub above 60 m), random phases (fixed seed), `fs` Hz, `T` s; the mean ū added. The
standard deviation is the spectrum's on the frequency grid (not rescaled).
"""
function synthesise_kaimal(
        TI::Real, ubar::Real, fs::Real, T::Real; seed::Integer, L::Real = 340.2)
    n = round(Int, T * fs)
    n += isodd(n)
    σ = TI * ubar
    df = fs / n
    f = collect(0:(n ÷ 2)) .* df
    S = @. 4σ^2 * (L / ubar) / (1 + 6f * L / ubar)^(5 / 3)
    S[1] = 0.0
    rng = MersenneTwister(seed)
    φ = 2π .* rand(rng, length(f))
    amp = sqrt.(S .* df ./ 2) .* n                                   # one-sided S → two-sided |X_k| for ifft
    X = zeros(ComplexF64, n)
    X[1:length(f)] .= amp .* cis.(φ)
    X[n ÷ 2 + 1] = real(X[n ÷ 2 + 1])
    for k in 2:(n ÷ 2)
        X[n - k + 2] = conj(X[k])
    end
    u = real.(ifft(X))
    t = collect(0:(n - 1)) ./ fs
    return (; t, u = ubar .+ u, ubar, sigma = sqrt(mean(abs2, u)), L)
end

"""write_wind(path, w; header) — a two-column file `t u`; every header line starts with `#` and the first says SYNTHETIC
when `synthetic = true`."""
function write_wind(path::AbstractString, w; synthetic::Bool,
        header::AbstractVector{<:AbstractString} = String[])
    open(path, "w") do io
        synthetic &&
            println(io, "# SYNTHETIC — not a measured record: IEC 61400-1 Kaimal spectrum, random phases")
        for h in header
            println(io, "# ", h)
        end
        println(io, "# t [s]   u [m/s] (streamwise)")
        for (a, b) in zip(w.t, w.u)
            println(io, a, " ", b)
        end
    end
    return path
end

"""
    iec_eog(t; Vhub, class = :IA, D = 126.0, zhub = 90.0, T = 10.5) -> V

The IEC 61400-1 (ed. 3, §6.3.2.2) extreme operating gust at hub height:
`V = Vhub − 0.37 V_gust sin(3πt/T)(1 − cos(2πt/T))` for 0 ≤ t ≤ T, Vhub elsewhere, with
`V_gust = min(1.35 (V_e1 − Vhub), 3.3 σ₁ / (1 + 0.1 D/Λ₁))`, σ₁ = I_ref (0.75 Vhub + 5.6), V_e1 = 0.8 · 1.4 V_ref,
Λ₁ = 0.7 zhub (zhub ≤ 60 m) or 42 m. Class I/II/III → V_ref 50/42.5/37.5 m/s; A/B/C → I_ref 0.16/0.14/0.12.
D (rotor diameter) is a declared value (NREL 5 MW: 126 m), not data.
"""
function iec_eog(t::AbstractVector; Vhub::Real, class::Symbol = :IA,
        D::Real = 126.0, zhub::Real = 90.0, T::Real = 10.5)
    c = uppercase(string(class))
    Vref = Dict("I" => 50.0, "II" => 42.5, "III" => 37.5)[c[1:(end - 1)]]
    Iref = Dict('A' => 0.16, 'B' => 0.14, 'C' => 0.12)[c[end]]
    σ1 = Iref * (0.75Vhub + 5.6)
    Λ1 = zhub <= 60 ? 0.7zhub : 42.0
    Ve1 = 0.8 * 1.4Vref
    Vg = min(1.35 * (Ve1 - Vhub), 3.3σ1 / (1 + 0.1D / Λ1))
    return [0 <= τ <= T ? Vhub - 0.37Vg * sin(3π * τ / T) * (1 - cos(2π * τ / T)) :
            Float64(Vhub) for τ in t]
end

# ═════════════════════════════════════════════════════════════════════════════
# time scaling, windows, letters
# ═════════════════════════════════════════════════════════════════════════════

"""`time_scale(t, x, κ)` → `(t ./ κ, x)`: the record on the model's time axis. κ is model frequency ÷ record frequency
(κ > 1 compresses the record, κ < 1 stretches it); κ = 1 is the record's own time."""
time_scale(t::AbstractVector, x::AbstractVector, κ::Real) = (t ./ κ, copy(x))

"""`resample_linear(t, x, tq)` — the piecewise-linear interpolant of (t, x) at tq (t increasing, uniform or not; constant
extrapolation)."""
function resample_linear(t::AbstractVector, x::AbstractVector, tq::AbstractVector)
    out = similar(tq, Float64)
    n = length(t)
    for (i, τ) in enumerate(tq)
        if τ <= t[1]
            out[i] = x[1]
        elseif τ >= t[n]
            out[i] = x[n]
        else
            k = searchsortedlast(t, τ)
            θ = (τ - t[k]) / (t[k + 1] - t[k])
            out[i] = x[k] + θ * (x[k + 1] - x[k])
        end
    end
    return out
end

"""`arias(t, a)` → the normalised Arias intensity I(t)/I(T) (I ∝ ∫a² dt, trapezoid) on t."""
function arias(t::AbstractVector, a::AbstractVector)
    I = zeros(length(t))
    for k in 2:length(t)
        I[k] = I[k - 1] + (t[k] - t[k - 1]) * (a[k - 1]^2 + a[k]^2) / 2
    end
    return I ./ I[end]
end

"""`strong_motion_window(t, a; lo = 0.05, hi = 0.75)` → `(t_lo, t_hi)`: the first instants where the normalised Arias
intensity reaches `lo` and `hi`."""
function strong_motion_window(t::AbstractVector, a::AbstractVector; lo::Real = 0.05, hi::Real = 0.75)
    I = arias(t, a)
    return t[findfirst(>=(lo), I)], t[findfirst(>=(hi), I)]
end

"""
    welch_psd(x, fs; nseg = 8, overlap = 0.5) -> (f, P)

One-sided Welch PSD (Hann window, mean of each segment removed, density scaling: ∫P df = variance), `nseg` segments of
equal length with `overlap`.
"""
function welch_psd(x::AbstractVector, fs::Real; nseg::Integer = 8, overlap::Real = 0.5)
    n = length(x)
    m = floor(Int, n / (1 + (nseg - 1) * (1 - overlap)))
    m -= isodd(m)
    step = max(1, floor(Int, m * (1 - overlap)))
    w = [0.5 - 0.5cos(2π * (j - 1) / m) for j in 1:m]
    U = sum(abs2, w)
    P = zeros(m ÷ 2 + 1)
    cnt = 0
    s = 1
    while s + m - 1 <= n
        seg = x[s:(s + m - 1)]
        seg = (seg .- mean(seg)) .* w
        X = rfft(seg)
        P .+= abs2.(X)
        cnt += 1
        s += step
    end
    P ./= cnt * fs * U
    P[2:(end - 1)] .*= 2
    return collect(0:(m ÷ 2)) .* (fs / m), P
end

"""`psd_peak(f, P; premultiplied = false, fmin = 0)` → the frequency [Hz] of the largest P (or f·P) above fmin (DC excluded)."""
function psd_peak(f, P; premultiplied::Bool = false, fmin::Real = 0.0)
    v = premultiplied ? f .* P : copy(P)
    v[1] = -Inf
    for i in eachindex(f)
        f[i] < fmin && (v[i] = -Inf)
    end
    return f[argmax(v)]
end

"""
    kappa_resonant(t, x, ω₁, ratio; premultiplied = false, nseg = 8) -> (; kappa, f_peak)

κ such that the Welch-PSD peak f_peak [Hz] of the record lands at `ratio · ω₁` [rad/s] on the model's axis:
κ = ratio · ω₁ / (2π f_peak). `premultiplied = true` takes the peak of f·P (the energetic band of a red spectrum, wind).
"""
function kappa_resonant(t::AbstractVector, x::AbstractVector, ω₁::Real, ratio::Real;
        premultiplied::Bool = false, nseg::Integer = 8)
    fs = 1 / ((t[end] - t[1]) / (length(t) - 1))
    f, P = welch_psd(x, fs; nseg)
    fp = psd_peak(f, P; premultiplied)
    return (; kappa = ratio * ω₁ / (2π * fp), f_peak = fp)
end

"""`kappa_quasistatic(record_seconds, window_seconds)` → κ_qs = record_seconds / window_seconds: `record_seconds` of the
record fill the model's `window_seconds` (the quasi-static reading of a slow record)."""
function kappa_quasistatic(record_seconds::Real, window_seconds::Real)
    record_seconds / window_seconds
end

"""
    as_letter(t, x; normalise = :max) -> (; t, b, scale, increments, integrals)

The letter of a record: `b = x / max|x|` (`normalise = :max`; `:none` keeps x), its increments Δb_k and the per-step
integrals ∫b dt (trapezoid — exact for the piecewise-linear reading the FOM and the rows use; a BV letter's dB = b dt).
"""
function as_letter(t::AbstractVector, x::AbstractVector; normalise::Symbol = :max)
    scale = normalise === :max ? maximum(abs, x) : 1.0
    scale > 0 || error("as_letter: the signal is identically zero")
    b = x ./ scale
    dt = diff(t)
    return (; t = collect(t), b, scale, increments = diff(b),
        integrals = dt .* (b[1:(end - 1)] .+ b[2:end]) ./ 2)
end

# ═════════════════════════════════════════════════════════════════════════════
# roughness
# ═════════════════════════════════════════════════════════════════════════════

"""`pvariation(x, p)` → Σ_k |x_{k+1} − x_k|^p over the sample grid (the grid estimate of the p-variation; p = 1: the total
variation of the piecewise-linear path, exact; p = 2: the discrete quadratic variation, → 0 under refinement for a BV path,
→ σ²T for a Brownian path)."""
pvariation(x::AbstractVector, p::Real) = sum(abs.(diff(x)) .^ p)

"""`psd_slope(f, P; band)` → the least-squares slope of log P against log f over `band = (f_lo, f_hi)` [Hz]."""
function psd_slope(f, P; band)
    idx = [i for i in eachindex(f) if band[1] <= f[i] <= band[2] && P[i] > 0]
    length(idx) >= 3 || return NaN
    lx = log.(f[idx])
    ly = log.(P[idx])
    A = hcat(ones(length(idx)), lx)
    return (A \ ly)[2]
end

"""`record_summary(t, x)` → (; dt, duration, peak) of a record (peak = max |x|)."""
function record_summary(t, x)
    (; dt = (t[end] - t[1]) / (length(t) - 1),
        duration = t[end] - t[1], peak = maximum(abs, x))
end

end # module
