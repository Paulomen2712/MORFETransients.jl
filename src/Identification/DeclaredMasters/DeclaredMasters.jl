# DeclaredMasters.jl: the identification of Chapter 7 with the masters chosen by their share of the response. The linear part is
# identified on the low records, its pairs are ordered by their share of the response on the training records, the first m pairs
# below the acquisition's cutoff become the masters, and one joint refinement of every parameter follows ([`refine`](@ref)). The
# examples draw the records, store the identified models and read them back; these functions compute.

using Statistics: quantile

@doc raw"""
    identify_linear_start(training; pairs, direct = Int[], sampling = :midpoint, trim = nothing, low_quantile = 1 / 3,
        high_quantile = 2 / 3, real_words = 2, trim_lo = 0.1, trim_hi = 1.0, high_fraction = 2 / 3) -> NamedTuple

The linear start of Chapter 7: a linear part with `pairs` mode pairs identified on the low third of the training records by
their peak, its rates identified again on the high third, and the pairs ordered by their share of the response ([`split_test`](@ref) with
`share_by = :response`), on all training records and on the low third.

`training` are records `(; t, Y, path)` (sample times, readings, the input's increments); `direct` lists the sensors with a direct
term of the input rate (accelerations). With `trim = validation` (records) the low part is chosen by trimming the samples instead
of the records (Appendix C.3, Settings of the identification, for data without low records): the kept fraction is chosen on
`validation` ([`trim_fraction`](@ref)).

Returns `(; lo_fit, hi_fit, rows, order, order_lo, delays, trim_fraction)`: the two identified linear parts (the field names
are the code's), the split test's rows, the pairs
in decreasing share on the training records (`order`) and on the low part (`order_lo`), the number of delays and the kept
fraction (`NaN` without trimming).

`low_quantile = 1 / 3` and `high_quantile = 2 / 3`: the peak quantiles that bound the low and high records (the thirds of
Section 7.3 of the thesis); `real_words = 2`: the real words of the low linear part (Appendix C.3, the settings table); `trim_lo = 0.1`, `trim_hi = 1.0`: the range of kept fractions searched with `trim`; `high_fraction = 2 / 3`:
the trimmed high part's fraction.

```julia
start = identify_linear_start(training; pairs = 5)
```
"""
function identify_linear_start(training; pairs::Integer, direct = Int[],
        sampling::Symbol = :midpoint, trim = nothing, low_quantile::Real = 1 / 3,
        high_quantile::Real = 2 / 3, real_words::Integer = 2, trim_lo::Real = 0.1,
        trim_hi::Real = 1.0, high_fraction::Real = 2 / 3)
    S = sensor_weights(training)
    Trec = maximum(r.t[end] - r.t[1] for r in training)
    p = pairs
    if trim !== nothing
        q = _delays(:rule, p, training)
        trimmed = trim_fraction(training, trim; pairs = p, delays = q, lo = trim_lo,
            hi = trim_hi, sensor_weights = S, sampling,
            real_words, direct, bound = :reject)
        trimmed.fit === nothing && error("trimming: no kept fraction gives a linear start")
        lo_fit = trimmed.fit
        hi_keep = [.!k
                   for k in trim_samples(training; fraction = high_fraction, delays = q, sensor_weights = S)]
        hi_fit = identify_linear_part(
            training; pairs = p, rates = lo_fit.λ, real_rates = lo_fit.ρ,
            sensor_weights = S, sampling, direct, bound = :reject)
        sub = _subspace(training, 2p, q; keep = hi_keep)
        cand = filter(λ -> imag(λ) > 1e-9, sub.rates)
        hi_fit = merge(hi_fit,
            (;
                λ = isempty(cand) ? hi_fit.λ :
                    ComplexF64[cand[argmin(abs.(imag.(cand) .- imag(x)))] for x in lo_fit.λ]))
        low = training
        frac = trimmed.fraction
    else
        pk = [maximum(abs.(r.Y .* S)) for r in training]
        q13, q23 = quantile(pk, low_quantile), quantile(pk, high_quantile)
        low = [r for (r, pp) in zip(training, pk) if pp <= q13]
        high = [r for (r, pp) in zip(training, pk) if pp >= q23]
        q = _delays(:rule, p, low)
        lo_fit = identify_linear_part(low; pairs = p, delays = q, sensor_weights = S,
            sampling, real_words, direct, bound = :reject)
        hi_fit = identify_linear_part(high; pairs = p, rates = lo_fit.λ, real_rates = lo_fit.ρ,
            sensor_weights = S, sampling, direct, bound = :reject)
        frac = NaN
    end
    rows = split_test(
        lo_fit, hi_fit; T_rec = Trec, tol = 0.5, share = 0.01, fallback = :none,
        records = training, sensor_weights = S, share_by = :response)
    rows_lo = split_test(
        lo_fit, hi_fit; T_rec = Trec, tol = 0.5, share = 0.01, fallback = :none,
        records = low, sensor_weights = S, share_by = :response)
    order = sortperm([r.share_response for r in rows]; rev = true)
    order_lo = sortperm([r.share_response for r in rows_lo]; rev = true)
    return (; lo_fit, hi_fit, rows, order, order_lo, delays = q, trim_fraction = frac)
end

@doc raw"""
    masters_by_share(start, m; cutoff = Inf) -> Vector{Int} or nothing

The masters of Chapter 7: the first `m` pairs of the linear start ([`identify_linear_start`](@ref)) in decreasing share of the response,
among the pairs whose frequency ``|\operatorname{Im}\lambda|`` is below `cutoff`, the cutoff of the acquisition's low-pass filter
(a pair above it stays a linear term; `Inf`: no filter). `nothing` if fewer than `m` pairs lie below the cutoff.

```julia
masters = masters_by_share(start, 2; cutoff = 15 * 0.531772)
```
"""
function masters_by_share(start, m::Integer; cutoff::Real = Inf)
    offered = [q for q in start.order if abs(imag(start.lo_fit.λ[q])) < cutoff]
    m > length(offered) && return nothing
    return offered[1:m]
end

@doc raw"""
    start_with_masters(start, masters, h; direct = Int[], sampling = :midpoint, gauge = 1, substeps = 4) -> (; model, groups, parameters)

The model the joint refinement starts from: the linear start's low linear part (`lo_fit`) with the pairs `masters` as masters, its gauge row the
first sensor, four substeps per record step `h`. `groups` are the parameters the refinement frees (with the direct term when
`direct` is not empty) and `parameters` their number. `gauge = 1`: the sensor of the gauge row (the first sensor, Appendix C.3); `substeps = 4`: the substeps per record step
(Runge–Kutta of order four with 4 steps per sample, the settings table of Appendix C.3).

```julia
s = start_with_masters(start, masters, h); model, info = refine(s.model, s.groups, training, sensor_weights(training); maxfev = 60 * s.parameters)
```
"""
function start_with_masters(
        start, masters, h::Real; direct = Int[], sampling::Symbol = :midpoint,
        gauge::Integer = 1, substeps::Integer = 4)
    model = _from_linear(start.lo_fit, masters, h; gauge, substeps, sampling)
    groups = isempty(direct) ? (:λ, :B, :Φ, :G, :μ, :A) : (:λ, :B, :Φ, :G, :μ, :A, :D)
    return (; model, groups, parameters = length(_pack(model, groups)))
end

@doc raw"""
    backbone_rows(m, training; n_amplitudes = 81, reach = 1.2) -> Vector of (master, amplitude, ω, ζ, a_train)

The backbone of every master of the identified model `m` (Chapter 7): the trained amplitude ``a_\text{train}``, the largest amplitude
the master reaches in a free run of the master alone on the training records, and the frequency and damping ratio
([`backbone`](@ref)) at 81 amplitudes from 0 to ``1.2\,a_\text{train}``. `n_amplitudes = 81`: the number of amplitudes; `reach = 1.2`:
the largest amplitude as a multiple of ``a_\text{train}``.

```julia
rows = backbone_rows(model, training)
```
"""
function backbone_rows(m, tr; n_amplitudes::Integer = 81, reach::Real = 1.2)
    out = []
    g = m.gauge   # the gauge row, where Φ[g, j] = 1/√2 (it was row 1 always)
    for j in eachindex(m.λ)
        Φj = zeros(ComplexF64, size(m.Φ))
        Φj[g, j] = m.Φ[g, j]
        keepR = [i for (i, b) in enumerate(m.blocks) if b.place === :R]
        mj = _with(m; Φ = Φj, μ = ComplexF64[],
            A = zeros(ComplexF64, size(m.Φ, 1), 0, size(m.A, 3)), blocks = m.blocks[keepR],
            coef = m.coef[keepR], D = zero(m.D))
        atr = maximum((Y = simulate(mj, r.path);
                          Y === nothing ? Inf : maximum(abs, Y[g, :])) for r in tr)
        a = isfinite(atr) ? collect(range(0, reach * atr; length = n_amplitudes)) :
            collect(range(0, reach * maximum(maximum(abs.(r.Y[g, :])) for r in tr); length = n_amplitudes))
        bb = try
            backbone(m, j, sqrt(2) .* a)
        catch e
            e isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
            nothing
        end
        for i in eachindex(a)
            push!(out, (j, a[i], bb === nothing ? NaN : bb.ω[i],
                bb === nothing ? NaN : bb.ζ[i], atr))
        end
    end
    return out
end
