# The two selection rules (R1 and R2): the number of letters by the
# ratio of letter orders on the readout, and the model by the smallest invariance residual. One function returns both choices
# and the numbers behind them. The rules are fixed by the order; nothing here is tuned per record.

using ..StochasticParametrisationMethod: ProductParametrisation, ModelOperators

# running rms over windows of w samples (full windows only; a record shorter than one window is one window)
function _sr_window_rms(v::AbstractVector{<:Real}, w::Integer)
    n = length(v)
    w = clamp(w, 1, max(n, 1))
    out = fill(NaN, n)
    s = 0.0
    for k in 1:n
        s += abs2(v[k])
        k > w && (s -= abs2(v[k - w]))
        k >= w && (out[k] = sqrt(max(s, 0.0) / w))
    end
    return out
end

@doc raw"""
    selection_rules(models, h, X[, hits]; ops = nothing, sensor = 1, period = nothing, threshold = 0.31,
                    every = 1, z0 = nothing) -> (; letters, residual, choices)

The two selection rules for one record (the letter rates `X` on the step `h`, as
[`integrate_product`](@ref), with an optional [`ImpactTrain`](@ref)) and a set of built models, `models` a named tuple with
the keys `two` (the two-letter parametrisation), `one` (one letter) and `projected` (the load projected on the master, no
letters); a missing key is a candidate not offered. Only reduced runs: no full model is read.

**R1 — the number of letters by the ratio of letter orders.** On the two-letter model's run, the readout `sensor` is split
by the letter count of the terms ``z^\gamma c_{\gamma,P} P`` that form it (as [`product_range_ratios`](@ref)'s sensor
grouping): ``y_1(t)`` the one-letter part, ``y_2(t)`` the two-letter part. Each is taken as a running rms over one master
period ``T`` (the window of ``\operatorname{round}(T/h)`` steps ending at the sample; full windows only, a record shorter than
one period is one window), and
```math
r = \max_t \frac{\operatorname{rms}_T\, y_2(t)}{\operatorname{rms}_T\, y_1(t)} .
```
The rule: **two letters if ``r \le`` `threshold`, otherwise one letter**. The default `threshold = 0.31` is the order's
(``0.31^2 \approx 0.1``: the first omitted order at about a tenth of the response). ``T`` is ``2\pi`` over the smallest
``|\operatorname{Im}\lambda_v|`` of the masters (the longest master period) unless `period` is given. A window where the
one-letter part is zero gives no ratio (skipped). Needs `models.two`; `letters` is `missing` without it.

**R2 — the model by the smallest residual.** Each candidate's [`invariance_error_residual`](@ref) on the model's operators `ops`
along its own reduced run of the record (every `every` steps); the number compared is `rel_rms`, the rms over the record of
``\|r(t)\|_2`` over the run's largest single force term (the reading of the stored residual), and
the absolute `rms` is returned beside it. The rule: **the candidate with the smallest `rel_rms`**. Needs `ops` and
candidates built with `fields = true`; a candidate without fields, or a run that blows up, gets `rel_rms = Inf` and a note
(it cannot be picked); `residual` is `missing` without `ops`.

Returns `letters = (; choice, r, at, period, threshold, window, ratio, blowup)` (`choice` is `:two` or `:one`; `at` the time
of the maximum; `ratio` the running ratio on the samples; `blowup` whether the two-letter run blew up), `residual = (; choice, rel_rms, rms, notes)` (named tuples over the
candidates), and `choices = (; R1, R2)`.

# Keyword arguments
- `ops = nothing`: the model's operators, which R2 needs; `sensor = 1`: the readout R1 splits;
- `period = nothing`: R1's window (`nothing`: the longest master period); `threshold = 0.31`: R1's ratio (above);
- `every = 1`: R2 reads the residual every `every` steps; `z0 = nothing`: the master's start (rest).
"""
function selection_rules(models::NamedTuple, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        ops::Union{Nothing, ModelOperators} = nothing, sensor::Integer = 1, period = nothing, threshold::Real = 0.31,
        every::Integer = 1, z0 = nothing)
    allowed = (:two, :one, :projected)
    for k in keys(models)
        k in allowed ||
            throw(ArgumentError("models: key $k; the candidates are $(allowed)"))
        models[k] isa ProductParametrisation ||
            throw(ArgumentError("models.$k is not a ProductParametrisation"))
    end
    # ---------------- R1
    letters = missing
    if haskey(models, :two)
        c = models.two
        Lm = isempty(c.mono_letters) ? 0 : maximum(c.mono_letters)
        Lm >= 2 ||
            throw(ArgumentError("models.two has letter order $Lm; R1 reads its two-letter part"))
        R = product_range_ratios(c, h, X, hits; sensors = [sensor], running = false, z0)
        n1 = view(R.norms.letter_sensor, :, 2)
        n2 = view(R.norms.letter_sensor, :, 3)
        last = R.blowup > 0 ? R.blowup : length(n1)
        mm = length(c.lm) ÷ 2
        T = period === nothing ? 2π / minimum(abs(imag(c.lm[v])) for v in 1:mm) :
            Float64(period)
        w = max(1, round(Int, T / h))
        a1 = _sr_window_rms(view(n1, 1:last), w)
        a2 = _sr_window_rms(view(n2, 1:last), w)
        ratio = fill(NaN, length(n1))
        for k in eachindex(a1)
            isfinite(a1[k]) && a1[k] > 0 && (ratio[k] = a2[k] / a1[k])
        end
        fin = findall(isfinite, ratio)
        r = NaN
        kmax = nothing
        if !isempty(fin)
            r, j = findmax(view(ratio, fin))
            kmax = fin[j]
        end
        choice = isfinite(r) ? (r <= threshold ? :two : :one) : nothing   # nothing: the one-letter part is zero everywhere
        letters = (; choice, r, at = kmax === nothing ? nothing : (kmax - 1) * h,
            period = T, threshold = Float64(threshold),
            window = w, ratio, blowup = R.blowup)
    end
    # ---------------- R2
    residual = missing
    if ops !== nothing
        names = Symbol[]
        rel = Float64[]
        ab = Float64[]
        notes = String[]
        for k in allowed
            haskey(models, k) || continue
            c = models[k]
            push!(names, k)
            if c.fields === nothing
                push!(rel, Inf)
                push!(ab, Inf)
                push!(notes, "$k: built without fields; cannot be scored")
                continue
            end
            res = invariance_error_residual(c, ops, h, X, hits; z0, every)
            if res.blowup > 0
                push!(rel, Inf)
                push!(ab, Inf)
                push!(notes, "$k: the run blew up at step $(res.blowup)")
            else
                push!(rel, res.rel_rms)
                push!(ab, res.rms)
            end
        end
        isempty(names) && throw(ArgumentError("no candidate"))
        i = argmin(rel)
        residual = (; choice = isfinite(rel[i]) ? names[i] : nothing,
            rel_rms = NamedTuple{Tuple(names)}(Tuple(rel)),
            rms = NamedTuple{Tuple(names)}(Tuple(ab)), notes)
    end
    choices = (; R1 = letters === missing ? missing : letters.choice,
        R2 = residual === missing ? missing : residual.choice)
    return (; letters, residual, choices)
end
