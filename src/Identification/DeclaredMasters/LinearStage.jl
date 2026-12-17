# ───────────────────────────────────────────────────────────────────────────── stage 1: the linear blocks

# The delay-embedded subspace start of step 2 (Section 7.3, Identification workflow): x_k = P [y_k; …; y_{k−q}] with P the leading
# 2·pairs (+ extra) left singular vectors of the kept delay-embedded samples (`svd_masters`, the master basis V from those samples),
# A_d and B_d by least squares x_{k+1} ≈ A_d x_k + Σ_{j=0}^{q} B_j ΔX_{k−j} + c on the kept samples, the rates λ = log(eig A_d)/h. `keep[r]` is a mask over the embedded samples of record r (nothing: all).
function _subspace(records, d, q; keep = nothing)
    H = [delay_hankel(r.Y, q) for r in records]
    sel = keep === nothing ? H : [H[i][:, keep[i]] for i in eachindex(H)]
    P, V = svd_masters(sel, d)
    rows, T = Matrix{Float64}[], Matrix{Float64}[]
    for (i, r) in enumerate(records)
        X = P * H[i]
        ncol = size(X, 2)
        L = size(r.path, 1) - 1
        ks = [k for k in 1:(ncol - 1) if keep === nothing || (keep[i][k] && keep[i][k + 1])]
        isempty(ks) && continue
        # embedded column k is the sample k + q (1-based); its step to the next sample is path column k + q
        U = reduce(vcat,
            [reshape([kk + q - j >= 1 ? r.path[1 + l, kk + q - j] : 0.0 for kk in ks], 1, :)
             for j in 0:q for l in 1:L];
            init = zeros(0, length(ks)))
        push!(rows, permutedims(vcat(X[:, ks], ones(1, length(ks)), U)))
        push!(T, permutedims(X[:, ks .+ 1]))
    end
    C, _ = solve_least_squares(reduce(vcat, rows), reduce(vcat, T); diagnostics = false)   # the report is not read
    Ad = Matrix(permutedims(C[1:d, :]))
    h = records[1].t[2] - records[1].t[1]
    λs = ComplexF64[log(complex(x)) / h for x in eigvals(Ad)]
    return (; rates = λs, P, V, Ad)
end

# Variable projection of the linear blocks: for the rates λ_q, the one-letter words Z_ql of every record (eq. (7.2)) and the
# complex amplitudes A (N × n_q × L) by least squares (`solve_least_squares`), y ≈ Σ 2 Re(A_ql Z_ql). Returns (A, residual vector).
#
# A rate with `imag == 0` is a real mode (CHOICES D12): one real column `2 Z` and a real amplitude. With `direct` (the acceleration
# sensors) the input rate ẋ_l at each sample is a further column of those sensors only (the direct term `D`, CHOICES D12).
#
# `trial = true` (the evaluation of a trial step of `_lm`): a design that cannot be solved (an entry that is not
# finite, or a column so small that its scale 1/norm is not) returns `nothing`, a rejected step, where `solve_least_squares` would throw.
# Seen on the tower's draw 18: a real rate tried at −1.3e5 leaves a column of norm 1.7e−309. A column that is zero (a letter that
# does not act in these records) is solvable, as before.
function _solvable(Θ)
    all(c -> (n = norm(c); isfinite(n) && (n == 0 || isfinite(1 / n))), eachcol(Θ))
end
function _vp(λ, records, S, h, sampling; skip = 0, direct = Int[], trial = false)
    nq = length(λ)
    L = size(records[1].path, 1) - 1
    N = size(records[1].Y, 1)
    words = [WordSpec(:one, l, λ[q]) for q in 1:nq for l in 1:L]
    re = [imag(λ[q]) == 0 for q in 1:nq for l in 1:L]
    rows = Matrix{Float64}[]
    tg = Matrix{Float64}[]
    urows = Matrix{Float64}[]
    for r in records
        Z = _word_values(words, r.path, h, sampling)[:, (skip + 1):end]
        push!(rows, permutedims(vcat(2 .* real.(Z), -2 .* imag.(Z[.!re, :]))))
        push!(tg, permutedims(r.Y[:, (skip + 1):end]))
        if !isempty(direct)
            n = size(r.path, 2)
            push!(urows, permutedims(reduce(hcat, [_input_rate(r.path, k, sampling)
                                                   for k in skip:n])))
        end
    end
    Θ = reduce(vcat, rows)
    T = reduce(vcat, tg)
    nw = length(words)
    nc = count(!, re)
    trial && !_solvable(Θ) && return nothing
    Csol, _ = solve_least_squares(Θ, T; diagnostics = false)                  # (nw + nc) × N; the report is not read
    D = zeros(N, L)
    fitted = Θ * Csol
    if !isempty(direct)
        U = reduce(vcat, urows)
        Θd = hcat(Θ, U)
        Cd, _ = solve_least_squares(Θd, T[:, direct]; diagnostics = false)
        Csol[:, direct] .= Cd[1:(nw + nc), :]
        D[direct, :] .= permutedims(Cd[(nw + nc + 1):end, :])
        fitted[:, direct] .= Θd * Cd
    end
    imagpart = zeros(nw, N)
    imagpart[.!re, :] .= Csol[(nw + 1):end, :]
    Ac = complex.(Csol[1:nw, :], imagpart)                          # words × N
    A = zeros(ComplexF64, N, nq, L)
    for q in 1:nq, l in 1:L

        A[:, q, l] .= Ac[(q - 1) * L + l, :]
    end
    den = sum(sum(abs2, r.Y[:, (skip + 1):end] .* S) for r in records)
    resid = vec((fitted .- T) .* S') ./ sqrt(den)
    return A, resid, D
end

"""
    delay_rule(pairs, N, n; extra = 2) -> q

The delay horizon of the linear start (CHOICES D22): twice the smallest number of delay rows that holds the `2·pairs + extra`
states of `N` sensors, `q + 1 = 2⌈(2 pairs + extra)/N⌉`, at most a quarter of the `n` samples of the shortest record.
"""
function delay_rule(pairs::Integer, N::Integer, n::Integer; extra::Integer = 2)
    max(1, min(2cld(2pairs + extra, N) - 1, n ÷ 4))
end

function _delays(delays, pairs, records)
    (delays === nothing || delays === :rule) ?
    delay_rule(pairs, size(records[1].Y, 1), minimum(size(r.Y, 2) for r in records)) :
    Int(delays)
end

"""
    identify_linear_part(records; pairs, delays = :rule, rates = nothing, real_rates = nothing, real_words = 2,
                  sensor_weights = sensor_weights(records), sampling = :midpoint, keep = nothing, direct = Int[], bound = :reject,
                  extra_states = nothing) -> (; λ, ρ, A, Ar, D, loss, start_rates, subspace)

Stage 1 of Chapter 7 (step 2 of Section 7.3): the linear start, a linear fit in delay coordinates ([`delay_rule`](@ref) for `delays =
:rule`, CHOICES D3/D22): the leading singular vectors of the delay-embedded readings, one step map with the lagged input
increments by least squares, its eigenvalues; the `pairs` oscillating stable rates below Nyquist of largest amplitude, and up to
`real_words` stable real rates (real modes, CHOICES D12) of largest amplitude. Then every rate refined on the free-run loss
eq. (7.3) by Levenberg–Marquardt with the amplitudes (and the direct term of the acceleration sensors `direct`) eliminated by
least squares (variable projection). `rates`/`real_rates` skip the start (a refit from given rates, e.g. the low-amplitude
rates as the start of the high-amplitude fit). `keep` restricts the start to kept embedded samples ([`trim_samples`](@ref)).
Every record starts from rest. `λ` the pairs, `ρ` the real rates (as complex numbers with zero imaginary part), `A`/`Ar` their
amplitudes (N × count × L), `D` the direct term (N × L), `left_out` the real rates that ran beyond the reach of the samples in a
refinement that had to reject a design (empty in every other case), `lm.converged` and `lm.stopped` how the refinement ended.
"""
function identify_linear_part(records; pairs::Integer, delays = :rule, rates = nothing,
        real_rates = nothing, real_words::Integer = 2,
        sensor_weights = sensor_weights(records), sampling::Symbol = :midpoint, keep = nothing, direct = Int[],
        bound::Symbol = :reject, extra_states = nothing)
    sampling = _sampling(sampling)
    _check_bound(bound)
    S = sensor_weights
    N = size(records[1].Y, 1)
    h = _record_step(records)                                     # one uniform step
    sub = nothing
    if rates === nothing && pairs == 0 && real_words == 0          # no linear part: nothing to find
        λ0 = ComplexF64[]
        ρ0 = ComplexF64[]
    elseif rates === nothing
        q = _delays(delays, pairs, records)
        best = nothing
        bestr = ComplexF64[]
        for extra in something(extra_states, real_words > 0 ? (2, 4, 6, 8) : (0, 2, 4, 6))   # the first that gives enough pairs
            2pairs + extra > N * (q + 1) && break                 # no more states than delay rows
            sub = _subspace(records, 2pairs + extra, q; keep)
            cand = filter(λ -> imag(λ) > 1e-9 && real(λ) < 0 && imag(λ) < 0.95π / h, sub.rates)
            length(cand) >= pairs || continue
            rc = real_words > 0 ?
                 ComplexF64[complex(real(λ), 0.0)
                            for λ in sub.rates if abs(imag(λ)) <= 1e-9 && real(λ) < 0] :
                 ComplexF64[]
            A, _ = _vp(vcat(cand, rc), records, S, h, sampling; direct)
            amp = [sum(abs2, A[:, i, :] .* S) for i in 1:(length(cand) + length(rc))]
            best = cand[sortperm(amp[1:length(cand)]; rev = true)[1:pairs]]
            isempty(rc) ||
                (bestr = rc[sortperm(amp[(length(cand) + 1):end]; rev = true)[1:min(real_words, length(rc))]])
            break
        end
        best === nothing &&
            throw(ArgumentError("the linear start finds fewer than $pairs oscillating pairs"))
        λ0 = sort(best; by = imag)
        ρ0 = sort(bestr; by = real)
    else
        λ0 = ComplexF64.(collect(rates))
        ρ0 = real_rates === nothing ? ComplexF64[] : ComplexF64.(collect(real_rates))
    end
    np = length(λ0)
    nr = length(ρ0)
    # a step that makes a rate unstable is rejected: a noise pair refined freely can grow and the free run
    # of the model built from it diverges (seen on the electrostatic beam's trimmed start)
    # and so is a frequency at or above Nyquist (π/h): it is not resolved by the samples (seen on the blade, where such pairs stood
    # in for the direct term the object did not have)
    bad(x) = real(x) >= 0 || abs(imag(x)) >= π / h
    raw(θ) = vcat(complex.(θ[1:2:(2np)], θ[2:2:(2np)]), complex.(θ[(2np + 1):end], 0.0))
    rates_of(θ) = bound === :reflect ? _foldrate.(raw(θ), h) : raw(θ)
    unsolvable = 0
    function res(θ)
        λ = rates_of(θ)
        any(bad, λ) && return nothing
        v = _vp(λ, records, S, h, sampling; direct, trial = true)
        v === nothing && (unsolvable += 1; return nothing)
        return v[2]
    end
    sol = _lm(res, vcat(reduce(vcat, [[real(x), imag(x)] for x in λ0]; init = Float64[]), real.(ρ0)))
    rr = rates_of(sol.θ)
    λ = [imag(x) < 0 ? conj(x) : x for x in rr[1:np]]       # a pair refined to a negative frequency is the same pair (its conjugate)
    ρ = rr[(np + 1):end]
    # The samples do not show a decay of more than a factor e within one step, −Re λ > 1/h. A real rate that has run beyond it, in a
    # refinement that had to reject a design it could not solve, is left out and the other rates are refined again from where they are
    # (the tower's draw 18, −7.5e4 at 1/h = 89). Only then: fits with such a rate and no rejected design are kept as
    # they are, several stored ones have one.
    reach = [real(x) > -1 / h for x in ρ]
    if unsolvable > 0 && !all(reach)
        again = identify_linear_part(records; pairs = np, rates = λ, real_rates = ρ[reach],
            sensor_weights = S, sampling, direct, bound)
        return merge(again, (;
            start_rates = λ0, subspace = sub, left_out = vcat(ρ[.!reach], again.left_out)))
    end
    Aall, r, D = _vp(vcat(λ, ρ), records, S, h, sampling; direct)
    return (; λ, ρ, A = Aall[:, 1:np, :], Ar = Aall[:, (np + 1):end, :],
        D, direct = collect(Int, direct), loss = sum(abs2, r),
        start_rates = λ0, subspace = sub, lm = sol, sampling, left_out = ComplexF64[])
end

# ───────────────────────────────────────────────────────────────────────────── the split test

"""
    split_test(low, high; T_rec, tol = 0.5, share = 0.01, records, sensor_weights, share_by = :response, fallback = :none) -> rows

The split test of step 3, Section 7.3 (Identification workflow): the linear blocks fitted on low-amplitude records (`low`) and on
high-amplitude records (`high`, both from `identify_linear_part`), pairs matched by frequency; pair q is a master if

    T_rec |Δ Im λ_q| > tol   or   T_rec |Δ Re λ_q| > tol,   and its share > share,

`T_rec` the longest record. The share (CHOICES D5/D21, `share_by = :response`) is the pair's own weighted response on the low
`records`, `Σ_r ‖S · 2 Re(A_q Z_q)‖²`, over the response of every pair and real word; `share_by = :amplitude` is the old measure
`Σ |A_q|²` over sensors and letters (both are returned). Each row: `pair, freq_low, rate_low, freq_high, rate_high, phase`
(= T_rec |ΔIm λ|), `decay` (= T_rec |ΔRe λ|), `share, master`. When no pair passes: `fallback = :none` returns no master (the
fit then lets validation decide, CHOICES D6, see `identify`); `fallback = :largest` (old) makes the pair of largest
share a master (`fallback_used`).
"""
function split_test(low, high; T_rec::Real, tol::Real = 0.5, share::Real = 0.01,
        fallback::Symbol = :none, records = nothing,
        sensor_weights = nothing, share_by::Symbol = :response)
    share_by === :response && records === nothing && throw(ArgumentError(
        "split_test: share_by = :response needs `records` (the low records whose response the shares are of)"))
    e = [sum(abs2, low.A[:, q, :]) for q in eachindex(low.λ)]
    sh_a = e ./ sum(e)
    # the share of the response: Σ_r ‖S · 2 Re(A_q Z_q)‖² of each pair's own free response on `records` (the low records)
    sh_r = fill(NaN, length(low.λ))
    if records !== nothing
        S = sensor_weights === nothing ? ones(size(low.A, 1)) : sensor_weights
        h = _record_step(records)                                 # one uniform step
        L = size(low.A, 3)
        er = zeros(length(low.λ))
        ρ = get(low, :ρ, ComplexF64[])
        erρ = 0.0
        smp = _sampling(get(low, :sampling, :end))
        for r in records
            for q in eachindex(low.λ)
                Z = _word_values([WordSpec(:one, l, low.λ[q]) for l in 1:L], r.path, h, smp)
                er[q] += sum(abs2, (2 .* real.(low.A[:, q, :] * Z)) .* S)
            end
            for q in eachindex(ρ)                                  # the real words count in the whole response
                Z = _word_values([WordSpec(:one, l, ρ[q]) for l in 1:L], r.path, h, smp)
                erρ += sum(abs2, (2 .* real.(low.Ar[:, q, :] * Z)) .* S)
            end
        end
        sh_r = er ./ (sum(er) + erρ)
    end
    sh = share_by === :response ? sh_r : sh_a
    rows = map(eachindex(low.λ)) do q
        k = argmin(abs.(imag.(high.λ) .- imag(low.λ[q])))
        dI, dR = T_rec * abs(imag(high.λ[k]) - imag(low.λ[q])),
        T_rec * abs(real(high.λ[k]) - real(low.λ[q]))
        (; pair = q, freq_low = imag(low.λ[q]), rate_low = real(low.λ[q]),
            freq_high = imag(high.λ[k]), rate_high = real(high.λ[k]),
            phase = dI, decay = dR, share = sh[q], share_amplitude = sh_a[q], share_response = sh_r[q],
            master = (dI > tol || dR > tol) && sh[q] > share, fallback_used = false)
    end
    if fallback === :largest && !any(r -> r.master, rows)
        q = argmax(sh)
        rows[q] = merge(rows[q], (; master = true, fallback_used = true))
    end
    return rows
end

# ───────────────────────────────────────────────────────────────────────────── trimming

"""
    trim_samples(records; fraction, delays) -> keep

Trimming (Appendix C.3, Settings of the identification), for data without low-amplitude records: the delay-embedded samples
`[y_k; …; y_{k−q}]` of every record ranked by their weighted norm `‖S ·‖` over all records; the `fraction` of smallest norm is kept
(`keep[r]`, a mask over the embedded samples of record r). The kept samples give the subspace start and the master basis V
([`identify_linear_part`](@ref) with `keep`), so that the masters are not polluted by the large-amplitude samples.
"""
function trim_samples(records; fraction::Real, delays::Integer, sensor_weights = sensor_weights(records))
    Sq = repeat(sensor_weights, delays + 1)
    nrm = [vec(sqrt.(sum(abs2, delay_hankel(r.Y, delays) .* Sq; dims = 1)))
           for r in records]
    all_n = sort(reduce(vcat, nrm))
    thr = all_n[clamp(ceil(Int, fraction * length(all_n)), 1, length(all_n))]
    return [x .<= thr for x in nrm]
end

"""
    trim_fraction(records, validation; pairs, delays, lo = 0.1, hi = 1.0, iterations = 8) -> (; fraction, loss, curve, fit)

The trimming fraction chosen on validation: a bisection (golden section) over the fraction in `[lo, hi]` that minimises the
validation free-run loss of the linear blocks whose subspace start and master basis come from the kept samples
(`trim_samples`); the amplitudes on the whole training records. Returns the fraction, its loss, the curve
(fraction, loss) of every evaluation and the linear fit at the chosen fraction.
"""
function trim_fraction(records, validation; pairs::Integer, delays::Integer,
        lo::Real = 0.1, hi::Real = 1.0, iterations::Integer = 8,
        sensor_weights = sensor_weights(records), sampling::Symbol = :midpoint, real_words::Integer = 2,
        direct = Int[], bound::Symbol = :reject)
    S = sensor_weights
    h = _record_step(vcat(collect(records), collect(validation)))  # the validation records too
    cache = Dict{Float64, Any}()
    function ev(f)
        haskey(cache, f) && return cache[f][1]
        fit = try
            identify_linear_part(records; pairs, delays, sensor_weights = S,
                sampling, real_words, direct, bound,
                keep = trim_samples(records; fraction = f, delays, sensor_weights = S))
        catch err
            err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
            nothing
        end
        v = fit === nothing ? Inf :
            sum(abs2, _vp_validation(fit, records, validation, S, h, sampling))
        cache[f] = (v, fit)
        return v
    end
    φ = (sqrt(5) - 1) / 2
    a, b = Float64(lo), Float64(hi)
    c, d = b - φ * (b - a), a + φ * (b - a)
    for _ in 1:iterations
        ev(c) < ev(d) ? (b = d) : (a = c)
        c, d = b - φ * (b - a), a + φ * (b - a)
    end
    ev(lo)
    ev(hi)
    fs = sort(collect(keys(cache)))
    best = fs[argmin([cache[f][1] for f in fs])]
    return (; fraction = best, loss = cache[best][1],
        curve = [(f, cache[f][1]) for f in fs], fit = cache[best][2])
end
# the validation residual of a linear fit: its amplitudes fixed, the words run on the validation inputs
function _vp_validation(fit, train, val, S, h, sampling)
    r = _residual(_linear_model(fit, h, sampling), val, S, 0)
    return r === nothing ? [Inf] : r
end
# the linear model of a linear fit: every pair and real word a one-letter word, no master
function _linear_model(fit, h, sampling)
    L = size(fit.A, 3)
    N = size(fit.A, 1)
    return IdentifiedModel(h, ComplexF64[], zeros(ComplexF64, 0, L),
        zeros(ComplexF64, N, 0), zeros(ComplexF64, 0, 0),
        vcat(fit.λ, get(fit, :ρ, ComplexF64[])), cat(
            fit.A, get(fit, :Ar, zeros(ComplexF64, N, 0, L)); dims = 2), IdentificationBlock[],
        Vector{ComplexF64}[], WordSpec[], get(fit, :D, zeros(N, L)),
        collect(Int, get(fit, :direct, Int[])), 1, 2, _sampling(sampling))
end

# ───────────────────────────────────────────────────────────────────────────── the model from the linear blocks

# An amplitude A_q (N × L) as a master's shape times its load, A ≈ φ bᵀ, with φ[gauge] = 1/√2.
function _rank_one(A, gauge)
    F = svd(A)
    u = F.U[:, 1] .* F.S[1]
    v = conj.(F.V[:, 1])                  # A ≈ u vᵀ
    s = (1 / sqrt(2)) / u[gauge]
    return u .* s, v ./ s
end

# Masters from the split test: λ_j and the amplitude A_j = Φ_j B_j (rank one over the letters, gauge Φ[gauge, j] = 1/√2);
# the other pairs one-letter words at their rates, amplitudes A_q.
function _from_linear(lin, masters, h; gauge = 1, substeps = 4, sampling = :midpoint)
    N, nq, L = size(lin.A)
    words = setdiff(1:nq, masters)
    nm = length(masters)
    Φ = zeros(ComplexF64, N, nm)
    B = zeros(ComplexF64, nm, L)
    for (j, q) in enumerate(masters)
        Φ[:, j], B[j, :] = _rank_one(lin.A[:, q, :], gauge)
    end
    ρ = get(lin, :ρ, ComplexF64[])
    Ar = get(lin, :Ar, zeros(ComplexF64, N, 0, L))
    (_sampling(sampling) in (:midpoint, :strang) && isodd(substeps)) &&
        throw(ArgumentError("substeps must be even under :midpoint sampling (the midpoint of a step is a substep boundary)"))
    return IdentifiedModel(
        h, lin.λ[masters], B, Φ, zeros(ComplexF64, nm, nm), vcat(lin.λ[words], ρ),
        cat(lin.A[:, words, :], Ar; dims = 2), IdentificationBlock[], Vector{ComplexF64}[], WordSpec[], get(
            lin, :D, zeros(N, L)),
        collect(Int, get(lin, :direct, Int[])), gauge, substeps, _sampling(sampling))
end

