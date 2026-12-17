# ───────────────────────────────────────────────────────────────────────────── the loss

"""
    sensor_weights(records) -> S

The weights of eq. (7.3), `S = diag(1/rms_c)`: each sensor's rms over every sample of the training records.

```julia
S = sensor_weights(training)
```
"""
function sensor_weights(records)
    (Yall = reduce(hcat, [r.Y for r in records]);
        1 ./ max.(vec(sqrt.(sum(abs2, Yall; dims = 2) ./ size(Yall, 2))), eps()))
end

# The residual vector of eq. (7.3): S(ŷ − y) at k ≥ K over every record, divided by √(Σ‖S y‖²); `nothing` when a run fails.
function _residual(m, records, S, skip; Zws = nothing)
    den = sum(sum(abs2, (r.Y[:, (skip + 1):end]) .* S) for r in records)
    out = Float64[]
    for (i, r) in enumerate(records)
        Zw = Zws === nothing ? nothing : Zws[i]
        z0 = skip > 0 ? _fit_start(m, r.path, r.Y, skip, S; Zw) : nothing
        Ŷ = simulate(m, r.path; z0, Zw)
        Ŷ === nothing && return nothing
        append!(out, vec((Ŷ[:, (skip + 1):end] .- r.Y[:, (skip + 1):end]) .* S))
    end
    return out ./ sqrt(den)
end

"""
    simulation_loss(model, records; sensor_weights = sensor_weights(records), skip = 0) -> L

The loss of Chapter 7 (eq. (7.3)), the squared relative error of the free run along the recorded input,

    L(θ) = Σ_r Σ_{k≥K} ‖S(ŷ_{r,k}(θ) − y_{r,k})‖² / Σ_r Σ_{k≥K} ‖S y_{r,k}‖²,   S = diag(1/rms_c),

with the weights `S` of the training records. `skip = 0` (the default) is the thesis's loss: every record from rest. With
`skip = K > 0`, an option outside the thesis, the master's starting state is identified on the first `K` readings of each
record and those readings are left out of the score. `Inf` when a run fails.

```julia
loss = simulation_loss(model, training)
```
"""
function simulation_loss(m::IdentifiedModel, records;
        sensor_weights = sensor_weights(records), skip::Integer = 0)
    r = _residual(m, records, sensor_weights, skip)
    return r === nothing ? Inf : sum(abs2, r)
end

"""Per-record free-run loss (eq. (7.3) restricted to one record): the errors `e(r)` of the keep rule (Appendix C.3)."""
function record_losses(m, records; sensor_weights, skip = 0)
    [simulation_loss(m, [r]; sensor_weights, skip) for r in records]
end

# ───────────────────────────────────────────────────────────────────────────── Levenberg–Marquardt

# The thin stage solver, on whole records:
# Levenberg–Marquardt with a forward-difference Jacobian and MINPACK's column scaling, the damping update of
# `least_squares_start`. `res(θ)` returns the residual vector or `nothing` (rejected). `maxfev` counts every residual
# evaluation, the Jacobian's included (scipy's count for method "lm" without a Jacobian). A residual that is not finite is
# rejected as `nothing` is, in the step and in the Jacobian's differences. `exact = (cols, fill!)` (optional): the columns `cols`
# are not differenced; `fill!(J, θ)` writes them exactly and counts as one evaluation (the stage's readout columns).
# `stopped` says why it ended, and `converged` is true for the first only: `:minimum` no step lowers the loss (to `ftol`, `xtol`);
# `:refused` trial steps were rejected and no step was accepted since at the damping where that happened, so the stop is the bound's and
# not the loss's (a rate on the bound Re λ = 0 refuses every step of all the parameters, or leaves steps too small to count); `:cap` the evaluations ran out while the loss fell; `:time` the `deadline` passed.
# `frozen` counts the parameters whose Jacobian column was zero at the last iteration (both θ ± δ rejected: the parameter
# did not move in that step).
_accepts(r) = r !== nothing && all(isfinite, r)
function _lm(res, θ0; maxfev::Integer = 100 * (length(θ0) + 1) * length(θ0),
        xtol = 1e-12, ftol = 1e-12, μ0 = 1e-3, deadline = Inf, exact = nothing)
    θ = collect(Float64, θ0)
    r = res(θ)
    nfev = 1
    r === nothing && throw(ArgumentError("the stage's start does not run"))
    c = sum(abs2, r)
    n = length(θ)
    D = zeros(n)
    μ = μ0
    iters = 0
    converged = false
    stopped = :cap
    refused_at = Inf
    frozen = 0
    n == 0 && return (; θ, r, cost = c, nfev, iters, converged = true, stopped = :minimum, frozen)
    J = zeros(length(r), n)
    differenced = exact === nothing ? (1:n) : setdiff(1:n, exact[1])
    while nfev + n + 1 <= maxfev
        time() > deadline && (stopped = :time; break)
        iters += 1
        frozen = 0
        if exact !== nothing
            exact[2](J, θ)
            nfev += 1
        end
        for j in differenced
            δ = sqrt(eps()) * max(abs(θ[j]), 1.0)          # scipy's 2-point step
            θp = copy(θ)
            θp[j] += δ
            rp = res(θp)
            nfev += 1
            if !_accepts(rp)
                θp[j] = θ[j] - δ
                rp = res(θp)
                nfev += 1
                _accepts(rp) || (rp = r; frozen += 1)
                J[:, j] .= (r .- rp) ./ δ
            else
                J[:, j] .= (rp .- r) ./ δ
            end
        end
        A = J' * J
        g = J' * r
        D .= max.(D, diag(A))
        Dm = max.(D, 1e-300)
        improved = false
        for _ in 1:12
            step = -((A + μ .* Diagonal(Dm)) \ g)
            θn = θ .+ step
            rn = res(θn)
            nfev += 1
            _accepts(rn) || (refused_at = min(refused_at, μ))
            if _accepts(rn) && sum(abs2, rn) < c
                cn = sum(abs2, rn)
                small_f = (c - cn) <= ftol * c
                small_x = norm(step .* sqrt.(Dm)) <= xtol * (xtol + norm(θ .* sqrt.(Dm)))
                μ <= refused_at && (refused_at = Inf)
                θ, r, c = θn, rn, cn
                μ = max(μ / 3, 1e-15)
                improved = true
                (small_f || small_x) && (converged = true)
                break
            end
            μ *= 10
            nfev >= maxfev && break
        end
        (improved && !converged) && continue
        stopped = isfinite(refused_at) ? :refused :
                  !improved && nfev >= maxfev ? :cap : :minimum
        break
    end
    return (; θ, r, cost = c, nfev, iters, converged = stopped === :minimum, stopped, frozen)
end

# ───────────────────────────────────────────────────────────────────────────── parameters of a stage

# The groups a stage frees: :λ, :B, :Φ (every row but the gauge row), :G, :μ, :A, :coef (the blocks `which`).
function _pack(m, groups; which = 1:length(m.blocks))
    θ = Float64[]
    ri(v) = (for x in v
        push!(θ, real(x), imag(x))
    end)
    :λ in groups && ri(m.λ)
    :B in groups && ri(vec(m.B))
    :Φ in groups && ri(vec(m.Φ[setdiff(1:size(m.Φ, 1), m.gauge), :]))
    :G in groups && ri(vec(m.G))
    re = _realμ(m)
    :μ in groups && for (q, x) in enumerate(m.μ)
        re[q] ? push!(θ, real(x)) : ri((x,))
    end         # a real rate: one parameter
    :A in groups && for l in axes(m.A, 3), q in axes(m.A, 2), i in axes(m.A, 1)
        re[q] ? push!(θ, real(m.A[i, q, l])) : ri((m.A[i, q, l],))
    end
    :coef in groups && for b in which
        ri(m.coef[b])
    end
    :D in groups && for l in axes(m.D, 2), i in m.direct

        push!(θ, m.D[i, l])
    end
    return θ
end
_realμ(m) = [imag(x) == 0 for x in m.μ]
function _unpack(m, groups, θ; which = 1:length(m.blocks))
    i = Ref(0)
    take(n) = (
        v = ComplexF64[complex(θ[i[] + 2k - 1], θ[i[] + 2k]) for k in 1:n]; i[] += 2n; v)
    λ = :λ in groups ? take(length(m.λ)) : m.λ
    B = :B in groups ? reshape(take(length(m.B)), size(m.B)) : m.B
    Φ = m.Φ
    if :Φ in groups
        rows = setdiff(1:size(m.Φ, 1), m.gauge)
        Φ = copy(m.Φ)
        Φ[rows, :] .= reshape(take(length(rows) * size(Φ, 2)), length(rows), size(Φ, 2))
    end
    G = :G in groups ? reshape(take(length(m.G)), size(m.G)) : m.G
    re = _realμ(m)
    take1() = (i[] += 1; complex(θ[i[]], 0.0))
    μ = :μ in groups ? ComplexF64[re[q] ? take1() : take(1)[1] for q in eachindex(m.μ)] :
        m.μ
    A = m.A
    if :A in groups
        A = similar(m.A)
        for l in axes(m.A, 3), q in axes(m.A, 2), ii in axes(m.A, 1)
            A[ii, q, l] = re[q] ? take1() : take(1)[1]
        end
    end
    coef = m.coef
    if :coef in groups
        coef = copy(m.coef)
        for b in which
            coef[b] = take(length(m.coef[b]))
        end
    end
    D = m.D
    if :D in groups
        D = copy(m.D)
        for l in axes(D, 2), ii in m.direct

            i[] += 1
            D[ii, l] = θ[i[]]
        end
    end
    return _with(m; λ, B, Φ, G, μ, A, coef, D)
end

# One stage: minimise the free-run loss over the groups' coefficients from the model before it.
# The stability bound Re λ < 0 (D20): `bound = :reject` refuses a step that crosses it; `bound = :reflect` (option) folds it,
# Re λ ← −|Re λ|, so a rate that sits on the bound does not refuse every step of all the other parameters (seen on the arch: a real
# rate at −1e-10 froze the whole refinement).
function _check_bound(b)
    b in (:reject, :reflect) ? b : throw(ArgumentError("bound = :reject or :reflect"))
end
# and the frequency in the same way at Nyquist, |Im λ| ← 2π/h − |Im λ| above π/h (a pair there would refuse every step).
function _foldrate(x, h)
    complex(-abs(real(x)), abs(imag(x)) > π / h ? sign(imag(x)) * (2π / h - abs(imag(x))) :
                           imag(x))
end
function _stage(m, groups, records, S, skip; which = 1:length(m.blocks),
        maxfev = nothing, bound::Symbol = :reject, deadline = Inf)
    fold(mm) = _check_bound(bound) === :reflect ?
               _with(mm; λ = _foldrate.(mm.λ, mm.h), μ = _foldrate.(mm.μ, mm.h)) : mm
    Zws = [_word_values(m.words, r.path, m.h, m.sampling) for r in records]
    function res(θ)
        mm = fold(_unpack(m, groups, θ; which))
        bad(x) = real(x) >= 0 || abs(imag(x)) >= π / mm.h                                       # unstable or above Nyquist: rejected
        (any(bad, mm.λ) || any(bad, mm.μ)) && return nothing
        return _residual(mm, records, S, skip; Zws)
    end
    θ0 = _pack(m, groups; which)
    # the readout's parameters (Φ, A, D) enter the residual linearly when skip = 0: their columns from one free run
    pm = skip == 0 ? _readout_map(m, groups; which) : nothing
    cols = pm === nothing ? Int[] : [j for j in eachindex(pm) if pm[j] !== nothing]
    exact = isempty(cols) ? nothing :
            (cols, (J, θ) -> _readout_columns!(J, cols, pm, fold(_unpack(m, groups, θ; which)), records, S, Zws))
    sol = maxfev === nothing ? _lm(res, θ0; deadline, exact) : _lm(res, θ0; maxfev, deadline, exact)
    return fold(_unpack(m, groups, sol.θ; which)), sol
end

# For every entry of θ in `_pack`'s order: `nothing` for a parameter the masters or the words depend on (λ, B, G, μ, the
# blocks' coefficients: differenced), else (kind, sensor i, a, b, part) of a readout parameter (Φ[i, a], A[i, a, b], D[i, b]).
function _readout_map(m, groups; which = 1:length(m.blocks))
    pm = Union{Nothing, Tuple{Symbol, Int, Int, Int, Symbol}}[]
    skip2(k) = (for _ in 1:k
        push!(pm, nothing, nothing)
    end)
    :λ in groups && skip2(length(m.λ))
    :B in groups && skip2(length(m.B))
    if :Φ in groups
        for j in axes(m.Φ, 2), i in setdiff(1:size(m.Φ, 1), m.gauge)      # vec(Φ[rows, :]): the row fastest
            push!(pm, (:Φ, i, j, 0, :re), (:Φ, i, j, 0, :im))
        end
    end
    :G in groups && skip2(length(m.G))
    re = _realμ(m)
    :μ in groups && for q in eachindex(m.μ)
        re[q] ? push!(pm, nothing) : push!(pm, nothing, nothing)
    end
    :A in groups && for l in axes(m.A, 3), q in axes(m.A, 2), i in axes(m.A, 1)
        re[q] ? push!(pm, (:A, i, q, l, :re)) : push!(pm, (:A, i, q, l, :re), (:A, i, q, l, :im))
    end
    :coef in groups && for b in which
        skip2(length(m.coef[b]))
    end
    :D in groups && for l in axes(m.D, 2), i in m.direct
        push!(pm, (:D, i, 0, l, :re))
    end
    length(pm) == length(_pack(m, groups; which)) || error("the readout map has $(length(pm)) entries, θ $(length(_pack(m, groups; which)))")
    return pm
end

# The one-letter words Z_ql at every reading, as `simulate` updates them.
function _word_states(m, path)
    n = size(path, 2)
    L = size(path, 1) - 1
    Zq = zeros(ComplexF64, length(m.μ), L)
    eμ = exp.(m.μ .* m.h)
    eμ2 = exp.(m.μ .* (m.h / 2))
    H = zeros(ComplexF64, length(m.μ), L, n + 1)
    dX = zeros(L)
    for k in 0:n
        k < n ? (dX .= view(path, 2:(L + 1), k + 1)) : fill!(dX, 0.0)
        m.sampling === :hit && (Zq .+= dX')
        H[:, :, k + 1] .= Zq
        k == n && break
        if m.sampling === :midpoint || m.sampling === :strang
            Zq .= eμ .* Zq .+ eμ2 .* dX'
        else
            Zq .*= eμ
            m.sampling === :end && (Zq .+= dX')
        end
    end
    return H
end

# one record's rows of one readout column (a function barrier)
function _readout_column!(J, j, off, N, n, kind, i, a, b, part, w, zs, Zq, path, sampling)
    for k in 0:n
        v = if kind === :Φ
            part === :re ? 2real(zs[a, k + 1]) : -2imag(zs[a, k + 1])
        elseif kind === :A
            part === :re ? 2real(Zq[a, b, k + 1]) : -2imag(Zq[a, b, k + 1])
        else
            _input_rate(path, k, sampling)[b]
        end
        J[off + k * N + i, j] = w * v
    end
    return J
end

# The columns `cols` (readout parameters, `pm`) of the Jacobian of `_residual(m, records, S, 0)`, exactly, from one free run of
# each record: ∂r/∂Re Φ_ij = S_i 2 Re z_j / √den, ∂r/∂Im Φ_ij = −S_i 2 Im z_j / √den on sensor i's rows, the same with the word
# Z_ql for A_iql, and S_i ẋ_l / √den for D_il.
function _readout_columns!(J, cols, pm, m, records, S, Zws)
    sd = sqrt(sum(sum(abs2, r.Y .* S) for r in records))
    N = size(m.Φ, 1)
    off = 0
    for (ir, r) in enumerate(records)
        n = size(r.path, 2)
        zs = zeros(ComplexF64, _nm(m), n + 1)
        simulate(m, r.path; Zw = Zws[ir], zout = zs) === nothing && error("the free run fails at an accepted θ")
        Zq = _word_states(m, r.path)
        for j in cols
            kind, i, a, b, part = pm[j]::Tuple{Symbol, Int, Int, Int, Symbol}
            _readout_column!(J, j, off, N, n, kind, i, a, b, part, S[i] / sd, zs, Zq, r.path, m.sampling)
        end
        off += N * (n + 1)
    end
    off == size(J, 1) || error("rows: $off, the Jacobian $(size(J, 1))")
    return J
end

"""
    refine(m, groups, records, S; maxfev, smaller = nothing, continuations = 2, seconds = Inf, first = nothing, log = nothing,
           above_tol = 1e-6)
        -> (model, (; converged, reason, flagged, loss, nfev, runs))

A refinement that says when it has not converged, and goes on. The first run is the stage as ever, from `m` with the
bound `:reject`, at most `maxfev` evaluations. It is flagged when
- `:above_smaller`  its loss is more than 1e-6 above that of `smaller`, the solution with one master fewer written with the new master
  ([`with_master`](@ref)): that is one of the models this identification runs over, so this run is not at its minimum;
- `:refused`        it stopped because trial steps were rejected, not because no step lowers the loss;
- `:cap`            the evaluations ran out while the loss was falling.
A run that is not flagged is returned as it is. After a flag, at most `continuations` further runs of `maxfev` evaluations each, with the
bound `:reflect` (a rate that crosses zero damping or Nyquist is folded back, so it no longer refuses the step of the other parameters): after
`:above_smaller` one from `smaller`, else from where the last run stopped. The model of least training loss is kept. `converged`
is true when no flag is left, else `reason` names it (`:time` when `seconds` ran out); `flagged` is the first run's flag, `runs` lists
the runs. `first = (; model, loss, stopped)` is a first run made elsewhere, in place of the one from `m`. `above_tol = 1e-6`: the
relative margin above `smaller`'s loss that flags `:above_smaller`.

```julia
model, info = refine(s.model, s.groups, training, sensor_weights(training); maxfev = 60 * s.parameters)
```
"""
function refine(m, groups, records, S; maxfev::Integer, smaller = nothing,
        continuations::Integer = 2, seconds::Real = Inf, first = nothing, log = nothing,
        above_tol::Real = 1.0e-6)
    deadline = time() + seconds
    runs = NamedTuple[]
    function run(from, start, bound)
        mo, sol = _stage(start, groups, records, S, 0; maxfev, bound, deadline)
        push!(runs, (;
            from, bound, nfev = sol.nfev, loss = sol.cost, stopped = sol.stopped))
        log === nothing || log("refinement from ", from, " (", bound, "): loss ", sol.cost,
            ", ", sol.nfev, " evaluations, stopped: ", sol.stopped)
        return (; model = mo, loss = sol.cost, stopped = sol.stopped)
    end
    cur = first === nothing ? run(:start, m, :reject) : first
    least = smaller === nothing ? Inf : simulation_loss(smaller, records; sensor_weights = S)
    flag(c) = isfinite(least) && c.loss > least * (1 + above_tol) ? :above_smaller :
              c.stopped === :minimum ? :none : c.stopped
    flagged = flag(cur)
    from_smaller = false
    for _ in 1:continuations
        f = flag(cur)
        f in (:none, :time) && break
        use = f === :above_smaller && !from_smaller
        use || cur.stopped !== :minimum || break                     # at a minimum above the smaller model's, and that start is used up
        next = use ? run(:smaller, smaller, :reflect) : run(:stop, cur.model, :reflect)
        from_smaller |= use
        next.loss <= cur.loss && (cur = next)
        next.stopped === :time && break
    end
    reason = !isempty(runs) && runs[end].stopped === :time ? :time : flag(cur)
    return cur.model,
    (; converged = reason === :none, reason, flagged, loss = cur.loss,
        nfev = sum((r.nfev for r in runs); init = 0), runs)
end

"""
    with_master(m, q) -> model

The same model with the pair of its one-letter words at the rate `m.μ[q]` written as a further (last) master whose resonant terms are zero:
the model with one master more at which its identification can start. The readings are the same up to the integration of the masters (RK4 with
`substeps` steps per sample, where the words' step is exact): on the tower 1e-9 of the loss, on the beam (pairs up to 1135 Hz at 5.7 kHz
Nyquist) 1e-5 to 1e-3, and not at all for a pair near Nyquist.

```julia
start = with_master(smaller_model, 2)
```
"""
function with_master(m::IdentifiedModel, q::Integer)
    imag(m.μ[q]) == 0 &&
        throw(ArgumentError("the rate $q is real: not an oscillating pair"))
    N, nm, L = size(m.Φ, 1), _nm(m), size(m.A, 3)
    isempty(m.blocks) || throw(ArgumentError("with_master: the model has further blocks"))
    Φ, B = _rank_one(m.A[:, q, :], m.gauge)
    G = zeros(ComplexF64, nm + 1, nm + 1)
    G[1:nm, 1:nm] .= m.G
    k = setdiff(eachindex(m.μ), q)
    return _with(m; λ = vcat(m.λ, m.μ[q]), B = vcat(m.B, permutedims(B)),
        Φ = hcat(m.Φ, Φ), G, μ = m.μ[k], A = m.A[:, k, :])
end

