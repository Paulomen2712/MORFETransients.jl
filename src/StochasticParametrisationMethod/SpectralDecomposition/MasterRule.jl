# =============================================================================
# The master rule: for a model, the pairs the user follows and a design load,
# the table of every candidate pair with the quantities of the rule's parts (b) resonance, (c) decay, (d) the linear response at
# the readout, and the master set the rule gives. No build: eigenpairs, left modes, the load and the record's input only.
# =============================================================================

# the degrees d ≤ dmax of products the model's forces can make from degree-one items (1 ∈ R; d ∈ R when a force of degree k
# present in the model takes k items whose degrees in R sum to d): the degrees of the master monomials that can enter a slave's
# equation. A force is "present" when it is non-zero on random slices (velocities included).
function _mr_force_degrees(ops::ModelOperators)
    n = model_dofs(ops)
    po = model_order(ops)
    seed = Ref(0)
    item() = (seed[] += 1;
        [ComplexF64.(sin.((1:n) .* (1.37 * seed[] + 0.1k)), cos.((1:n) .*
                                                                 (0.71 * seed[] + 0.3k)))
         for k in 1:max(po, 2)])
    present = Int[]
    for k in 2:force_degree(ops)
        f = try
            force_slices(ops, [item() for _ in 1:k])
        catch err
            # only the operator's own "no element force of degree k" (force_n) means the degree
            # is absent; any other error of the user's force (a DimensionMismatch, a domain error, …) is the user's to see
            (err isa ArgumentError && occursin("has no element force of degree", err.msg)) || rethrow()
            nothing                                          # an operator without this degree: absent
        end
        (f !== nothing && any(!iszero, f)) && push!(present, k)
    end
    return present
end
function _mr_reachable(present::Vector{Int}, dmax::Int)
    R = Set([1])
    for d in 2:dmax
        cur = [t for t in R if t < d]
        for k in present
            sums = Set(cur)
            for _ in 2:k
                sums = Set(a + c for a in sums for c in cur if a + c <= d)
            end
            d in sums && (push!(R, d); break)
        end
    end
    return sort!(collect(R))
end

# the exponential step of one modal coordinate under a piecewise-constant rate: q ← e^{λh} q + h φ₁(λh) c
_mr_phi1(x) = abs(x) < 1.0e-8 ? one(x) + x / 2 : expm1(x) / x

@doc raw"""
    master_rule(ops, followed, candidates; master_order, joint_order, max_load_letters = 2, readout = 1,
                increments = nothing, h = nothing, exact_tol = 1e-8, screen_tol = 0.02, decay = :pair) -> NamedTuple

The master rule, read from the linear model and the design load only — no build,
no record of the full model. `followed`: the pairs the user follows (part (a), the user's choice); `candidates`: the other
eigenpairs offered (e.g. the lowest few tens; the followed ones among them are dropped). The truncation
(`master_order` ``p``, `joint_order` ``q``, `max_load_letters`) is the one the build will use.

For every candidate pair ``j`` the table gives:
- **(b) resonance** (an obligation of solvability): the smallest relative divisor ``\delta_j = \min_\gamma |\lambda_\gamma -
  \lambda_j|/|\lambda_j|`` over the master monomials ``z^\gamma`` of the truncation that can enter the slave's equation
  (``1 \le |\gamma| \le p``, over the followed pairs and their conjugates; a degree enters when the model's forces can make it,
  see below), the monomial that attains it and the amplification ``1/\delta_j`` of the slave's solve relative to a
  non-resonant one. The pair **must** join the masters when ``\delta_j <`` `exact_tol` (``10^{-8}``, the build's own test: there
  the build treats the shift as resonant and has no slave solve to take). `near` marks ``\delta_j <`` `screen_tol` (``0.02``,
  the window of the pre-build screen [`resonance_screen`](@ref), with no derivation stored: it
  is shown, and the divisor itself is in the table; it does not add a pair).
- **(c) decay** (no free number): the slave's damping rate in units of the most damped followed pair, ``\kappa_j =
  \mathrm{Re}\,\lambda_j / \min_v \mathrm{Re}\,\lambda_v``, and the largest degree ``d_j`` of a master monomial of a word block
  (``1 \le |\gamma| \le q - 1``) that can enter its equation. The pair is **flagged** when ``\mathrm{Re}\,\lambda_j \ge
  \mathrm{Re}\,\lambda_\gamma`` for some such ``\gamma``, i.e. ``\kappa_j \le d_j``: its word ``e^{(\lambda_j -
  \lambda_\gamma)t}`` does not decay (the build's R3 screen, the same tolerance ``10^{-9}``). Flagged pairs join the masters,
  unless every candidate is flagged (a damping that is the same for every pair, e.g. mass-proportional): then the rule says so
  (`all_flagged`) and adds none, since promotion cannot cure it.
- **(d) the ranking** (a heuristic, presented as one): the pair's linear response at the readout to the design load, relative to
  the followed pairs' — the rms over the record of ``y_j = f_j\,\mathrm{Re}(s^{\mathsf T}\varphi_j\,\lambda_j^{k} q_j)`` with
  ``\dot q_j = \lambda_j q_j + \psi_j^{\mathsf T} b\,\dot X / \psi_j^{\mathsf T}L'(\lambda_j)\varphi_j`` (``f_j = 2`` for a pair,
  1 for a real eigenvalue; ``k`` = 0, 1, 2 for a displacement, velocity or acceleration sensor and ``k = K`` for a `:sliceK`
  sensor, the slice the sensor reads), stepped exactly for a rate
  constant over each step of `increments` (``N \times`` letters, the letters' increments at step `h`; the additive loads
  `model_load(ops)` only: a letter that only multiplies the state has no linear response and is listed in `notes`). Without
  `increments`, the static share at the readout (``-f_j\,\mathrm{Re}(w_j s^{\mathsf T}\varphi_j)``, ``w_j`` as in
  [`kept_slaves`](@ref)), largest over the letters, relative to the followed pairs'. The remaining pairs are ranked by it,
  flagged ones first. **No threshold**: how many are taken is the user's choice of accuracy against cost.

A candidate with a real eigenvalue cannot be a master (the builder needs oscillating masters); it is ranked like the others and
marked `real`.

"Can enter" is the generic upper bound of the dry run: a degree ``d`` enters when it is a sum of ``k`` degrees that enter, for a
force of degree ``k`` present in the model (non-zero on random items; ``d = 1`` always), so a model with only cubic forces has
odd degrees only; a word block with ``r`` letters and ``|\gamma|`` enters when ``|\gamma| + r`` does, or always when a letter
multiplies the state. A pair is **driven** when the letters' loads, their linear state parts at the masters, the masters' quadratic coupling or their
cubic self-coupling has a component along its left mode (``|\psi_j^{\mathsf T}f|/(\|\psi_j\|\|f\|) >`` `exact_tol`); a pair
that is not (a twin of the other symmetry, an uncoupled mode) carries no obligation under (b) or (c). Drives first made at higher
orders are not tested.

`decay = :pair` (the default, unchanged) is (c) above, one pair at a time, with its exception (every candidate flagged: none added). `decay = :set`
adds no pair by (c): the decay condition is then read on the whole set ([`decay_condition`](@ref), over the driven candidates), the ranking
stays as information and flagged pairs are not put first. In both, `set_condition` (the followed set's decay condition, with its horizon)
and `admissible` (the admissible sets of added candidates, as indices into `candidates`) are returned.

Returns `(; table, masters, added, ranking, all_flagged, notes, set_condition, admissible, settings)`: `table` one NamedTuple per candidate (`index` into
`candidates`, `λ`, `freq_ratio` ``|\mathrm{Im}\,\lambda_j| / |\mathrm{Im}\,\lambda_1|``, `real`, `divisor`, `divisor_monomial`,
`amplification`, `drive`, `driven`, `exact`, `near`, `kappa`, `word_degree`, `flagged`, `response`, `static`, `rank`); `masters` the followed
pairs and the obliged additions (`added`, candidate indices), `ranking` the remaining candidate indices in order.
"""
function master_rule(ops::ModelOperators, followed,
        candidates::AbstractVector{SpectralPair}; master_order::Integer,
        joint_order::Integer, max_load_letters::Integer = 2, readout::Integer = 1, increments = nothing, h = nothing,
        exact_tol::Real = 1.0e-8, screen_tol::Real = 0.02, decay::Symbol = :pair)
    decay in (:pair, :set) ||
        throw(ArgumentError("decay must be :pair or :set; got :$decay"))
    F = _masters(followed)
    sym = _operators_symmetric(ops)
    any(_real_mode, F) &&
        throw(ArgumentError("a followed pair has a real eigenvalue; the masters must oscillate"))
    cidx = [i for i in eachindex(candidates) if _ck_not_master(candidates[i], F)]
    isempty(cidx) && throw(ArgumentError("no candidate pairs besides the followed ones"))
    p = Int(master_order)
    q = Int(joint_order)
    L = Int(max_load_letters)
    notes = String[]
    S = model_sensors(ops)
    1 <= readout <= size(S, 2) ||
        throw(ArgumentError("readout $readout; the model has $(size(S, 2)) sensors"))
    s = Vector{Float64}(S[:, readout])
    kind = model_sensor_kinds(ops)[readout]
    kpow = _kind_slice(kind)                                         # 0, 1, 2 or K for :sliceK
    b = model_load(ops)
    nl = size(b, 2)
    statel = [letter_linear(ops, l) || any(letter_poly(ops, l)) for l in 1:nl]
    # the degrees that can enter (letter-free blocks to p; word blocks |γ| + r to q)
    present = _mr_force_degrees(ops)
    R = _mr_reachable(present, max(p, q))
    push!(notes,
        "forces present of degree $(present); master-monomial degrees that can enter: $(filter(<=(p), R))")
    dword = L == 0 ? 0 :
            maximum(
        [d
         for d in 1:(q - 1)
         if any(statel) || any(r -> (d + r) in R, 1:min(L, q - d))]; init = 0)
    any(statel) &&
        push!(notes, "a letter multiplies the state: every word-block degree 1..$(q - 1) enters")
    # the master monomials λ_γ of the letter-free blocks, over the followed pairs and their conjugates
    lv = vcat([M.λ for M in F], [conj(M.λ) for M in F])
    m2 = length(lv)
    monos = Tuple{ComplexF64, Vector{Int}}[]
    for d in 1:p
        d in R || continue
        for γ in _compositions(d, m2)
            push!(monos, (sum(γ[v] * lv[v] for v in 1:m2), collect(γ)))
        end
    end
    showγ(γ) = join(
        ["z$(v <= length(F) ? v : string(v - length(F), "̄"))^$(γ[v])"
         for v in 1:m2 if γ[v] > 0],
        "·")
    reF = minimum(real(M.λ) for M in F)
    reF < 0 ||
        push!(notes, "a followed pair does not decay (Re λ = $(reF)): (c) is not defined; no pair flagged")
    # (d): the modal coordinates' responses
    mp = [_CKPair(ops, M; symmetric = sym) for M in F]
    cp = [_CKPair(ops, candidates[i]; symmetric = sym) for i in cidx]
    lin = [l for l in 1:nl if any(!iszero, view(b, :, l))]
    for l in 1:nl
        l in lin ||
            push!(notes, "letter $l has no additive load: no linear response (not in (d))")
    end
    isempty(lin) &&
        push!(notes, "no letter has an additive load: (d) is zero for every pair")
    function respond(P::_CKPair)
        local sφ, c, st, X, N, E, g, qj, acc, dsum                    # the closure's own (none rebinds an outer local)
        sφ = dot(s, P.φ) * P.λ^kpow                                  # transpose: s real
        c = [_tdot(P.ψ, ComplexF64.(view(b, :, l))) / P.d for l in lin]
        if increments === nothing
            st = isempty(lin) ? 0.0 :
                 maximum(abs(-P.f * real((c[k] / P.λ) * dot(s, P.φ)))
            for k in eachindex(lin))
            return st, NaN
        end
        X = increments
        N = size(X, 1)
        E = exp(P.λ * h)
        g = _mr_phi1(P.λ * h)
        qj = zero(ComplexF64)
        acc = 0.0
        for k in 1:N
            dsum = zero(ComplexF64)
            for (i, l) in enumerate(lin)
                dsum += c[i] * X[k, l]
            end
            qj = E * qj + g * dsum                                      # h·φ₁(λh)·(dX/h)
            acc += (P.f * real(sφ * qj))^2
        end
        st = isempty(lin) ? 0.0 :
             maximum(abs(-P.f * real((c[k] / P.λ) * dot(s, P.φ))) for k in eachindex(lin))
        return st, sqrt(acc / N)
    end
    increments !== nothing &&
        (h === nothing && throw(ArgumentError("increments need the step h")))
    if increments !== nothing
        size(increments, 2) == nl ||
            throw(DimensionMismatch("increments have $(size(increments, 2)) columns; the model has $nl letters"))
    end
    # the followed pairs' combined readout response (one sum of their modal responses)
    fst = 0.0
    fresp = NaN
    if increments === nothing
        fst = maximum([respond(P)[1] for P in mp])
    else
        X = increments
        N = size(X, 1)
        ys = zeros(N)
        for P in mp
            sφ = dot(s, P.φ) * P.λ^kpow
            c = [_tdot(P.ψ, ComplexF64.(view(b, :, l))) / P.d for l in lin]
            E = exp(P.λ * h)
            g = _mr_phi1(P.λ * h)
            qj = zero(ComplexF64)
            for k in 1:N
                qj = E * qj +
                     g *
                     sum((c[i] * X[k, l] for (i, l) in enumerate(lin)); init = zero(ComplexF64))
                ys[k] += P.f * real(sφ * qj)
            end
        end
        fresp = sqrt(sum(abs2, ys) / N)
        fst = maximum([respond(P)[1] for P in mp])
    end
    # does anything drive the pair? the letters' loads and linear state parts at the masters, the masters' quadratic coupling (the
    # kernel rule's patterns) and their cubic self-coupling f₃(φ_a, φ_a, φ_b): the largest |ψ_jᵀf|/(‖ψ_j‖‖f‖); below `exact_tol`
    # (the build's own zero) the pair is not driven (e.g. a twin of the other symmetry) and carries no obligation
    pats = [x.f for x in _ck_patterns(ops, F; coupling = true)]
    mc = vcat([(M.λ, M.φ) for M in F], [(conj(M.λ), conj.(M.φ)) for M in F])
    sl(λ, φ) = [ComplexF64(λ)^k .* φ for k in 0:(max(model_order(ops), 2) - 1)]
    if 3 in present
        for x in eachindex(mc), y in eachindex(mc)

            f = force_slices(ops, [sl(mc[x]...), sl(mc[x]...), sl(mc[y]...)])
            for part in (real.(f), imag.(f))
                norm(part) > 0 && push!(pats, Vector{Float64}(part))
            end
        end
    end
    drive_of(P::_CKPair) = maximum(
        [abs(_tdot(P.ψ, f)) / (norm(P.ψ) * norm(f)) for f in pats if norm(f) > 0];
        init = 0.0)
    rows = NamedTuple[]
    for (jj, i) in enumerate(cidx)
        C = candidates[i]
        λ = ComplexF64(C.λ)
        isreal = _real_mode(C)
        δ = Inf
        γbest = Int[]
        for (lg, γ) in monos
            r = abs(lg - λ) / abs(λ)
            r < δ && (δ = r; γbest = γ)
        end
        κ = real(λ) / reF
        tol = 1.0e-9 * max(abs(λ), maximum(abs, lv))
        dr = drive_of(cp[jj])
        driven = dr > exact_tol
        flagged = driven && !isreal && reF < 0 && dword >= 1 && real(λ) >= dword * reF - tol
        st, rs = respond(cp[jj])
        push!(rows,
            (; index = i, λ, freq_ratio = abs(imag(λ)) / abs(imag(F[1].λ)),
                real = isreal, divisor = δ,
                divisor_monomial = isempty(γbest) ? "" : showγ(γbest), amplification = 1 /
                                                                                       δ, drive = dr, driven,
                exact = driven && !isreal && δ < exact_tol,
                near = !isreal && δ < screen_tol, kappa = κ, word_degree = dword, flagged,
                response = increments === nothing ? NaN : rs / fresp, static = fst > 0 ?
                                                                               st / fst :
                                                                               NaN, rank = 0))
    end
    nflag = count(r -> r.flagged, rows)
    nosc = count(r -> !r.real && r.driven, rows)
    all_flagged = nosc > 0 && nflag == nosc
    all_flagged && push!(notes,
        "(c) flags every oscillating candidate (the same decay for every pair): promotion cannot cure it; none added")
    added = [r.index
             for r in rows if r.exact || (decay === :pair && r.flagged && !all_flagged)]
    drv = [r.index for r in rows if r.driven]
    set_condition = decay_condition(F, candidates[drv]; joint_order = q, max_load_letters = L)
    admissible = [drv[s]
                  for s in admissible_sets(F, candidates[drv]; joint_order = q, max_load_letters = L)]
    set_condition.admissible || push!(notes,
        "the followed set is not admissible: $(set_condition.count) combinations do not decay, the worst on candidate " *
        "$(drv[set_condition.worst_slave]) at $(set_condition.worst_text), horizon $(round(set_condition.horizon_periods; sigdigits = 3)) master periods")
    score(r) = increments === nothing ? r.static : r.response
    rest = [r for r in rows if !(r.index in added)]
    order = sort(rest; by = r -> (decay === :pair && r.flagged ? 0 : 1, -score(r)))
    rk = Dict(r.index => k for (k, r) in enumerate(order))
    rows = [merge(r, (; rank = get(rk, r.index, 0))) for r in rows]
    return (; table = rows, masters = vcat(collect(F), [candidates[i] for i in added]),
        added, ranking = [r.index for r in order],
        all_flagged, notes,
        set_condition,
        admissible,
        settings = (; master_order = p, joint_degree = q,
            letter_order = L, readout, sensor_kind = kind,
            exact_tol = Float64(exact_tol), screen_tol = Float64(screen_tol),
            measure = increments === nothing ? :static : :record))
end

@doc raw"""
    decay_condition(masters, slaves; joint_order, max_load_letters = 2, levels = nothing, tol = 1e-9) -> NamedTuple

The decay condition of a whole master set, from eigenvalues and the truncation only: a word
of a slave pair ``j`` on a master monomial ``z^\gamma`` of a word block (``r \ge 1`` letters, ``|\gamma| \ge 1``, ``r + |\gamma| \le q``,
``q`` = `joint_order`, ``r \le`` `max_load_letters`) has the rate ``\lambda_j - \lambda_\gamma``; it does not decay when
``\mathrm{Re}(\lambda_j - \lambda_\gamma) \ge 0`` (above ``-`` `tol` of the eigenvalues, the build's test). ``\gamma`` runs over the
monomials of **all** masters of the set and their conjugates. `masters` and `slaves`: one eigenvalue (or [`SpectralPair`](@ref)) per
pair; the conjugate of a complex one is implied, a real slave has one entry.

The count is the number the build's pre-build screen (R3) warns with: per letter count ``r``, master monomial (a monomial and its
conjugate once) and kernel entry (``\lambda_j``, ``\bar\lambda_j``). The dry run makes a word wherever its structure allows one, so
this count is its upper bound; it equals it when every block has a drive, as in the models with quadratic forces.

Since ``\mathrm{Re}\,\lambda_\gamma`` is smallest for the fastest master to the power ``q - 1``, the set is admissible (count zero)
exactly when every slave decays faster than ``q - 1`` times the fastest master of the set (a letter at least; ``q \ge 2``).

Returns `(; count, admissible, per_slave, worst_rate, worst_slave, worst_monomial, worst_text, horizon, horizon_periods)`: `per_slave[j]` the
count of slave `j`; the worst rate is the largest ``\mathrm{Re}(\lambda_j - \lambda_\gamma)`` over every combination (also when none fails), with its
slave index and its monomial (exponents of the masters, then of their conjugates; `worst_text` spells it). The **horizon** is the time after which
the fastest-growing kept word has grown by a factor ``e``, ``1 / \mathrm{Re}(\lambda_j - \lambda_\gamma)`` (`Inf` when no word grows, also for a neutral
one, which grows at most linearly in time), and `horizon_periods` the same in periods ``2\pi/|\mathrm{Im}\,\lambda_1|`` of the first master. It says where a model that
is not admissible still follows a short record; it is not a bound on the error. `levels`: one set of slave indices per letter count, for a kernel with
different pairs per letter level (`nothing`: every slave at every level).
"""
function decay_condition(
        masters::AbstractVector, slaves::AbstractVector; joint_order::Integer,
        max_load_letters::Integer = 2, levels = nothing, tol::Real = 1.0e-9)
    ev(x) = x isa SpectralPair ? ComplexF64(x.λ) : ComplexF64(x)
    isempty(masters) && throw(ArgumentError("no master"))
    μ = ev.(masters)
    lv = vcat(μ, conj.(μ))
    nm = length(μ)
    q = Int(joint_order)
    L = Int(max_load_letters)
    swap(γ) = vcat(γ[(nm + 1):end], γ[1:nm])
    per = zeros(Int, length(slaves))
    wr = -Inf
    wj = 0
    wγ = Int[]
    for d in 1:(q - 1), γt in _compositions(d, 2nm)

        γ = collect(Int, γt)
        γ >= swap(γ) || continue                 # a monomial and its conjugate once (exponent order)
        sg = sum(γ[v] * lv[v] for v in 1:(2nm))
        for (j, s) in enumerate(slaves)
            λ = ev(s)
            e = real(λ - sg)
            nr = count(r -> r + d <= q && (levels === nothing || j in levels[r]), 1:L)
            nr == 0 && continue
            e > wr && (wr = e; wj = j; wγ = γ)
            e >= -tol * max(abs(λ), abs(sg)) && (per[j] += nr * (imag(λ) == 0 ? 1 : 2))
        end
    end
    n = sum(per; init = 0)
    hz = wr > tol * max(1.0, maximum(abs, lv)) ? 1 / wr : Inf                   # a neutral worst word has no exponential horizon
    txt = isempty(wγ) ? "" :
          join(
        ["z$(v <= nm ? v : string(v - nm, "̄"))^$(wγ[v])"
         for v in 1:(2nm) if wγ[v] > 0], "·")
    return (; count = n, admissible = n == 0, per_slave = per, worst_rate = wr,
        worst_slave = wj, worst_monomial = wγ, worst_text = txt,
        horizon = hz, horizon_periods = hz * abs(imag(μ[1])) / 2π)
end

@doc raw"""
    admissible_sets(followed, candidates; joint_order, max_load_letters = 2, slaves = nothing, max_added = length(candidates), tol = 1e-9) -> Vector{Vector{Int}}

The admissible master sets of a structure, as indices into `candidates` added to the `followed` pair(s): the sets for which
[`decay_condition`](@ref) counts zero, with every other candidate (or only those of `slaves`, indices into `candidates`, e.g. the kernel) a slave.
A set is admissible exactly when every slave decays faster than ``q - 1`` times the fastest master, so the sets are prefixes of the candidates by
decay rate (slowest first; a set that ends between two equal rates is not admissible) and only prefixes are tested; not every prefix is
admissible. A candidate with a real eigenvalue is a slave only. Sets of up to `max_added` added pairs.
"""
function admissible_sets(followed, candidates::AbstractVector; joint_order::Integer,
        max_load_letters::Integer = 2, slaves = nothing,
        max_added::Integer = length(candidates), tol::Real = 1.0e-9)
    ev(x) = x isa SpectralPair ? ComplexF64(x.λ) : ComplexF64(x)
    F = followed isa AbstractVector ? collect(ev.(followed)) : [ev(followed)]
    c = ev.(candidates)
    order = sortperm(c; by = real, rev = true)
    sl = slaves === nothing ? collect(eachindex(c)) : collect(Int, slaves)
    out = Vector{Int}[]
    for k in 0:min(Int(max_added), length(c))
        add = order[1:k]
        any(i -> imag(c[i]) == 0, add) && break                                     # a real mode cannot be a master
        rest = [i for i in sl if !(i in add)]
        (max_load_letters < 1 || joint_order < 2) && (push!(out, add); continue)
        fast = vcat(F, c[add])[argmin(real.(vcat(F, c[add])))]                       # the fastest master: the condition's strictest monomial is its (q − 1)th power
        all(
            j -> real(c[j]) - (joint_order - 1) * real(fast) <
                 -tol * max(abs(c[j]), (joint_order - 1) * abs(fast)),
            rest) && push!(out, add)
    end
    return out
end
