# ───────────────────────────────────────────────────────────────────────────── stage 3 candidates and the keep rule

"""
    default_candidates(model; degree = 3, nests = :two_loads) -> (words, blocks)

The mixed and two-letter blocks Stage 3 tries, in the triangular order (by degree in the masters, letter-free before letters):
the other master monomials `z^γ` of degree 2 … `degree` in `W` (one of each conjugate pair); the mixed blocks `z_j Z_(lμ)` in `W`
at every master rate; the load multiplying the master, `z_j ΔX^l` in `R` (`R^l_{e_j,∅}`); the two-letter products
`Z_(lμ_j) Z_(l'μ_m)` in `W`; the nests `Z_(lμ_j, l'μ_m)` in `W` (CHOICES D15: `nests = :two_loads` for two different loads
l ≠ l', in both orders — a product is symmetric in the two loads, a nest carries their order; `:all` also l = l'; `:none`);
and the drift `Z_(lμ_m)` in `R` of every master.
"""
function default_candidates(m::IdentifiedModel; degree::Integer = 3, nests::Symbol = :two_loads)
    nests in (:two_loads, :all, :none) ||
        throw(ArgumentError("nests = :two_loads, :all or :none"))
    nm = _nm(m)
    L = size(m.B, 2)
    N = size(m.Φ, 1)
    words = WordSpec[]
    blocks = IdentificationBlock[]
    nm == 0 && return words, blocks
    rates = m.λ
    for l in 1:L, j in 1:nm

        push!(words, WordSpec(:one, l, rates[j]))
    end
    one_idx(l, j) = (l - 1) * nm + j
    # degree in the masters first
    for p in 2:degree
        seen = Set{Vector{Int}}()
        for e in all_multiindices_up_to(2nm, p).exponents
            γ = collect(Int, e)
            sum(γ) == p || continue
            γc = vcat(γ[(nm + 1):end], γ[1:nm])
            (γc in seen) && continue
            push!(seen, γ)
            push!(blocks, IdentificationBlock(:W, 0, γ, 0, 0))
        end
    end
    ej(j) = (γ = zeros(Int, 2nm); γ[j] = 1; γ)
    # one letter
    for l in 1:L, j in 1:nm, i in 1:nm
        push!(blocks, IdentificationBlock(:W, 0, ej(i), one_idx(l, j), 0))
    end
    for l in 1:L, j in 1:nm

        push!(blocks, IdentificationBlock(:R, j, ej(j), 0, l))
    end
    # two letters
    for l in 1:L, l2 in l:L, a in 1:nm, b in 1:nm
        (l == l2 && b < a) && continue
        push!(words, WordSpec(:product, one_idx(l, a), one_idx(l2, b)))
        push!(blocks, IdentificationBlock(:W, 0, zeros(Int, 2nm), length(words), 0))
    end
    if nests !== :none
        for l in 1:L, l2 in 1:L, a in 1:nm, b in 1:nm      # the inner word Z_(lμ_a), the outer letter l2 at rate μ_b
            (l == l2 && nests === :two_loads) && continue
            push!(words, WordSpec(:nest, one_idx(l, a), l2, rates[b]))
            push!(blocks, IdentificationBlock(:W, 0, zeros(Int, 2nm), length(words), 0))
        end
    end
    for l in 1:L, j in 1:nm, a in 1:nm
        push!(blocks, IdentificationBlock(:R, j, zeros(Int, 2nm), one_idx(l, a), 0))
    end
    return words, blocks
end

"""
    TruncationSpec(; weights, word_degree = 2, letter_cap, master_degree = 3, monomial_cap, rates, zero_rate = true,
        time_weight = 0, ladder = [1, 2, 3], search = :caps, lookahead = -1, memory_limit = 2e9,
        drop_dependent = false)

The truncation of the fitted parametrisation's further blocks (D4), the same kind of
specification the reduction takes: a weight per letter (`weights`, default 1 for every load letter; `time_weight > 0` adds the
time letter with that weight), the largest weighted degree of a word (`word_degree`), optionally a cap on the occurrences of each
letter in a word (`letter_cap`, empty = none), the largest degree of a master monomial (`master_degree`) and optionally a cap on the
word degree that multiplies a master monomial of each degree (`monomial_cap[p]`; empty = none). The words are generated, not
listed: every one-letter word, every nest of a word in a letter and every product of two words up to the weighted degree, each word
ending at a rate of the set `R` = the rates of the identified linear part (masters and words) ∪ `rates` (the user's, e.g. when the
records have no linear part) ∪ {0} (`zero_rate`: the word without memory decay, the iterated integral, the μ → 0 end of the
convolution words). A readout block `z^γ Z_w` has the degree `|γ| + deg w`; `ladder` lists the nested specifications compared
on validation: all blocks of degree ≤ D, D in `ladder`. The linear part is not left out: at master degree 0 every
one-letter word at every rate of `R`, the masters' rates included, is a candidate block of degree 1.

`search = :caps` (default, I1): instead of whole degrees, each step raises ONE cap by one, the
largest number of occurrences of one letter in a word or the largest degree of the master monomials, from the linear model up
to the limits above (`word_degree`, `letter_cap`, `master_degree`, joint degree `maximum(ladder)`); every candidate step is
solved together and judged by the keep rule, the best kept one on validation is taken. A round in which no step is kept ends the
search (`lookahead = 0`); `lookahead = n` first goes on from the best unkept step for n rounds in a row, the accepted model
unchanged and every later step still judged against it; `lookahead = -1` (default) goes on until every cap is at its limit. Reason:
a response that needs every letter at degree K (an area law of K = 2 in two letters) is several raises away from any truncation that
carries part of it, and no rule known before the fit says how many (measured on the swimmer: with the stop after one unkept round,
draw 2 ends at 1.0). The look-ahead is bounded by the sum of the caps. A step whose solve is estimated above `memory_limit` bytes is skipped and logged.
`search = :degree`: the ladder of whole degrees.
`drop_dependent = true` (option): a product of two one-letter words whose rates sum to a rate of the set is left out: by the shuffle
identity it equals the sum of two nested words that are generated anyway, so no reading is lost.
"""
Base.@kwdef struct TruncationSpec
    weights::Vector{Int} = Int[]
    word_degree::Int = 2
    letter_cap::Vector{Int} = Int[]
    master_degree::Int = 3
    monomial_cap::Dict{Int, Int} = Dict{Int, Int}()
    rates::Vector{ComplexF64} = ComplexF64[]
    zero_rate::Bool = true
    time_weight::Int = 0
    ladder::Vector{Int} = [1, 2, 3]
    search::Symbol = :caps
    lookahead::Int = -1
    memory_limit::Float64 = 2e9
    drop_dependent::Bool = false
end

"""
    spec_candidates(model, spec::TruncationSpec) -> (words, blocks, degrees)

Every readout block `z^γ Z_w` the specification allows (see [`TruncationSpec`](@ref)), generated from the letters, the rate set
and the degrees; `degrees[b]` is the block's degree `|γ| + deg w`. Word indices refer to `vcat(model.words, words)`. For a master
monomial alone (`w = ∅`) one of each conjugate pair is kept (the readout takes `2 Re`); the constant and the linear part
(`|γ| = 1` alone) are not candidates.
"""
function spec_candidates(m::IdentifiedModel, spec::TruncationSpec)
    nm = _nm(m)
    L = size(m.B, 2)
    off = length(m.words)
    letters = vcat(spec.time_weight > 0 ? [0] : Int[], collect(1:L))
    wt(l) = l == 0 ? spec.time_weight : (isempty(spec.weights) ? 1 : spec.weights[l])
    cap(l) = (l == 0 || isempty(spec.letter_cap)) ? typemax(Int) : spec.letter_cap[l]
    R = unique(vcat(m.λ, m.μ, spec.rates, spec.zero_rate ? [0.0im] : ComplexF64[]))
    words = WordSpec[]
    deg = Int[]
    cnt = Vector{Vector{Int}}()
    ok(c) = all(c[i] <= cap(letters[i]) for i in eachindex(letters))
    lidx(l) = findfirst(==(l), letters)
    K = spec.word_degree
    for l in letters, μ in R

        wt(l) <= K || continue
        c = zeros(Int, length(letters))
        c[lidx(l)] = 1
        ok(c) || continue
        push!(words, WordSpec(:one, l, μ))
        push!(deg, wt(l))
        push!(cnt, c)
    end
    for k in 2:K
        n0 = length(words)
        for a in 1:n0, l in letters                                   # nests of a word in a letter

            deg[a] + wt(l) == k || continue
            c = copy(cnt[a])
            c[lidx(l)] += 1
            ok(c) || continue
            for μ in R
                push!(words, WordSpec(:nest, off + a, l, μ))
                push!(deg, k)
                push!(cnt, c)
            end
        end
        for a in 1:n0, b in a:n0                                      # products of two words

            deg[a] + deg[b] == k || continue
            c = cnt[a] .+ cnt[b]
            ok(c) || continue
            spec.drop_dependent && words[a].kind === :one && words[b].kind === :one &&
                any(μ -> abs(μ - words[a].μ - words[b].μ) <= 1e-12 * (1 + abs(μ)), R) &&
                continue
            push!(words, WordSpec(:product, off + a, off + b))
            push!(deg, k)
            push!(cnt, c)
        end
    end
    blocks = IdentificationBlock[]
    degrees = Int[]
    mcap(p) = p == 0 ? K : get(spec.monomial_cap, p, K)
    for p in 0:min(spec.master_degree, nm == 0 ? 0 : spec.master_degree)
        γs = Vector{Int}[]
        if p == 0
            push!(γs, zeros(Int, 2nm))
        else
            for e in all_multiindices_up_to(2nm, p).exponents
                γ = collect(Int, e)
                sum(γ) == p || continue
                push!(γs, γ)
            end
        end
        for γ in γs
            if p >= 2                                                 # the master monomial alone: one of each conjugate pair
                γc = vcat(γ[(nm + 1):end], γ[1:nm])
                if !(γc in [b.γ for (b, d) in zip(blocks, degrees) if b.word == 0])
                    push!(blocks, IdentificationBlock(:W, 0, γ, 0, 0))
                    push!(degrees, p)
                end
            end
            for (i, d) in enumerate(deg)
                d <= mcap(p) || continue
                push!(blocks, IdentificationBlock(:W, 0, γ, off + i, 0))
                push!(degrees, p + d)
            end
        end
    end
    return words, blocks, degrees
end

# The readout blocks `which` of `m` solved together: their coefficients by ONE least-squares solve of the training readings minus
# the rest of the model's readout (a readout block does not change the masters: the readings are linear in its coefficient,
# 2 Re(c f) = 2 Re c Re f − 2 Im c Im f), every sensor its own right-hand side (the weights S scale a sensor's rows only).
function _solve_readout(m, which, records)
    isempty(which) && return m
    keep = setdiff(1:length(m.blocks), which)
    base = _with(m; blocks = m.blocks[keep], coef = m.coef[keep])
    N = size(m.Φ, 1)
    nm = _nm(m)
    X = Matrix{Float64}[]
    T = Matrix{Float64}[]
    for r in records
        n = size(r.path, 2)
        zs = zeros(ComplexF64, nm, n + 1)
        Yb = simulate(base, r.path; zout = zs)
        Yb === nothing && throw(ErrorException("the readout solve: the free run fails"))
        Zw = _word_values(m.words, r.path, m.h, m.sampling)
        F = zeros(ComplexF64, n + 1, length(which))
        for (c, b) in enumerate(which), k in 1:(n + 1)

            bl = m.blocks[b]
            F[k, c] = _mono(bl.γ, view(zs, :, k)) * (bl.word == 0 ? 1.0 : Zw[bl.word, k])
        end
        push!(X, hcat(2 .* real.(F), -2 .* imag.(F)))
        push!(T, permutedims(r.Y .- Yb))
    end
    Xa = reduce(vcat, X)
    Ta = reduce(vcat, T)
    nz = [j for j in 1:size(Xa, 2) if any(!iszero, view(Xa, :, j))]
    C = zeros(size(Xa, 2), N)
    isempty(nz) || (C[nz, :] = first(solve_least_squares(Xa[:, nz], Ta; diagnostics = false)))
    coef = copy(m.coef)
    nb = length(which)
    for (c, b) in enumerate(which)
        coef[b] = ComplexF64[complex(C[c, i], C[nb + c, i]) for i in 1:N]
    end
    return _with(m; coef)
end

# The acceptance: the nested specifications of `spec.ladder` (all readout blocks of degree ≤ D), each solved together from the
# model `m`; a larger specification replaces the current one only if the keep rule (Appendix C.3) accepts it on the validation
# records (it lowers the validation loss by more than its scatter). A rejected level is skipped, not the end of the walk: the lowest
# degree that carries the response is not known before the fit (a response even in the input has no degree-1 part), and each
# larger level still has to beat the accepted one. The walk ends when a level has more coefficients than samples (every larger
# level contains it) or at the end of the ladder.
function _nested_spec(
        m, spec, train, validation, S; say = (x...) -> nothing, keep_block = keep_block)
    spec.search === :caps &&
        return _cap_search(m, spec, train, validation, S; say, keep_block)
    spec.search === :degree || throw(ArgumentError("search = :caps or :degree"))
    words, blocks, degrees = spec_candidates(m, spec)
    mw = _with(m; words = vcat(m.words, words))
    cur = mw
    ecur = record_losses(cur, validation; sensor_weights = S)
    levels = NamedTuple[]
    nprev = -1
    for D in spec.ladder
        sel = [b for (b, d) in zip(blocks, degrees) if d <= D]
        length(sel) == nprev && continue
        nprev = length(sel)
        N = size(m.Φ, 1)
        # a specification with at least as many real coefficients per sensor as training samples has no unique solve: not tried
        nsamp = sum(size(r.path, 2) + 1 for r in train)
        if 2length(sel) >= nsamp
            push!(levels,
                (; degree = D, blocks = length(sel), keep = false, gain = NaN,
                    sd = NaN, e_minus = sum(ecur) / length(ecur), e_plus = NaN,
                    round = D, raised = "joint order",
                    caps = [D],
                    taken = false,
                    note = "skipped: more coefficients than samples ($nsamp); estimated $(round_(_readout_bytes(length(sel), nsamp) / 1e9)) GB"))
            say("specification degree ≤ ", D, ": ", length(sel),
                " blocks, more coefficients than samples (",
                nsamp, "): not tried, estimated ",
                round_(_readout_bytes(length(sel), nsamp) / 1e9), " GB")
            break
        end
        if _readout_bytes(length(sel), nsamp) > spec.memory_limit
            push!(levels,
                (; degree = D, blocks = length(sel), keep = false, gain = NaN,
                    sd = NaN, e_minus = sum(ecur) / length(ecur), e_plus = NaN,
                    round = D, raised = "joint order",
                    caps = [D],
                    taken = false,
                    note = "skipped: estimated $(round_(_readout_bytes(length(sel), nsamp) / 1e9)) GB, above $(round_(spec.memory_limit / 1e9)) GB"))
            say("specification degree ≤ ", D, ": ",
                length(sel), " blocks SKIPPED, estimated ",
                round_(_readout_bytes(length(sel), nsamp) / 1e9),
                " GB, above ", round_(spec.memory_limit / 1e9), " GB")
            break
        end
        _readout_bytes(length(sel), nsamp) > spec.memory_limit / 10 && GC.gc()
        trial = _with(mw; blocks = vcat(m.blocks, sel),
            coef = vcat(m.coef, [zeros(ComplexF64, N) for _ in sel]))
        trial = try
            _solve_readout(trial, (length(m.blocks) + 1):length(trial.blocks), train)
        catch err
            err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
            nothing
        end
        e = trial === nothing ? fill(Inf, length(validation)) :
            record_losses(trial, validation; sensor_weights = S)
        rule = all(isfinite, e) ? keep_block(ecur, e) :
               (; keep = false, gain = -Inf, sd = NaN)
        push!(levels,
            (; degree = D, blocks = length(sel),
                keep = rule.keep, gain = rule.gain, sd = rule.sd,
                e_minus = sum(ecur) / length(ecur), e_plus = sum(e) / length(e), round = D, raised = "joint order",
                caps = [D], taken = rule.keep, note = "",
                losses_minus = copy(ecur), losses_plus = copy(e)))
        say("specification degree ≤ ", D, ": ", length(sel), " blocks, validation ",
            sum(e) / length(e), rule.keep ? " (kept)" : " (rejected)")
        rule.keep || continue
        cur = trial
        ecur = e
    end
    return cur, levels
end

# The peak memory of `_solve_readout` with `nb` blocks on `nsamp` samples, in bytes: the complex columns (16 bytes; as real columns
# 2 × 8) times the copies held at once. Every sensor is a right-hand side of the same columns, so the number of sensors does not
# enter. READOUT_COPIES: the larger of two measured factors, 7.4 and 5.3.
const READOUT_COPIES = 7.4
_readout_bytes(nb, nsamp) = READOUT_COPIES * 16.0 * nb * nsamp

# I1: the search over nested, non-uniform truncations. State: one cap per letter (occurrences in a word) and
# the degree of the master monomials. See [`TruncationSpec`](@ref), `search = :caps`.
function _cap_search(
        m, spec, train, validation, S; say = (x...) -> nothing, keep_block = keep_block)
    spec.time_weight == 0 ||
        throw(ArgumentError("search = :caps has no cap for the time letter; use search = :degree"))
    L = size(m.B, 2)
    N = size(m.Φ, 1)
    K = spec.word_degree
    nm = _nm(m)
    Dmax = maximum(spec.ladder; init = 0)
    top(l) = min(K ÷ (isempty(spec.weights) ? 1 : spec.weights[l]),
        isempty(spec.letter_cap) ? K : spec.letter_cap[l])
    tops = vcat([top(l) for l in 1:L], nm == 0 ? 0 : spec.master_degree)
    patience = spec.lookahead < 0 ? typemax(Int) : spec.lookahead
    nsamp = sum(size(r.path, 2) + 1 for r in train)
    function candidates(c)                                          # the blocks of a state (caps of the letters…, master degree)
        sp = TruncationSpec(; weights = spec.weights, word_degree = K,
            letter_cap = c[1:L], master_degree = c[end],
            monomial_cap = spec.monomial_cap, rates = spec.rates, zero_rate = spec.zero_rate,
            ladder = spec.ladder, drop_dependent = spec.drop_dependent)
        w, b, d = spec_candidates(m, sp)
        return w, [x for (x, dd) in zip(b, d) if dd <= Dmax]
    end
    cur = m
    ecur = record_losses(m, validation; sensor_weights = S)
    levels = NamedTuple[]
    caps = zeros(Int, L + 1)
    nb0 = 0
    missed = 0
    round = 0
    while true
        round += 1
        tried = Any[]
        for i in 1:(L + 1)
            c = copy(caps)
            w = WordSpec[]
            bl = IdentificationBlock[]
            while c[i] < tops[i]                                    # a raise that adds no block is raised again
                c[i] += 1
                w, bl = candidates(c)
                length(bl) > nb0 && break
            end
            length(bl) > nb0 || continue
            any(l -> l.caps == c && l.round < round, levels) && continue       # already tried from another state
            name = i <= L ? "letter $i" : "masters"
            nb = length(bl)
            note = ""
            if 2nb >= nsamp
                note = "more coefficients than samples ($nsamp)"
            elseif _readout_bytes(nb, nsamp) > spec.memory_limit
                note = "estimated $(round_(_readout_bytes(nb, nsamp) / 1e9)) GB, above $(round_(spec.memory_limit / 1e9)) GB"
            end
            if note != ""
                push!(levels,
                    (; degree = sum(c), blocks = nb, keep = false, gain = NaN,
                        sd = NaN, e_minus = sum(ecur) / length(ecur),
                        e_plus = NaN, round, raised = name, caps = c,
                        taken = false, note = "skipped: " * note))
                say("search round ", round, ": ", name, " -> caps ",
                    c, ", ", nb, " blocks SKIPPED, ", note)
                continue
            end
            _readout_bytes(nb, nsamp) > spec.memory_limit / 10 && GC.gc()     # the columns of the step before are not held
            trial = _with(m; words = vcat(m.words, w), blocks = vcat(m.blocks, bl),
                coef = vcat(m.coef, [zeros(ComplexF64, N) for _ in bl]))
            trial = try
                _solve_readout(trial, (length(m.blocks) + 1):length(trial.blocks), train)
            catch err
                err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
                nothing
            end
            e = trial === nothing ? fill(Inf, length(validation)) :
                record_losses(trial, validation; sensor_weights = S)
            rule = all(isfinite, e) ? keep_block(ecur, e) :
                   (; keep = false, gain = -Inf, sd = NaN)
            push!(levels,
                (; degree = sum(c), blocks = nb, keep = rule.keep, gain = rule.gain,
                    sd = rule.sd, e_minus = sum(ecur) / length(ecur),
                    e_plus = sum(e) / length(e), round, raised = name, caps = c, taken = false, note = "",
                    losses_minus = copy(ecur), losses_plus = copy(e)))
            say("search round ", round, ": ", name, " -> caps ", c,
                ", ", nb, " blocks, validation ", sum(e) / length(e),
                rule.keep ? " (kept)" : " (rejected)")
            push!(tried, (; keep = rule.keep, e, mean = sum(e) / length(e),
                trial, c, nb, at = length(levels)))
        end
        kept = filter(t -> t.keep, tried)
        finite = filter(t -> isfinite(t.mean), tried)
        if !isempty(kept)
            t = kept[argmin([x.mean for x in kept])]
            cur = t.trial
            ecur = t.e
            missed = 0
            levels[t.at] = merge(levels[t.at], (; taken = true))
            say("search round ", round, ": taken caps ", t.c)
        else
            (missed < patience && !isempty(finite)) || break
            t = finite[argmin([x.mean for x in finite])]
            missed += 1
            say("search round ", round, ": no step kept; looks on from caps ",
                t.c, " (", missed, " in a row)")
        end
        caps = t.c
        nb0 = t.nb
    end
    return cur, levels
end
round_(x) = round(x; digits = 2)

"""
    keep_block(e_minus, e_plus; rule = :raw, shares = nothing, keep_factor = 2) -> (; keep, gain, sd)

The keep rule (Appendix C.3) on the validation records' losses before (`e_minus`) and after (`e_plus`) a step.
`rule = :raw` (default): with `Δ_r = e⁻(r) − e⁺(r)`, keep when `mean Δ > 2 sd(Δ)/√N` and `mean Δ > 0`: the step lowers the
validation loss by more than twice its standard error over the N records (a heuristic on the validation records). The 1 % floor
of before (`mean Δ > 0.01 mean e⁻`) is gone: it decided none of 290 logged decisions.
`rule = :log` (option): a paired test on the logarithms, `Δ_r = log e⁻(r) − log e⁺(r)` (the losses are relative errors
that span decades across records, so a gain is a factor): keep when `mean Δ > t_{0.95,N−1} sd(Δ)/√N` (Student's one-sided
quantile, `student_t95`; with one record: `Δ > 0`) and the pooled validation loss `Σ_r shares[r] e(r)` falls
(`shares[r]` = the record's part of the weighted response, `record_shares`; `nothing`: equal parts).
`keep_factor = 2`: the multiple of the standard error the gain must exceed under `rule = :raw`.
"""
function keep_block(em, ep; rule::Symbol = :raw, shares = nothing, keep_factor::Real = 2)
    n = length(em)
    if rule === :raw
        Δ = em .- ep
        g = sum(Δ) / n
        sd = n > 1 ? sqrt(sum(abs2, Δ .- g) / (n - 1)) : 0.0
        return (; keep = g > keep_factor * sd / sqrt(n) && g > 0, gain = g, sd)
    end
    rule === :log || throw(ArgumentError("keep rule = :raw or :log"))
    Δ = log.(max.(em, floatmin())) .- log.(max.(ep, floatmin()))
    g = sum(Δ) / n
    sd = n > 1 ? sqrt(sum(abs2, Δ .- g) / (n - 1)) : 0.0
    p = shares === nothing ? fill(1 / n, n) : shares
    pm = sum(p .* em)
    pp = sum(p .* ep)
    return (; keep = g > (n > 1 ? student_t95(n - 1) : 0.0) * sd / sqrt(n) && pm - pp > 0,
        gain = g, sd)
end

"""`student_t95(ν)`: the 0.95 quantile of Student's t with `ν` degrees of freedom (table to 30, then Cornish–Fisher from the normal's 1.6449)."""
function student_t95(ν::Integer)
    ν >= 1 || throw(ArgumentError("degrees of freedom ≥ 1"))
    tab = (6.3138, 2.9200, 2.3534, 2.1318, 2.0150, 1.9432, 1.8946, 1.8595,
        1.8331, 1.8125, 1.7959, 1.7823, 1.7709, 1.7613, 1.7531,
        1.7459, 1.7396, 1.7341, 1.7291, 1.7247, 1.7207, 1.7171, 1.7139,
        1.7109, 1.7081, 1.7056, 1.7033, 1.7011, 1.6991, 1.6973)
    ν <= 30 && return tab[ν]
    z = 1.6448536
    return z + (z^3 + z) / (4ν) + (5z^5 + 16z^3 + 3z) / (96ν^2)
end

"""`record_shares(records; sensor_weights)`: each record's part of the weighted response `Σ_k ‖S y_k‖²` (the weights of the pooled loss)."""
function record_shares(records; sensor_weights)
    w = [sum(abs2, sensor_weights .* r.Y) for r in records]
    return w ./ sum(w)
end

