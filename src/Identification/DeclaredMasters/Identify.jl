# ───────────────────────────────────────────────────────────────────────────── the fit

"""
    identify(train; low, high, validation, pairs = 0:8, delays = :rule, T_rec = nothing, tol = 0.5, share = 0.01,
        share_by = :response, fallback = :validate, stage2 = :all, candidates = :spec, nests = :two_loads, joint_cap = 60,
        substeps = 4, sampling = :midpoint, gauge = 1, trim = nothing, real_words = 2, direct = Int[],
        returned = :best_validation, resonant_stage = false, fallback_keep = :rule, spec = TruncationSpec(), bound = :reject, extra_states = nothing, log = nothing) -> (; model, linear, resonant, mixed, final, stages, split, …)

The identification of Chapter 7: the fitted word parametrisation from records, in its four stages (Section 7.3, Identification
workflow), each minimising the free-run loss eq. (7.3) over its own coefficients from the model before it (Levenberg–Marquardt).
Every default is the method's choice (marked D1–D23 below); the keywords switch them.

0. `pairs` (CHOICES D16): an integer fixes the number of pairs; a collection is a grid, walked upwards: the linear blocks of
   each count (fitted on the stage-1 records, every pair a one-letter word) replace the current count only if the keep rule
   (Appendix C.3, Settings of the identification) accepts them on the validation records (`pairs_curve`; `pairs_at_edge` flags a choice
   at the end of the grid).
   The walk starts at no linear part, so every count is tested, the first one and zero included. Delay horizon `delays = :rule` ([`delay_rule`](@ref), D22).
1. linear blocks ([`identify_linear_part`](@ref), with up to `real_words` real modes and the direct term of the acceleration sensors
   `direct`, D12) on the low-amplitude records `low` and again on `high` (from the low rates), the split test (step 3 of Section 7.3)
   ([`split_test`](@ref), share of the response, D5/D21). Without low-amplitude records pass `trim = (; validation, lo, hi)`:
   the low fit from [`trim_fraction`](@ref) on `train`, the high rates from the linear start on the largest-norm third (D13).
   When no pair passes (D6, `fallback = :validate`): the pair of largest share is tried as a master with its resonant blocks and
   kept only if the keep rule (Appendix C.3) accepts it against the linear model on `validation` (`fallback` in the result);
   `:none` keeps the model linear, `:largest` makes that pair a master unconditionally (old). `fallback_keep = :rule` (default)
   decides that trial by the keep rule; an integer `k` keeps the tried master when its validation loss is lower than the
   linear model's on at least `k` validation records (3 of 4 on the tower).
2. the resonant blocks (step 4 of Section 7.3) of every master (`G`, own and cross), the linear part fixed, on every training record
   (`stage2 = :all`, D7; `:high` the high records only);
3. with `validation` given, `candidates = :spec` (default, D4): the readout blocks generated
   from the truncation specification `spec` ([`TruncationSpec`](@ref), [`spec_candidates`](@ref)); every block of a
   specification solved together (one least-squares solve); the nested specifications compared on the validation records, one
   cap raised at a time (`spec.search = :caps`, I1; `:degree` walks the whole degrees of `spec.ladder`), a larger one kept only if
   the keep rule accepts it (`levels` in the result). The older behaviour:
   `candidates = :default` ([`default_candidates`](@ref) with `nests`, D15) or `(words, blocks)`, one block at a time from
   zero, each kept by the keep rule ([`keep_block`](@ref)); `:none` skips the stage. `keep_rule = :raw` (default, the stored fits) or `:log`
   (the paired test on logarithms) is the rule of every such decision (pairs, fallback master, specification, blocks);
4. a joint refinement, capped at `joint_cap × (parameters)` residual evaluations (`60 n` by default, the settings table of
   Appendix C.3); with `candidates = :spec` the readout
   blocks are not refined by it but solved together again afterwards (they are linear in their coefficients); a failure of
   that re-solve is an error (stage 4 does not return readout coefficients fitted to the stage-3 dynamics).

`returned = :best_validation` (default) returns the stage of least validation loss (a truncation chosen on
the validation records; without validation records the joint refinement); `:last` (option) always the joint refinement. `sampling` (D2): `:midpoint` for a sampled smooth input, `:hit` for hits at sample times. Every record starts from rest
(D14). `master_choice = :walk` replaces the split test's thresholds and the fallback D6: the pairs in the
order of their share, each tried as a master with its resonant blocks fitted and kept by the keep rule against the masters
kept before it on `validation` (`master_walk`; `split_masters` = the split test's choice from the same run). `resonant_stage =
false` (default) skips stage 2: the resonant blocks start at zero and are fitted in the joint
refinement only; `true` is the separate stage of before. `bound` (D20): `:reject` refuses a step that makes a rate unstable, `:reflect` folds it. `extra_states` (D3a): the states beyond the pairs the linear start tries in order (`nothing`: 2, 4, 6, 8 as in Appendix C.3, or
0, 2, 4, 6 without real modes; not passed on to the trimming). The loss weights are `1/rms` of the noisy training readings (D17; [`test_error`](@ref) scores a prediction against clean
readings). A stage whose start does not run throws an error that names the stage.

This route chooses the number of masters itself, from the validation records. The thesis's results use the other route, with
the masters declared: [`identify_linear_start`](@ref), [`masters_by_share`](@ref), [`start_with_masters`](@ref) and one joint
[`refine`](@ref).
"""
function identify(train; low = nothing, high = nothing,
        validation = nothing, pairs = 0:8, delays = :rule,
        T_rec = nothing, tol::Real = 0.5, share::Real = 0.01,
        share_by::Symbol = :response, fallback::Symbol = :validate,
        stage2::Symbol = :all, candidates = :spec, nests::Symbol = :two_loads,
        joint_cap::Integer = 60, substeps::Integer = 4,
        sampling::Symbol = :midpoint, gauge::Integer = 1, trim = nothing, real_words::Integer = 2, direct = Int[],
        returned::Symbol = :best_validation, fallback_keep = :rule, spec::TruncationSpec = TruncationSpec(),
        bound::Symbol = :reject, extra_states = nothing, log = nothing,
        keep_rule::Symbol = :raw, master_choice::Symbol = :split, resonant_stage::Bool = false)
    ctx = _identify_context(train; low, high, validation, T_rec, fallback, sampling, gauge, substeps, trim, direct,
        bound, fallback_keep, log, keep_rule, master_choice, returned, stage2)
    # 0. the number of pairs on validation (D16)
    p, real_words, at_edge, pairs_curve = _choose_pair_count(ctx, pairs; delays, real_words, extra_states)
    # 1. the linear blocks on the low and the high records, and the split test
    q, lo_fit, hi_fit, trimmed = _linear_low_high(ctx, p; delays, real_words, extra_states)
    rows, masters, split_masters = _split_stage(ctx, lo_fit, hi_fit; tol, share, share_by)
    recs2 = stage2 === :all ? train : (high === nothing ? train : high)
    master_walk = NamedTuple[]
    if ctx.choice === :walk
        masters, rows, master_walk = _master_walk(ctx, lo_fit, rows, recs2, split_masters)
    end
    # D6: no pair passes → validation decides on the pair of largest share
    fb = nothing
    if ctx.choice === :split && isempty(masters) && fallback === :validate &&
       validation !== nothing && !isempty(rows)
        masters, fb = _fallback_master!(rows, ctx, lo_fit, recs2, masters)
    end
    # stages 1 and 2, then 3 (the readout blocks) and 4 (the joint refinement)
    m1, m2, stages, models = _linear_and_resonant_stages(ctx, lo_fit, masters, recs2; resonant_stage)
    m3, kept, levels = _readout_stage!(stages, models, ctx, m2; candidates, spec, nests)
    m4 = _joint_stage!(stages, models, ctx, m2, m3; candidates, joint_cap)
    ret = length(models)
    if returned === :best_validation && validation !== nothing
        vs = [isnan(s.validation) ? Inf : s.validation for s in stages]
        ret = argmin(vs)
    end
    ctx.say("returned: stage ", stages[ret].stage)
    return (; model = models[ret], returned_stage = stages[ret].stage,
        linear = m1, resonant = m2, mixed = m3, final = m4, stages,
        models, split = rows, low = lo_fit, high = hi_fit, kept, levels, trimmed,
        weights = ctx.S, pairs = p, pairs_curve, pairs_at_edge = at_edge,
        delays = q, fallback = fb, sampling = ctx.sampling, master_walk, split_masters, master_rule = ctx.choice)
end

# The steps of `identify`, in its order. `ctx` carries what every step reads: the records, the sensor weights `S`, the step
# `h`, the record length `Trec`, the stage-1 records `rec1`, the settings, and the two closures `say` (the log) and `keep`
# (the keep rule of Appendix C.3 of every decision).

# step 1: the keywords checked, and the context every later step reads
function _identify_context(train; low, high, validation, T_rec, fallback, sampling, gauge, substeps, trim, direct,
        bound, fallback_keep, log, keep_rule, master_choice, returned::Symbol = :best_validation, stage2::Symbol = :all)
    _check_bound(bound)
    # two switches went unchecked; a typo chose another branch with no word
    returned in (:best_validation, :last) ||
        throw(ArgumentError("returned = :best_validation or :last; got :$returned"))
    stage2 in (:all, :high) || throw(ArgumentError("stage2 = :all or :high; got :$stage2"))
    master_choice in (:split, :walk) ||
        throw(ArgumentError("master_choice = :split or :walk"))
    master_choice === :walk && validation === nothing &&
        throw(ArgumentError("master_choice = :walk needs validation records"))
    keep_rule in (:raw, :log) || throw(ArgumentError("keep_rule = :raw or :log"))
    say(x...) = log === nothing ? nothing : log(x...)
    (fallback_keep === :rule || fallback_keep isa Integer) ||
        throw(ArgumentError("fallback_keep = :rule or an integer k"))
    sampling = _sampling(sampling)
    direct = collect(Int, direct)
    fallback in (:validate, :none, :largest) ||
        throw(ArgumentError("fallback = :validate, :none or :largest"))
    S = sensor_weights(train)
    # one uniform step over train ∪ low ∪ high ∪ validation (the first training record's, as before)
    h = _record_step(reduce(vcat, [collect(x) for x in (train, low, high, validation) if x !== nothing]))
    Trec = T_rec === nothing ? maximum(r.t[end] - r.t[1] for r in train) : T_rec
    trim === nothing && low === nothing &&
        throw(ArgumentError("pass low and high records, or trim = (; validation)"))
    rec1 = trim === nothing ? low : train
    # the keep rule of every decision below (`keep_rule`): the stored rule on raw differences, or the paired test on logarithms
    vshares = (validation === nothing || keep_rule === :raw) ? nothing :
              record_shares(validation; sensor_weights = S)
    keep(em, ep) = Identification.keep_block(em, ep; rule = keep_rule, shares = vshares)
    return (; train, low, high, validation, S, h, Trec, rec1, sampling, gauge, substeps, trim, direct, bound,
        fallback, fallback_keep, choice = master_choice, say, keep)
end

# step 2 (D16): an integer fixes the number of pairs; a grid is walked upwards from no linear part, a larger count kept only if
# the keep rule accepts it on the validation records. Returns (p, real_words, at_edge, pairs_curve)
function _choose_pair_count(ctx, pairs; delays, real_words, extra_states)
    (; train, validation, S, h, rec1, sampling, direct, bound, say) = ctx
    pairs_curve = NamedTuple[]
    if pairs isa Integer
        p = Int(pairs)
        at_edge = false
    else
        validation === nothing &&
            throw(ArgumentError("a grid of pairs needs validation records"))
        grid = collect(Int, pairs)
        # a larger count replaces the current one only if the keep rule (Appendix C.3) accepts it on the validation records
        # (per-record losses of the linear blocks), as every other block is kept; ties go to the smaller count. The walk starts at no
        # linear part (the model that reads zero), so that every count of the grid is tested, the first one and zero included
        zeromodel = _linear_model(
            (; λ = ComplexF64[],
                A = zeros(ComplexF64, size(train[1].Y, 1), 0, size(train[1].path, 1) - 1)),
            h,
            sampling)
        cur = 0
        rw = 0
        ecur = record_losses(zeromodel, validation; sensor_weights = S)
        say("no linear part: validation loss ", sum(ecur))
        for pp in grid
            lin = try
                identify_linear_part(rec1; pairs = pp, delays, sensor_weights = S,
                    sampling, real_words, direct, bound, extra_states)
            catch err
                err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
                # the count is rejected as before, and the log says why
                say("pairs ", pp, ": the linear identification failed and the count is rejected: ", sprint(showerror, err))
                nothing
            end
            e = lin === nothing ? fill(Inf, length(validation)) :
                record_losses(_linear_model(lin, h, sampling), validation; sensor_weights = S)
            acc = all(isfinite, e) && ctx.keep(ecur, e).keep
            acc && (cur = pp; ecur = e; rw = real_words)
            push!(pairs_curve,
                (; pairs = pp, validation = sum(e),
                    real_words = lin === nothing ? 0 : length(lin.ρ),
                    accepted = acc, losses = copy(e)))
            say("pairs ", pp, ": linear validation loss ", sum(e), acc ? " (accepted)" : "")
        end
        p = cur
        real_words = rw
        at_edge = length(grid) > 1 && p == last(grid)
        say("pairs chosen ", p, at_edge ? " (AT THE EDGE of the grid)" : "")
    end
    return p, real_words, at_edge, pairs_curve
end

# step 3: the delay horizon, then the low and the high linear fits (by trimming, D13, or from the low and high records).
# Returns (q, lo_fit, hi_fit, trimmed)
function _linear_low_high(ctx, p; delays, real_words, extra_states)
    (; train, low, high, S, rec1, sampling, direct, bound, trim) = ctx
    q = _delays(delays, p, rec1)
    trimmed = nothing
    if trim !== nothing
        trimmed = trim_fraction(train, trim.validation; pairs = p, delays = q,
            lo = get(trim, :lo, 0.1), hi = get(trim, :hi, 1.0),
            sensor_weights = S, sampling, real_words, direct, bound)
        trimmed.fit === nothing &&
            throw(ArgumentError("stage 1 (trimming): no kept fraction gives a linear start"))
        lo_fit = trimmed.fit
        # the high-amplitude samples: the largest-norm third (D13, fixed)
        hi_keep = [.!k
                   for k in trim_samples(train; fraction = 2 / 3, delays = q, sensor_weights = S)]
        hi_fit = identify_linear_part(train; pairs = p, rates = lo_fit.λ, real_rates = lo_fit.ρ,
            sensor_weights = S, sampling, direct, bound)
        sub = _subspace(train, 2p, q; keep = hi_keep)
        cand = filter(λ -> imag(λ) > 1e-9, sub.rates)
        hi_fit = merge(hi_fit,
            (;
                λ = isempty(cand) ? hi_fit.λ :
                    ComplexF64[cand[argmin(abs.(imag.(cand) .- imag(x)))] for x in lo_fit.λ]))
    else
        lo_fit = identify_linear_part(low; pairs = p, delays = q, sensor_weights = S,
            sampling, real_words, direct, bound, extra_states)
        hi_fit = identify_linear_part(high; pairs = p, rates = lo_fit.λ, real_rates = lo_fit.ρ,
            sensor_weights = S, sampling, direct, bound)
    end
    return q, lo_fit, hi_fit, trimmed
end

# step 4: the split test (step 3 of Section 7.3). Returns (rows, masters, split_masters)
function _split_stage(ctx, lo_fit, hi_fit; tol, share, share_by)
    (; S, Trec, rec1, fallback, say) = ctx
    rows = split_test(lo_fit, hi_fit; T_rec = Trec, tol, share,
        fallback = fallback === :largest ? :largest : :none,
        records = rec1, sensor_weights = S, share_by)
    masters = [r.pair for r in rows if r.master]
    split_masters = copy(masters)
    say("split test: masters ",
        masters,
        "  ",
        [(r.pair, round(r.phase; sigdigits = 4),
             round(r.decay; sigdigits = 4), round(r.share; sigdigits = 3)) for r in rows])
    return rows, masters, split_masters
end

# a stage whose start does not run throws an error that names the stage
function _run_stage(name, args...; bound, kw...)
    try
        _stage(args...; bound, kw...)
    catch e
        throw(ErrorException("stage $name failed: " * sprint(showerror, e)))
    end
end

# step 5a, `master_choice = :walk`: the masters chosen as the pairs are, with no threshold: the pairs in the order of their share
# of the response, each promoted to a master with its resonant blocks fitted (a test, not a stage) and kept by the keep rule
# against the masters kept before it on the validation records; every pair is tried. Returns (masters, rows, master_walk)
function _master_walk(ctx, lo_fit, rows, recs2, split_masters)
    (; validation, S, h, gauge, substeps, sampling, bound, say) = ctx
    master_walk = NamedTuple[]
    nv = length(validation)
    ecur = record_losses(_from_linear(lo_fit, Int[], h; gauge, substeps, sampling),
        validation; sensor_weights = S)
    say("master walk: no master, validation loss ", sum(ecur))
    km = Int[]
    for j in sortperm([r.share for r in rows]; rev = true)
        trial = vcat(km, j)
        mt = try
            first(_stage(_from_linear(lo_fit, trial, h; gauge, substeps, sampling),
                (:G,), recs2, S, 0; bound))
        catch err
            err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
            say("master walk: pair ", j, ": the stage failed and the pair is rejected: ", sprint(showerror, err))   # S04-29
            nothing
        end
        et = mt === nothing ? fill(Inf, nv) :
             record_losses(mt, validation; sensor_weights = S)
        rule = all(isfinite, et) ? ctx.keep(ecur, et) :
               (; keep = false, gain = NaN, sd = NaN)
        push!(master_walk,
            (; pair = j, share = rows[j].share, trial = copy(trial),
                e_minus = sum(ecur) / nv, e_plus = sum(et) / nv,
                gain = rule.gain, sd = rule.sd, keep = rule.keep,
                losses_minus = copy(ecur), losses_plus = copy(et)))
        say("master walk: pair ", j, " (share ", round(rows[j].share; sigdigits = 3),
            "): ", sum(ecur), " -> ", sum(et), rule.keep ? " KEPT" : " rejected")
        rule.keep && (km = trial; ecur = et)
    end
    masters = sort(km)
    rows = [merge(r, (; master = r.pair in masters)) for r in rows]
    say("master walk: masters ", masters, " (split test: ", split_masters, ")")
    return masters, rows, master_walk
end

# step 5b, D6: no pair passes → the pair of largest share is tried as a master and kept by the keep rule (or by
# `fallback_keep::Integer`) against the linear model on the validation records. Marks the kept pair in `rows`.
# Returns (masters, fb)
function _fallback_master!(rows, ctx, lo_fit, recs2, masters)
    (; validation, S, h, gauge, substeps, sampling, bound, fallback_keep, say) = ctx
    qf = argmax([r.share for r in rows])
    mlin = _from_linear(lo_fit, Int[], h; gauge, substeps, sampling)
    mtry, _ = _run_stage("2 (fallback master)",
        _from_linear(lo_fit, [qf], h; gauge, substeps, sampling), (:G,), recs2, S, 0; bound)
    em = record_losses(mlin, validation; sensor_weights = S)
    ep = record_losses(mtry, validation; sensor_weights = S)
    rule = ctx.keep(em, ep)
    nfall = count(ep .< em)
    fallback_keep isa Integer &&
        (rule = merge(rule, (; keep = all(isfinite, ep) && nfall >= fallback_keep)))
    fb = (; pair = qf, keep = rule.keep, gain = rule.gain, sd = rule.sd,
        e_minus = sum(em) / length(em), e_plus = sum(ep) / length(ep),
        falls = nfall, of = length(em),
        losses_minus = em,
        losses_plus = ep,
        rule = fallback_keep isa Integer ?
               "falls on >= $(fallback_keep) of $(length(em))" : "the keep rule of Appendix C.3")
    if rule.keep
        masters = [qf]
        rows[qf] = merge(rows[qf], (; master = true, fallback_used = true))
    end
    say("no pair passes: pair ", qf, " tried as a master, ",
        rule.keep ? "KEPT" : "rejected", " ", fb)
    return masters, fb
end

_identify_vloss(ctx, m) = ctx.validation === nothing ? NaN :
                          simulation_loss(m, ctx.validation; sensor_weights = ctx.S)

# step 6: stage 1 (the linear model with its masters) and stage 2 (the resonant blocks, linear part fixed; `resonant_stage =
# false` skips it, G starts at zero and is fitted in the joint refinement only). Returns (m1, m2, stages, models)
function _linear_and_resonant_stages(ctx, lo_fit, masters, recs2; resonant_stage)
    (; train, S, h, gauge, substeps, sampling, bound, say) = ctx
    m1 = _from_linear(lo_fit, masters, h; gauge, substeps, sampling)
    stages = [(; stage = "linear", train = simulation_loss(m1, train; sensor_weights = S),
        validation = _identify_vloss(ctx, m1), nfev = lo_fit.lm.nfev)]
    models = Any[m1]
    say("stage 1: ", stages[end])
    if resonant_stage
        m2, sol2 = _run_stage("2 (resonant)", m1, (:G,), recs2, S, 0; bound)
        push!(stages,
            (; stage = "resonant", train = simulation_loss(m2, train; sensor_weights = S),
                validation = _identify_vloss(ctx, m2), nfev = sol2.nfev))
        push!(models, m2)
        say("stage 2: ", stages[end])
    else
        m2 = m1
        say("stage 2: skipped (resonant terms in the joint refinement only)")
    end
    return m1, m2, stages, models
end

# step 7: stage 3, the mixed and two-letter readout blocks, kept on validation: from the truncation specification (D4) or
# one block at a time. Pushes the stage onto `stages` and `models`. Returns (m3, kept, levels)
function _readout_stage!(stages, models, ctx, m2; candidates, spec, nests)
    (; train, validation) = ctx
    m3 = m2
    kept = NamedTuple[]
    levels = NamedTuple[]
    if validation !== nothing && candidates === :spec
        m3, levels = _readout_stage_spec!(stages, models, ctx, m2, spec)
    elseif validation !== nothing && candidates !== :none
        m3 = _readout_stage_blocks!(stages, models, kept, ctx, m2, candidates, nests)
    end
    return m3, kept, levels
end

function _readout_stage_spec!(stages, models, ctx, m2, spec)
    (; train, validation, S, say) = ctx
    # D4: the candidates from the truncation specification, every block of a specification solved
    # together, nested specifications compared on validation
    m3, levels = _nested_spec(m2, spec, train, validation, S; say, keep_block = ctx.keep)
    push!(stages,
        (; stage = "mixed", train = simulation_loss(m3, train; sensor_weights = S),
            validation = _identify_vloss(ctx, m3), nfev = 0))
    push!(models, m3)
    say("stage 3 (specification): ",
        isempty(levels) ? "no level" :
        join(
            [(haskey(l, :caps) ? "$(l.caps)" : "≤$(l.degree)") *
             ": $(l.blocks) $(l.keep ? "kept" : "rejected")" for l in levels],
            ", "))
    return m3, levels
end

function _readout_stage_blocks!(stages, models, kept, ctx, m2, candidates, nests)
    (; train, validation, S, bound, say) = ctx
    words, cands = candidates === :default ? default_candidates(m2; nests) : candidates
    m3 = _with(m2; words = vcat(m2.words, words))
    N = size(m3.Φ, 1)
    e_minus = record_losses(m3, validation; sensor_weights = S)
    for b in cands
        nb = length(m3.blocks) + 1
        trial = _with(m3; blocks = vcat(m3.blocks, b),
            coef = vcat(m3.coef, [zeros(ComplexF64, b.place === :W ? N : 1)]))
        trial, sol = try
            _stage(trial, (:coef,), train, S, 0; which = [nb], bound)
        catch err
            err isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()   # interrupts and programming errors are rethrown
            say("block ", nb, ": the stage failed and the block is rejected: ", sprint(showerror, err))   # S04-29
            (nothing, nothing)
        end
        trial === nothing && continue
        e_plus = record_losses(trial, validation; sensor_weights = S)
        rule = ctx.keep(e_minus, e_plus)
        push!(kept,
            (; block = b, keep = rule.keep, gain = rule.gain,
                sd = rule.sd, e_minus = sum(e_minus) / length(e_minus)))
        if rule.keep
            m3 = trial
            e_minus = e_plus
        end
    end
    push!(stages,
        (; stage = "mixed", train = simulation_loss(m3, train; sensor_weights = S),
            validation = _identify_vloss(ctx, m3), nfev = 0))
    push!(models, m3)
    say("stage 3: kept ", count(k -> k.keep, kept), " of ", length(kept))
    return m3
end

# step 8: stage 4, the joint refinement, capped at `joint_cap × (parameters)` residual evaluations (D11). With the
# specification's candidates the readout blocks are linear in their coefficients: they are eliminated (solved together again
# after the refinement) instead of refined by finite differences. Pushes the stage. Returns m4
function _joint_stage!(stages, models, ctx, m2, m3; candidates, joint_cap)
    (; train, S, direct, bound, say) = ctx
    groups = (:λ, :B, :Φ, :G, :μ, :A)
    (isempty(m3.blocks) || candidates === :spec) || (groups = (groups..., :coef))
    isempty(direct) || (groups = (groups..., :D))
    np = length(_pack(m3, groups))
    if np == 0
        m4, sol4 = m3, (; nfev = 0)
    else
        m4, sol4 = _run_stage("4 (joint)", m3, groups, train, S, 0; bound, maxfev = joint_cap * np)
    end
    if candidates === :spec && length(m4.blocks) > length(m2.blocks)
        m4 = try
            _solve_readout(m4, (length(m2.blocks) + 1):length(m4.blocks), train)
        catch e
            e isa InterruptException && rethrow()
            throw(ErrorException("identify, stage 4 (joint): the readout blocks' re-solve failed: " *
                                 sprint(showerror, e)))
        end
    end
    push!(stages,
        (; stage = "joint", train = simulation_loss(m4, train; sensor_weights = S),
            validation = _identify_vloss(ctx, m4), nfev = sol4.nfev))
    push!(models, m4)
    say("stage 4: ", stages[end])
    return m4
end

"""The old name of [`identify`](@ref), kept for old scripts; not exported."""

"""
    test_error(model, record; clean = record.C, weights, start = 0) -> e

The test error of CHOICES D17: the model's free run from rest along the record's input against the clean readings `clean`,
weighted by `weights` (the loss weights `S` from the noisy training readings), as a relative rms over the samples after `start`,
`‖S(ŷ − y_clean)‖ / ‖S y_clean‖`. `Inf` when the free run fails.
"""
function test_error(
        m::IdentifiedModel, r; clean = r.C, weights, start::Integer = 0)
    Ŷ = simulate(m, r.path)
    Ŷ === nothing && return Inf
    s = start + 1
    return norm(((Ŷ .- clean) .* weights)[:, s:end]) / norm((clean .* weights)[:, s:end])
end

# ───────────────────────────────────────────────────────────────────────────── the backbone

"""
    backbone(model, j, r; others = zeros) -> (; ω, ζ)

The identified backbone of master `j` (the backbone of step 4, Section 7.3): with `|z_m|² = r_m²/4`,

    ω_j(r) = Im λ_j + Σ_m Im G_jm r_m²/4,    ζ_j(r) ω_j(r) = −Re λ_j − Σ_m Re G_jm r_m²/4,

at the amplitudes `r` of master `j` (a vector), the other masters at `others` (default zero). `r` is in the units that fix each
master's shape (the gauge `Φ[gauge, j] = 1/√2`).
"""
function backbone(m::IdentifiedModel, j::Integer, r::AbstractVector; others = zeros(_nm(m)))
    ω = similar(r, Float64)
    ζ = similar(r, Float64)
    for (i, a) in enumerate(r)
        rr = collect(Float64, others)
        rr[j] = a
        s = m.λ[j] + sum(m.G[j, q] * rr[q]^2 / 4 for q in 1:_nm(m))
        ω[i] = imag(s)
        ζ[i] = -real(s) / imag(s)
    end
    return (; r = collect(r), ω, ζ)
end

# ───────────────────────────────────────────────────────────────────────────── the one-step residual (I6)

"""
    one_step_residual(model, records; sensor_weights) -> ε

The discrete form of the invariance error on records: at every sample the master state is fitted to
that reading (least squares on the shape for the linear chart, then Gauss–Newton through the whole reading map,
`least_squares_start`), advanced one step by the model along the recorded increment and read; `ε` is the squared relative
error of those one-step readings against the next readings, weighted by `S` as eq. (7.3). The words are the free run of the
recorded input (they have no state to fit).
"""
function one_step_residual(m::IdentifiedModel, records; sensor_weights = sensor_weights(records))
    S = sensor_weights
    nm = _nm(m)
    L = size(m.B, 2)
    N = size(m.Φ, 1)
    num = 0.0
    den = 0.0
    words_only = _with(m; λ = ComplexF64[], B = zeros(ComplexF64, 0, L),
        Φ = zeros(ComplexF64, N, 0), G = zeros(ComplexF64, 0, 0),
        blocks = IdentificationBlock[], coef = Vector{ComplexF64}[], words = WordSpec[])
    masters_only = _with(m; μ = ComplexF64[], A = zeros(ComplexF64, N, 0, L), D = zero(m.D))
    nonlinear = !(isempty(m.blocks) && all(iszero, m.G))
    Mz = hcat(2 .* real.(m.Φ), -2 .* imag.(m.Φ)) .* S
    for r in records
        n = size(r.path, 2)
        Yw = simulate(words_only, r.path)
        ZW = _word_values(m.words, r.path, m.h, m.sampling)
        for i in 1:n                                         # sample i (1-based) → sample i + 1
            target = r.Y[:, i] .- Yw[:, i]
            x = Mz \ (target .* S)
            if nonlinear
                read0(xx) = (
                    Y1 = simulate(masters_only, zeros(1 + L, 0);
                        z0 = complex.(xx[1:nm], xx[(nm + 1):end]), Zw = ZW[:, i:i]);
                    Y1 === nothing ? nothing : Y1)
                # the reading map without the step's kick: under :hit the reading at i already holds interval i's increment
                x = least_squares_start(read0, x, reshape(target, :, 1); weights = S)
            end
            if m.sampling === :hit
                p2 = hcat(vcat(r.path[1:1, i], zeros(L)),
                    i < n ? r.path[:, i + 1] : vcat(r.path[1:1, i], zeros(L)))
                Y2 = simulate(masters_only, p2; z0 = complex.(x[1:nm], x[(nm + 1):end]),
                    Zw = hcat(ZW[:, i], ZW[:, i + 1], ZW[:, i + 1]))
            else
                Y2 = simulate(masters_only, r.path[:, i:i];
                    z0 = complex.(x[1:nm], x[(nm + 1):end]), Zw = ZW[:, i:(i + 1)])
            end
            Y2 === nothing && return Inf
            ŷ = Y2[:, 2] .+ Yw[:, i + 1]
            num += sum(abs2, (ŷ .- r.Y[:, i + 1]) .* S)
            den += sum(abs2, r.Y[:, i + 1] .* S)
        end
    end
    return num / den
end
