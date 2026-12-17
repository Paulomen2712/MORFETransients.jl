# IdentifyDeclaredMasters.jl: the identification with the masters declared (Chapter 7, Data-Driven Identification; used in Chapter 8
# for the beam under the hammer, and for the beam over the electrode, which is not in the thesis), shared by those examples. One
# fit of one draw:
#   1. the draw: the training and validation records split at random (MersenneTwister(2026112800 + d)) from the pool, the
#      strong records always training; noise of 1 % of each readout's rms added (MersenneTwister(2026112900 + d));
#   2. the linear start (the package's identify, stage 1, with the number of pairs p fixed): a linear fit on the low third of
#      the training records by peak (for the electrode beam, the trimmed branch: the kept fraction of the readings), its rates
#      refitted on the high third, and the pairs ordered by their share of the response on the training records
#      (split_test, share_by = :response); stored once per (p, d);
#   3. the start model with the m first pairs of that order as masters (start_with_masters), and one joint refinement of all its
#      parameters (refine, bound = :reject, at most cap function evaluations per parameter). A refinement that ends above the
#      loss of the stored fit with one master fewer (written with m masters), or because its steps were refused, or at its cap, goes on (the package's
#      `refine`); the fit file keeps `converged`, `reason`, `flagged` (the first run's flag) and `runs`. A fit
#      that still has a flag is stored like any other, with converged = false: count it apart. Fit m - 1 before m: without that
#      file the first comparison is not made (`compared` = false);
#   4. the scores: the test error of the free run on every test record against the clean readings; the train loss; the
#      backbone of each master from 0 to 1.2 times its trained amplitude.
#
#   fit_context(ex, records; strong = [], aside = [], out, worker, seconds = 1800, direct = Int[], cutoff = Inf) -> the context the functions below
#      read; a fit stops after `seconds` and keeps its flag; `direct` lists the sensors (rows of the readings) with a direct term of the input rate, for
#      accelerations. Use one `out` per choice of `direct`. `cutoff` (rad per time unit of the records) is the cutoff of the
#      acquisition's low-pass filter: a pair above it stays a linear term and is not offered as a master (Inf: no filter, Nyquist stays;
#      the beam under the hammer: 15 * 0.531772 rad/ms, hammer_beam/acquisition.jl)
#   fit_task(ctx, p, m, d, cap)  writes <out>/fit_p<p>_m<m>_d<d>_cap<cap>.jls (stored once: an existing file is not refitted)
#   fit_task(ctx, p, m, d, cap; chosen_masters = [i, j, ...])  the masters given: the m pairs of the linear start (its pair numbers, 1 to p,
#      as the fit file's `pairs` and the log number them) in that order, in place of the first m by share; each must lie below the
#      cutoff. Writes <out>/fit_p<p>_m<m>_d<d>_cap<cap>_pairs<i-j-...>.jls; the fit with one master fewer is the one with the first m - 1
#      of them (the fit without masters keeps its usual name: it does not depend on the choice). Without the keyword nothing changes.
#
# The settings of a fit are read from the context, not from globals.
using Random, Serialization

function fit_context(ex, R; strong = [], aside = [], out, worker = "G",
        seconds = 1800, direct = Int[], cutoff = Inf)
    tr0 = [r for r in R if r.split == "train"]
    va0 = [r for r in R if r.split == "val"]
    te = vcat([r for r in R if r.split == "test"], aside)
    say(stamp(),
        " $ex: pool $(length(tr0)) train + $(length(va0)) val (+ $(length(strong)) strong, always training), $(length(te)) tests")
    return (; ex, tr0, va0, te, strong, out = mkpath(out), worker,
        NTR = length(tr0), seconds, direct = collect(Int, direct), cutoff)
end

function the_draw(ctx, d)
    pool = sort(vcat(ctx.tr0, ctx.va0); by = r -> r.name)
    p = randperm(MersenneTwister(2026112800 + d), length(pool))
    trc = vcat(pool[p[1:ctx.NTR]], ctx.strong)
    vac = pool[p[(ctx.NTR + 1):end]]
    wcl = vec(sqrt.(mean(abs2, reduce(hcat, [r.C for r in trc]); dims = 2)))
    rng = MersenneTwister(2026112900 + d)
    noisy(r) = merge(r, (; Y = r.C .+ 0.01 .* wcl .* randn(rng, size(r.C)...)))
    return [noisy(r) for r in trc], [noisy(r) for r in vac]
end

const SAMPLING = :midpoint

# the linear start of draw d at p pairs (identify's stage 1 with `pairs` an integer), stored once per (p, d)
function linear_start(ctx, p, d)
    f = joinpath(ctx.out, "linstart_tr_p$(p)_d$d.jls")
    tr, va = the_draw(ctx, d)
    S = sensor_weights(rec.(tr))
    h = tr[1].t[2] - tr[1].t[1]
    if isfile(f)
        L = deserialize(f)
        get(L.lo_fit, :direct, Int[]) == ctx.direct ||
            error("$f was made with another list of direct terms: use another out")
        return merge(L, (; tr, va, S, h))
    end
    # identify's trimmed branch for the electrode beam (fit_design.jl passes trim = (; validation, lo = 0.1, hi = 1.0)), else the low third
    st = identify_linear_start(rec.(tr); pairs = p, direct = ctx.direct, sampling = SAMPLING,
        trim = ctx.ex == "electro" ? rec.(va) : nothing)
    lo_fit, hi_fit, rows, order, order_lo, q, frac = st.lo_fit,
    st.hi_fit, st.rows, st.order, st.order_lo, st.delays, st.trim_fraction
    L = (; lo_fit, hi_fit, rows, order, order_lo, delays = q, trim_fraction = frac,
        train_names = [r.name for r in tr], val_names = [r.name for r in va])
    serialize(f * ".tmp_$(ctx.worker)", L)
    mv(f * ".tmp_$(ctx.worker)", f; force = true)
    say(stamp(), " linear start p $p d $d: delays $q, pairs by share on training ",
        order, " (on low: ", order_lo, ")", " shares ",
        [round(rows[i].share_response; sigdigits = 3) for i in order])
    return merge(L, (; tr, va, S, h))
end

function score(ctx, mm, S)
    [(r.name, r.cls, test_error(mm, r; clean = r.C, weights = S, start = max(1, r.start)))
     for r in ctx.te]
end

# the masters given to fit_task (chosen_masters): checked against the linear start L; the tag of their fit file
_pairs_tag(chosen) = chosen === nothing ? "" : "_pairs" * join(chosen, "-")
function _chosen_masters(L, p, m, chosen, cutoff)
    c = collect(Int, chosen)
    length(c) == m || throw(ArgumentError("chosen_masters gives $(length(c)) pairs for m = $m masters"))
    allunique(c) && all(q -> 1 <= q <= p, c) || throw(ArgumentError("chosen_masters must be distinct pairs among 1:$p; got $c"))
    bad = [q for q in c if !(abs(imag(L.lo_fit.λ[q])) < cutoff)]
    isempty(bad) || throw(ArgumentError("chosen_masters $bad lie above the cutoff $cutoff: such a pair stays a linear term"))
    return c
end

function fit_task(ctx, p, mm_, d, cap; chosen_masters = nothing)
    f = joinpath(ctx.out, "fit_p$(p)_m$(mm_)_d$(d)_cap$(cap)$(_pairs_tag(chosen_masters)).jls")
    isfile(f) && (say(stamp(), " stored: ", basename(f)); return)
    mm_ > p && (say(stamp(), " m $mm_ > p $p: does not exist"); return)
    T0[] = time()
    L = linear_start(ctx, p, d)
    masters = chosen_masters === nothing ? masters_by_share(L, mm_; cutoff = ctx.cutoff) :   # in the order of the share; every pair when there is no cutoff
              _chosen_masters(L, p, mm_, chosen_masters, ctx.cutoff)                     # or the masters given, in their order
    masters === nothing &&
        (say(stamp(), " m $mm_ > the pairs below the cutoff: does not exist"); return)
    s0 = start_with_masters(L, masters, L.h; direct = ctx.direct, sampling = SAMPLING)
    m1, groups, np = s0.model, s0.groups, s0.parameters
    maxfev = cap * np
    say(stamp(), " identification p $p m $mm_ d $d cap $cap: masters (pairs) ",
        masters, ", parameters ", np, ", maxfev ", maxfev)
    smaller = nothing
    g = joinpath(ctx.out, "fit_p$(p)_m$(mm_ - 1)_d$(d)_cap$(cap)$(_pairs_tag(chosen_masters === nothing || mm_ <= 1 ? nothing : masters[1:(end - 1)])).jls")   # the fit with one master fewer, its next pair made a master
    if mm_ > 0 && isfile(g)
        s = deserialize(g)
        s.model === nothing ||
            (smaller = with_master(s.model, findfirst(==(masters[end]), setdiff(1:p, masters[1:(end - 1)]))))
    end
    res = nothing
    err = ""
    nfev = -1
    tfit = NaN
    try
        tfit = @elapsed (res = refine(m1, groups, rec.(L.tr), L.S; maxfev, smaller,
            seconds = ctx.seconds, log = (a...) -> say(stamp(), " ", a...)))
        nfev = res[2].nfev
    catch e
        err = first(sprint(showerror, e), 600)
        say(stamp(), " FAILED: ", err)
    end
    model = res === nothing ? nothing : res[1]
    sc = model === nothing ? [] : score(ctx, model, L.S)
    sc_start = score(ctx, m1, L.S)
    bb = model === nothing ? [] : backbone_rows(model, L.tr)
    trainloss = model === nothing ? NaN :
                simulation_loss(model, rec.(L.tr); sensor_weights = L.S)
    shrank = [findfirst(==(q), L.order) for q in masters]
    out = (; ex = ctx.ex, p, m = mm_, d, cap, masters, share_rank = shrank,
        parameters = np, maxfev, nfev, fit_s = tfit, error = err,
        model, start = m1, weights = L.S, scores = sc,
        scores_start = sc_start, backbone = bb, trainloss,
        pairs = [(i, L.rows[i].freq_low, L.rows[i].rate_low, L.rows[i].share_response)
                 for i in L.order], delays = L.delays,
        trim_fraction = L.trim_fraction, train_names = L.train_names, worker = ctx.worker, compared = smaller !==
                                                                                                      nothing,
        converged = res !== nothing && res[2].converged, reason = res === nothing ? :error :
                                                                  res[2].reason,
        flagged = res === nothing ? :error : res[2].flagged, runs = res === nothing ? [] :
                                                                    res[2].runs)
    serialize(f * ".tmp_$(ctx.worker)", out)
    mv(f * ".tmp_$(ctx.worker)", f; force = true)
    say(stamp(),
        " done p $p m $mm_ d $d cap $cap: nfev $nfev, identification $(round(tfit; digits = 1)) s, ",
        out.converged ? "converged" : "NOT converged ($(out.reason))",
        ", train loss $trainloss, test ",
        join([@sprintf("%s %.4g", s[1], s[3]) for s in sc], "; "))
end
