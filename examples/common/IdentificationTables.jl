# IdentificationTables.jl: the tables of the declared-structure fits (examples/common/IdentifyDeclaredMasters.jl's fit_p*_m*_d*_cap*.jls), shared
# by the hammer and electrode examples. Reads every fit file of a folder (never refits) and writes into a new folder:
#   classes.csv        model, p, m, cap, draw, record, cls, err, bounded     (model = fitted | linear start (unrefined, not in the verdict))
#   backbone.csv       p, m, cap, draw, master, pair, share_rank, a, omega, damping_ratio, a_train
#   fit_log.csv        p, m, cap, draw, status, pairs, masters, detail, parameters, maxfev, nfev, fit_s, train_loss
#   pairs_by_share.csv p, draw, rank, pair, freq_low, rate_low, share_response
#   draw_medians.csv   p, m, cap, draw, records, median_err, all_bounded, m0_median_err, below_m0, pass
#   verdict.csv        p, m, cap, draws, pass, verdict, median_of_medians, q2, q9 (the per-draw medians at the fractions 0.2 and
#                      0.9 of the draws: the 2nd and 9th of ten, the 6th and 27th of thirty)
#   table_records.csv  p, m, cap, record, median over draws, q2, q9 (as above), bounded draws
# The verdict's rule (thesis Section 8.1.2 "Error against the number of masters", fixed before the identifications): the m masters
# hold if at least `passes` of the `draws` draws pass, a draw passing when it is bounded on every counted record and its median error
# is below the same draw's m = 0 median. `draws` is read from the folder (the span of its draw numbers),
# `passes` is nine tenths of it rounded up: 9 of 10 as the stored ten-draw tables have, 27 of 30 as Chapter 8 states for its thirty
# draws. Both are keywords. Hits (records in the yA layout) are
# scored too and counted, if given. A task that failed before a fit could be stored is counted as a failed draw when a log folder is
# given (lines "TASK tr_<ex>_p<p>_m<m>_d<d>_cap<cap> ERROR: ..."). The folders
# are arguments. Needs common/RecordFiles.jl (F, say, table, writecsv) first.
#
#   fit_tables(ex, fitdir, out; hits = "", logs = "", draws = nothing, passes = nothing)   -> out
using Serialization, Statistics, Printf

function fit_tables(EX, FD, OUT; hits = "", logs = "", draws = nothing, passes = nothing)
    OUT = mkpath(OUT)
    HITS = hits
    SUB = "_tr"
    H = []
    if !isempty(HITS)
        for f in sort(readdir(HITS))     # every .csv in the yA layout (header starts "t,dX0"); others are listed and skipped
            endswith(f, ".csv") || continue
            h1 = first(l for l in eachline(joinpath(HITS, f)) if !startswith(l, "#"))
            startswith(h1, "t,dX0") ||
                (say("hits: skipped ", f, " (not the yA layout: ", first(h1, 60), ")");
                    continue)
            push!(H, read_yA(joinpath(HITS, f), "test", "hit " * f[1:(end - 4)]))
        end
        say("hits: ", length(H), " records from ", HITS)
    end
    files = sort([f for f in readdir(FD) if startswith(f, "fit_") && endswith(f, ".jls")])
    say(length(files), " stored fits in ", FD)
    rowsC = []
    rowsB = []
    rowsL = []
    rowsP = Dict{Tuple{Int, Int}, Any}()
    FITS = []
    for f in files
        s = deserialize(joinpath(FD, f))
        sc = copy(s.scores)
        if s.model !== nothing && !isempty(H)
            for r in H
                push!(sc,
                    (r.name,
                        r.cls,
                        F.test_error(s.model, r; clean = r.C, weights = s.weights,
                            start = max(1, r.start))))
            end
        end
        for x in sc
            push!(rowsC, (
                "fitted", s.p, s.m, s.cap, s.d, x[1], x[2], x[3], Int(isfinite(x[3]))))
        end
        if s.m == 0
            for x in s.scores_start
                push!(rowsC, ("linear start", s.p, s.m, s.cap, s.d,
                    x[1], x[2], x[3], Int(isfinite(x[3]))))
            end
        end
        for b in s.backbone
            j = b[1]
            push!(rowsB, (s.p, s.m, s.cap, s.d, j, s.masters[j],
                s.share_rank[j], b[2], b[3], b[4], b[5]))
        end
        st = s.model === nothing ? "failed" : "ok"
        det = "masters (pairs) " * join(s.masters, " ") * "; share ranks " *
              join(s.share_rank, " ") * "; delays " * string(s.delays) *
              (isempty(s.error) ? "" :
               "; error: " * replace(s.error, "," => ";", "\n" => " "))
        push!(rowsL,
            (s.p, s.m, s.cap, s.d, st, s.p, s.m, det, s.parameters,
                s.maxfev, s.nfev, s.fit_s, s.trainloss))
        for (k, x) in enumerate(s.pairs)
            rowsP[(s.p, s.d)] = get(rowsP, (s.p, s.d), Dict())
            rowsP[(s.p, s.d)][k] = x
        end
        cnt = [!occursin("outside", x[1]) for x in sc]   # the 1.5x hit is scored, not counted
        push!(FITS,
            (; p = s.p, m = s.m, cap = s.cap, d = s.d, ok = s.model !== nothing,
                errs = [x[3] for x in sc][cnt], names = [x[1] for x in sc][cnt]))
    end
    if !isempty(logs)
        for lf in readdir(logs),
            l in (startswith(lf, "fit_") ? readlines(joinpath(logs, lf)) : String[])

            mt = match(
                Regex("TASK " * (SUB == "_tr" ? "tr_" : "") * EX *
                      "_p(\\d+)_m(\\d+)_d(\\d+)_cap(\\d+) ERROR: (.*)"),
                l)
            mt === nothing && continue
            p, m, d, cap = parse.(Int, mt.captures[1:4])
            any(x -> (x.p, x.m, x.d, x.cap) == (p, m, d, cap), FITS) && continue
            push!(FITS, (; p, m, cap, d, ok = false, errs = Float64[], names = String[]))
            push!(rowsL,
                (p, m, cap, d, "failed before the fit", p, m,
                    "error: " * replace(first(mt.captures[5], 200), "," => ";"),
                    -1, -1, -1, NaN, NaN))
        end
    end
    hdr = ["$EX, masters declared (fixfit.jl; RULES_pc_0112.md): linear start, m pairs of largest share_response, one joint refinement, maxfev = cap x parameters; err = test_error vs clean, free run from rest" *
           (isempty(HITS) ? "; counted records: the stored tests" :
            "; counted records: the stored tests and the hits of $HITS")]
    writecsv(joinpath(OUT, "classes.csv"), hdr,
        ["model", "p", "m", "cap", "draw", "record", "cls", "err", "bounded"], rowsC)
    writecsv(joinpath(OUT, "backbone.csv"),
        vcat(hdr,
            ["per master: a = its amplitude on sensor 1 (reading units), 81 points from 0 to 1.2 a_train; a_train = its own largest sensor-1 amplitude over the training records (trained_range.jl's rule); omega in rad per the record's time unit"]),
        ["p", "m", "cap", "draw", "master", "pair", "share_rank",
            "a", "omega", "damping_ratio", "a_train"], rowsB)
    writecsv(joinpath(OUT, "fit_log.csv"),
        hdr,
        ["p", "m", "cap", "draw", "status", "pairs", "masters", "detail",
            "parameters", "maxfev", "nfev", "fit_s", "train_loss"],
        rowsL)
    writecsv(joinpath(OUT, "pairs_by_share.csv"),
        ["per draw and p: the pairs of the linear start in the order of their share of the response (split_test on the low records; electrode beam: on the training records)"],
        ["p", "draw", "rank", "pair", "freq_low", "rate_low", "share_response"],
        [(k[1], k[2], r, v[r]...) for k in sort(collect(keys(rowsP))) for v in (rowsP[k],)
         for r in sort(collect(keys(v)))])
    # the draws of a folder are numbered without gaps (1 to 10, 11 to 20, 1 to 30): their number is the span of the draw numbers in
    # the folder (and the logs), so a draw that failed in between still counts. A first or last draw that failed before it was stored,
    # with no log line, is not seen: pass `draws` then.
    ND = draws === nothing ? (isempty(FITS) ? 1 : maximum(x.d for x in FITS) - minimum(x.d for x in FITS) + 1) : draws
    NP = passes === nothing ? ceil(Int, 9 * ND / 10) : passes        # 9 of 10, 27 of 30
    (ND >= 1 && 1 <= NP <= ND) || throw(ArgumentError("draws = $ND and passes = $NP: need 1 <= passes <= draws"))
    # the value at the fraction f of the ND sorted per-draw values (f = 0.2, 0.9: the 2nd and 9th of ten); NaN while fewer than ND
    q(v, f) = (s = sort(v); length(s) >= ND ? s[clamp(round(Int, f * ND), 1, length(s))] : NaN)
    med = []
    ver = []
    tab = []
    for (p, cap) in sort(unique([(x.p, x.cap) for x in FITS]))
        m0 = Dict(x.d => x for x in FITS if x.p == p && x.cap == cap && x.m == 0)
        for m in sort(unique([x.m for x in FITS if x.p == p && x.cap == cap]))
            xs = sort([x for x in FITS if x.p == p && x.cap == cap && x.m == m]; by = x -> x.d)
            np_ = 0
            mds = Float64[]
            for x in xs
                mdv = x.ok ? median(x.errs) : Inf
                allb = x.ok && all(isfinite, x.errs)
                z = get(m0, x.d, nothing)
                m0v = (z === nothing || !z.ok) ? NaN : median(z.errs)
                below = isfinite(m0v) && mdv < m0v
                pass = m >= 1 && allb && below
                np_ += pass
                push!(mds, mdv)
                push!(med,
                    (p, m, cap, x.d, length(x.errs), mdv, Int(allb),
                        m0v, Int(below), m >= 1 ? Int(pass) : -1))
            end
            nd = length(xs)
            v = m == 0 ? "the linear model (reference)" :
                nd < ND ?
                (np_ + (ND - nd) >= NP ? "not enough draws yet ($nd of $ND; $np_ pass)" :
                 "does not hold ($np_ of $nd pass; at most $(np_ + ND - nd) of $ND possible)") :
                (np_ >= NP ? "holds" : "does not hold")
            push!(ver, (
                p, m, cap, nd, m == 0 ? -1 : np_, v, median(mds), q(mds, 0.2), q(mds, 0.9)))
            for nm in unique(vcat([x.names for x in xs]...))
                e = [x.errs[i] for x in xs if x.ok
                     for (i, n2) in enumerate(x.names) if n2 == nm]
                push!(tab,
                    (p, m, cap, nm, isempty(e) ? NaN : median(e),
                        q(e, 0.2), q(e, 0.9), count(isfinite, e), length(xs)))
            end
        end
    end
    writecsv(joinpath(OUT, "draw_medians.csv"),
        vcat(hdr,
            ["median over the counted records per draw; pass = bounded on every counted record and below the same draw's m = 0 median (thesis Section 8.1.2); -1 for m = 0"]),
        ["p", "m", "cap", "draw", "records", "median_err",
            "all_bounded", "m0_median_err", "below_m0", "pass"], med)
    writecsv(joinpath(OUT, "verdict.csv"),
        vcat(hdr,
            ["the rule (thesis Section 8.1.2, fixed before the numbers): holds if at least $NP of the $ND draws pass; median_of_medians, q2, q9 over the draws' medians (at the fractions 0.2 and 0.9 of the draws: the 2nd and 9th of ten)"]),
        ["p", "m", "cap", "draws", "pass", "verdict", "median_of_medians", "q2", "q9"], ver)
    writecsv(joinpath(OUT, "table_records.csv"), hdr,
        ["p", "m", "cap", "record", "median_err", "q2", "q9", "bounded_draws", "draws"],
        tab)
    for v in ver
        say(@sprintf("p %d m %d cap %d: %2d draws, %2d pass, median %.4g [%.4g, %.4g]: %s",
            v[1], v[2], v[3], v[4], v[5], v[7], v[8], v[9], v[6]))
    end
    say("written ", OUT)
    return OUT
end
