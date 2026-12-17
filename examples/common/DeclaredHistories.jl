# DeclaredHistories.jl: the histories of the declared fits that Chapter 8's figures draw (hammer beam: two impacts; beam over the
# electrode, not in the thesis: pulse pair and spectrum; tower: spectrum), shared by those examples. No fit: every stored draw of the
# declared fit (and its m = 0 model) is run free on the figure's record with the call that gives the stored error (F.test_error,
# F.simulate); the draw drawn is the median of the STORED errors; its histories are written, then laid out as the figure files
# (`*_declared.csv`) in the layout of the figures' files.
# The spectrum: Hann window numpy.hanning(n) over the whole record,
# mean kept, 2|rfft(w y)|/n, frequency rfftfreq(n, h)·1e3, the rows of the earlier file's frequency range.
# The paths are arguments. Needs common/RecordFiles.jl (F, say, table) included first.
#
#   declared_case(name, records, recname, m, loadf, draws, classes; cap, p, out) -> NamedTuple   hist_<name>.csv/.jls in out
#   write_declared_draws(out, cases)          declared_draws.csv, declared_errors_from_histories.csv (r3_draws.csv, r3_g7_raw.csv)
#   spectrum_file(H, ERR, earlier, outname, label; out, gates, tag)   the spectrum figure file
#   electrode_pair_file(H, ERR, earlier; out, gates, tag)             electro_pair_declared.csv
#   hammer_two_impacts_file(Hs, ERR, earlier; out, gates, tag)        hammer_two_impacts_declared.csv
#   write_layout_gates(out, gates)            declared_layout_gates.csv (r3_layout_gates.csv)
using Serialization, Printf, Statistics, LinearAlgebra, FFTW

function stored_errors(classes, m, rec; cap = nothing, p = 0)
    hdr, rows = table(classes)
    i(n) = findfirst(==(n), hdr)
    out = Dict{Int, Float64}()
    for r in rows
        r[i("model")] == "fitted" || continue
        parse(Int, r[i("m")]) == m || continue
        r[i("record")] == rec || continue
        cap !== nothing && parse(Int, r[i("cap")]) != cap && continue
        i("p") !== nothing && (p != 0 && parse(Int, r[i("p")]) != p) && continue
        out[parse(Int, r[i("draw")])] = parse(Float64, r[i("err")])
    end
    return out
end

function declared_case(
        name, recs, recname, m, loadf, draws, classes; cap = nothing, p = 0, out, tag)
    r = only([x for x in recs if x.name == recname])
    st = stored_errors(classes, m, recname; cap, p)
    st0 = stored_errors(classes, 0, recname; cap, p)
    rows = []
    for d in draws
        f, w = loadf(d, m)
        f0, _ = loadf(d, 0)
        e = F.test_error(f, r; clean = r.C, weights = w, start = max(1, r.start))
        e0 = F.test_error(f0, r; clean = r.C, weights = w, start = max(1, r.start))
        push!(rows, (d, get(st, d, NaN), e, get(st0, d, NaN), e0))
        say(@sprintf("%s d %d: stored %.6g computed %.6g | m0 stored %.6g computed %.6g",
            name, d, get(st, d, NaN), e, get(st0, d, NaN), e0))
    end
    srt = sort([x for x in rows if isfinite(x[2])]; by = x -> x[2])
    k = (length(srt) + 1) ÷ 2
    dsel = srt[k][1]
    say(@sprintf("%s: %d draws with a stored error; median (rank %d) = draw %d",
        name, length(srt), k, dsel))
    f, w = loadf(dsel, m)
    f0, _ = loadf(dsel, 0)
    Y = F.simulate(f, r.path)
    Y0 = F.simulate(f0, r.path)
    s = max(1, r.start) + 1
    eh(Yh) = norm(((Yh .- r.C) .* w)[:, s:end]) / norm((r.C .* w)[:, s:end])   # the error from the written arrays (G7)
    serialize(joinpath(out, "hist_$(name).jls"),
        (; name, record = recname, draw = dsel, m, t = r.t, C = r.C, Ynoisy = r.Y,
            fit = Y, m0 = Y0, weights = w, start = r.start, path = r.path))
    open(joinpath(out, "hist_$(name).csv"), "w") do io
        println(io,
            "# R3 history: example $name, record $recname, draw $dsel, masters $m (and m = 0, same draw); clean full-model readings (C), free runs from rest; time in the record's units; $tag")
        ns = size(r.C, 1)
        println(io,
            join(
                vcat("t", ["full_$i" for i in 1:ns], ["fit_$i" for i in 1:ns], ["m0_$i"
                                                                                for i in 1:ns]), ","))
        for k in eachindex(r.t)
            println(io, join(vcat(r.t[k], r.C[:, k], Y[:, k], Y0[:, k]), ","))
        end
    end
    return (; name,
        recname,
        dsel,
        m,
        rows,
        g7 = (eh(Y), only([x[2] for x in rows if x[1] == dsel]),
            eh(Y0), only([x[4] for x in rows if x[1] == dsel])))
end

function write_declared_draws(out, cases; tag)
    open(joinpath(out, "declared_draws.csv"), "w") do io
        println(io,
            "# R3: every draw's stored and recomputed error on the figure's record (masters m and m = 0); $tag")
        println(io, "case,record,m,draw,stored_err,computed_err,stored_err_m0,computed_err_m0,selected")
        for o in cases, x in o.rows

            println(io,
                join(
                    (o.name, o.recname, o.m, x[1], x[2], x[3],
                        x[4], x[5], x[1] == o.dsel ? 1 : 0), ","))
        end
    end
    open(joinpath(out, "declared_errors_from_histories.csv"), "w") do io
        println(io, "case,record,draw,m,err_from_history,stored_err,err_m0_from_history,stored_err_m0")
        for o in cases
            println(io, join((o.name, o.recname, o.dsel, o.m, o.g7...), ","))
        end
    end
    return Dict(o.name => o.g7 for o in cases)
end

# ── the layouts of the figure files
function splitq(l)
    (out = String[];
        cur = IOBuffer();
        q = false;
        for c in l
            c == '"' ? (q = !q) :
            (c == ',' && !q) ? push!(out, String(take!(cur))) : print(cur, c)
        end;
        push!(out, String(take!(cur)));
        out)
end
earlier_file(path) = (L = readlines(path); (L[1], L[2], [splitq(l) for l in L[3:end]]))
pf(x) = isempty(x) ? NaN : parse(Float64, x)
hann(n) = [0.5 - 0.5cos(2π * k / (n - 1)) for k in 0:(n - 1)]
function spec(y, h)
    (n = length(y); Y = abs.(rfft(hann(n) .* y)) ./ n .* 2;
        fr = collect(rfftfreq(n, 1 / h)) .* 1e3; (fr, Y))
end   # FFTW.jl: second argument is the sampling rate (numpy: the spacing)
relmax(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
fmt(x) = x isa AbstractString ? (occursin(',', x) ? "\"$x\"" : x) : repr(x)
function wfile(path, hdr, colhdr, rows)
    open(path, "w") do io
        println(io, hdr)
        println(io, colhdr)
        for r in rows
            println(io, join(fmt.(r), ","))
        end
    end
end

function spectrum_file(H, ERR, earlier, outname, label; out, gates, tag)
    h1, ch, P = earlier_file(earlier)
    t = H.t
    h = t[2] - t[1]
    pfile = basename(earlier)
    pfull = [r for r in P if r[1] == "full mesh model"]
    fpres = pf.(getindex.(pfull, 2))
    apres = pf.(getindex.(pfull, 3))
    fr, Yc = spec(H.C[1, :], h)
    _, Yf = spec(H.fit[1, :], h)
    _, Y0 = spec(H.m0[1, :], h)
    m = [any(abs(f - q) <= 1e-9 * q for q in fpres) for f in fr]
    gf = sum(m) == length(fpres) ? relmax(fr[m], fpres) : Inf
    ga = sum(m) == length(fpres) ? relmax(Yc[m], apres) : Inf
    push!(gates,
        (outname, "G8 spectrum of the full model vs present 'full mesh model' rows",
            "frequency $(@sprintf("%.2e", gf)); amplitude $(@sprintf("%.2e", ga))",
            ga <= 1e-6 && gf <= 1e-6 ? "pass" : "FAIL"))
    rows = Any[]
    for (lab, Y) in (("full mesh model", Yc), ("fitted word parametrisation", Yf),
        ("linear model, same records", Y0))
        for i in findall(m)
            push!(rows, (lab, fr[i], Y[i]))
        end
    end
    for r in P
        r[1] in ("f_s", "f_s/(gamma+1)", "noise level", "noise std") &&
            push!(rows, Tuple(r))
    end
    hdr = "# $label; amplitude spectrum (Hann, whole record, 2|rfft(w y)|/n) of record $(H.record), draw $(H.draw) (median of the stored errors), $(H.m) master(s); 'fitted word parametrisation' = the declared fit, 'linear model, same records' = its m = 0 model of the same draw; rows f_s .. noise std copied from the present file $pfile; G8 $(gates[end][3]); G7 error fit $(@sprintf("%.6g", ERR[H.name][1])) (stored $(@sprintf("%.6g", ERR[H.name][2]))), m = 0 $(@sprintf("%.6g", ERR[H.name][3])) (stored $(@sprintf("%.6g", ERR[H.name][4]))); $tag"
    println(gates[end])
    ga <= 1e-6 ? wfile(joinpath(out, outname), hdr, ch, rows) :
    println("G8 failed for $outname: not written")
end

# t_T1 = t/TE; full, fwc (fit), lin (m = 0); err_* = per period max|pred − clean| / rms(clean) at k + 0.5
function electrode_pair_file(h, ERR, earlier; out, gates, tag)
    h1, ch, P = earlier_file(earlier)
    pfu = [r for r in P if r[1] == "full"]
    tp = pf.(getindex.(pfu, 2))
    yp = pf.(getindex.(pfu, 3))
    TE = h.t[end] / tp[end]
    tT = h.t ./ TE
    g1 = relmax(tT, tp)
    g2 = relmax(h.C[1, :], yp)
    push!(gates,
        ("electro_pair_declared.csv", "full-model rows vs present 'full' (time; value)",
            @sprintf("%.2e; %.2e", g1, g2), g1 <= 1e-6 && g2 <= 1e-6 ? "pass" : "FAIL"))
    rms = sqrt(mean(abs2, h.C[1, :]))
    np_ = round(Int, tT[end])
    perr(y) = [maximum(abs.(y[i] - h.C[1, i])
               for i in eachindex(tT) if k <= tT[i] < k + 1) / rms for k in 0:(np_ - 1)]
    rows = Any[]
    for (lab, y) in (("full", h.C[1, :]), ("fwc", h.fit[1, :]), ("lin", h.m0[1, :]))
        for i in eachindex(tT)
            push!(rows, (lab, tT[i], y[i]))
        end
    end
    for (lab, y) in (("err_linear", h.m0[1, :]), ("err_fitted", h.fit[1, :]))
        for (k, e) in enumerate(perr(y))
            push!(rows, (lab, k - 0.5, e))
        end
    end
    hdr = "# record electro, pulsepair_0.2g0, draw $(h.draw) (median of the stored errors), declared fit one pair one master cap 240 ('fwc'), its m = 0 model ('lin'); t_T1 = t/T1 with T1 = $(@sprintf("%.8g", TE)) (from the present file's last row); err_* = largest |model − full| in each period over the rms of the full model; gate full rows $(gates[end][3]); G7 error fit $(@sprintf("%.6g", ERR[h.name][1])) (stored $(@sprintf("%.6g", ERR[h.name][2]))), m = 0 $(@sprintf("%.6g", ERR[h.name][3])) (stored $(@sprintf("%.6g", ERR[h.name][4]))); $tag"
    gates[end][4] == "pass" ?
    wfile(joinpath(out, "electro_pair_declared.csv"), hdr, ch, rows) :
    println("electro pair: full rows differ, not written")
end

# the record whose full series equals the earlier file's; sensors 0.25, 0.50, 0.70 = rows 1..3 of C
function hammer_two_impacts_file(Hs, ERR, earlier; out, gates, tag)
    h1, ch, P = earlier_file(earlier)
    sens = ["sensor 0.25", "sensor 0.50", "sensor 0.70"]
    pres(s, ser) = [r for r in P if r[1] == s && r[2] == ser]
    best = nothing
    for h in Hs
        d = size(h.C, 2) != length(pres(sens[1], "full")) ? Inf :
            maximum(relmax(h.C[j, :], pf.(getindex.(pres(sens[j], "full"), 4)))
        for j in 1:3)
        push!(gates,
            ("hammer (which record)", "full rows of $(h.record) vs present 'full'",
                @sprintf("%.2e", d), d <= 1e-6 ? "match" : "no match"))
        d <= 1e-6 && (best = h)
    end
    h = best
    h === nothing && error("no pair record matches the earlier file")
    tp = pf.(getindex.(pres(sens[1], "full"), 3))
    TB = h.t[end] / tp[end]
    tT = h.t ./ TB
    g1 = relmax(tT, tp)
    push!(gates,
        ("hammer_two_impacts_declared.csv", "time axis vs present",
            @sprintf("%.2e", g1), g1 <= 1e-6 ? "pass" : "FAIL"))
    rows = Any[]
    for j in 1:3, (ser, Y) in (("full", h.C), ("fitted", h.fit), ("linear", h.m0))

        for i in eachindex(tT)
            push!(rows, (sens[j], ser, tT[i], Y[j, i]))
        end
    end
    for r in P
        startswith(r[1], "input") && push!(rows, Tuple(r))
    end
    hdr = "# beam under two hits at x/L=0.30 and 0.70, record $(h.record), draw $(h.draw) (median of the stored errors over the nine draws): three sensor histories; 'fitted' = declared fit seven pairs four masters cap 240 (pc_results_2026-12-01/A/fits/beam_tr), 'linear' = its m = 0 model of the same draw; t_over_T1 with T1 = $(@sprintf("%.8g", TB)); input rows copied from the present file; G7 error fit $(@sprintf("%.6g", ERR[h.name][1])) (stored $(@sprintf("%.6g", ERR[h.name][2]))), m = 0 $(@sprintf("%.6g", ERR[h.name][3])) (stored $(@sprintf("%.6g", ERR[h.name][4]))); $tag"
    wfile(joinpath(out, "hammer_two_impacts_declared.csv"), hdr, ch, rows)
end

write_layout_gates(out, gates) = open(joinpath(out, "declared_layout_gates.csv"), "w") do io
    println(io, "file,check,value,verdict")
    for g in gates
        println(io, join(fmt.(collect(g)), ","))
    end
end
