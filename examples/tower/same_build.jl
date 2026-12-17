# same_build.jl (tower): the stored words models of the tower on the eight horizontal records, and the five records of Figure
# tower_records_marks (not in the thesis) rescored against a finer full model (Section 6.3 (Television tower under an earthquake)).
# Per master set {1} and {1 3}, ONE stored two-letter build (the same as vertical_split.jl's horizontal builds), as words (two
# letters), one letter and load projected (kinds.jl), at T1/400, against the stored full model on each record: whole-record relative
# L2 of the four readouts, and the tip history of each model.
#
#   same_build_main(; out = joinpath(@__DIR__, "out", "same_build"))   writes <out>/r1_ball_same_build.csv, <out>/series/ball_<record>.csv
#   rescore(; series = <out>/series, out)                             writes <out>/tower_records_rescored_0212e.csv (d1_rescore.py's)
#
# From Git Bash: julia --project="$EX" same_build.jl                 (both)
#                julia --project="$EX" same_build.jl only=rescore series=<folder> out=<folder>
include(joinpath(@__DIR__, "kinds.jl"))
using MORFETransients.OnlineIntegration: growing_factors
# The stored builds were written when the package called the type ProductChart (today ProductParametrisation, the same
# fields); this name, bound here at run time only, lets Serialization read them (as vertical_split.jl). The package is not changed.
isdefined(MORFETransients.StochasticParametrisationMethod, :ProductChart) ||
    Core.eval(MORFETransients.StochasticParametrisationMethod, :(const ProductChart = ProductParametrisation))

function same_build_main(; out = joinpath(@__DIR__, "out", "same_build"))
    LinearAlgebra.BLAS.set_num_threads(1)
    OUT = mkpath(out)
    mkpath(joinpath(OUT, "series"))
    BT = joinpath(INV, "night_2026-11-22", "runs", "b_tower")
    A2 = joinpath(INV, "pm_2026-11-22", "runs", "a2_ball_kernel", "builds")
    TG = "fsturm_3x3_nz25_ball_R2.5_b1"
    P = ("1" => joinpath(BT, "builds", TG * "_vh0_kst_wc_l2_p7_q3_d8ae381.jls"),
        "1 3" => joinpath(A2, TG * "_vh0_kst_prom1-3_wc_l2_p7_q3_60a2b4e.jls"))
    C = Dict(k => deserialize(f) for (k, f) in P)
    RN = ["tip drift", "ball drift", "base shear", "base moment"]
    relL(a, b) = all(isfinite, a) ? norm(a .- b) / norm(b) : Inf
    bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
    io = open(joinpath(OUT, "r1_ball_same_build.csv"), "w")
    println(io,
        "# ball tower, horizontal records; relative L2, whole record; per master set one stored two-letter build (p 7, q 3), letter blocks switched; step as the stored scorer (T1/400)")
    println(io, "model,masters,record,readout,E,growing")
    for d in sort(readdir(joinpath(BT, "fom")); by = d -> (!occursin("gm14", d), d))
        (occursin("vh", d) || !endswith(d, "_npt400")) && continue
        rec = replace(split(d, "_jls_")[2], "_npt400" => "")
        ls = filter(l -> !startswith(l, "#"), readlines(joinpath(BT, "fom", d, "obs.csv")))[2:end]
        A = [parse.(Float64, split(l, ",")) for l in ls]
        n = length(A) - 1
        h = A[2][2]
        Y = hcat([[a[k] for a in A] for k in 3:6]...)
        rr = deserialize(joinpath(
            INV, "feedback_2026-11-05", "fernsehturm", "data", "rec", rec * ".jls"))
        HA, HD = rr.acc, rr.dtn
        te = (length(HA) - 1) * HD
        acc(t) = t >= te ? 0.0 :
                 (k = clamp(floor(Int, t / HD + 1e-9), 0, length(HA) - 2);
            s = clamp(t - k * HD, 0.0, HD); HA[k + 1] + (HA[k + 2] - HA[k + 1]) * s / HD)
        X = [acc((j - 1) * h / 2) for j in 1:(2n + 1)]
        ser = Any[("time_ms", collect(0:n) .* h), ("full", Y[:, 1])]
        for (ms, c0) in sort(collect(C); by = first),
            (nm, g) in (("two letters", identity), ("one letter", one_letter_of), (
                "projection", projection_of))

            o = integrate_product(g(c0), h, X)
            b = bad(o)
            for r in 1:4
                println(io,
                    "$nm,\"$ms\",$rec,$(RN[r]),$(b ? Inf : relL(o.obs[r, :], Y[:, r])),$(count(growing_factors(c0)))")
            end
            b || push!(ser, ("$nm {$ms}", o.obs[1, :]))
            flush(io)
        end
        open(joinpath(OUT, "series", "ball_$(rec).csv"), "w") do s
            println(s, join(("\"$(a[1])\"" for a in ser), ","))
            for i in 1:(n + 1)
                println(s, join((a[2][i] for a in ser), ","))
            end
        end
        tsay("scored ", rec)
    end
    close(io)
    tsay("ball same build done: ", OUT)
end

# The rescoring: the five records of the figure, tip drift; e_400 against the stored T_m/400 full model (gate: the figure's value
# within 5 %), e_finer against the finer full model (pc_results_2026-12-02/R1/fom) at the T_m/400 times, the finer run's own
# step error (R1/r1_levels.csv), the condensation on four pairs from Q1/q1_rescored.csv.
function _sq(l)
    (out = String[];
        cur = IOBuffer();
        q = false;
        for c in l
            c == '"' ? (q = !q) :
            (c == ',' && !q) ? push!(out, String(take!(cur))) : write(cur, c)
        end;
        push!(out, String(take!(cur)));
        out)
end
function _dict_rows(p)
    L = [l for l in readlines(p) if !startswith(lstrip(l, '"'), "#") && !isempty(l)]
    hd = _sq(L[1])
    [Dict(zip(hd, _sq(l))) for l in L[2:end]]
end
function _pyf(x)
    isnan(x) ? "nan" :
    (x == trunc(x) && abs(x) < 1e16 ? repr(x) :
     (s = repr(x);
        occursin("e", s) ?
        (m = match(r"^(-?[0-9.]+)e(-?)([0-9]+)$", s);
            m[1] * "e" * (m[2] == "-" ? "-" : "+") * lpad(m[3], 2, '0')) : s))
end
_pyb(b) = b ? "True" : "False"
_pq(s) = occursin(',', s) ? "\"$s\"" : s
function rescore(; out = joinpath(@__DIR__, "out", "same_build"), series = joinpath(out, "series"))
    FOM = joinpath(FIXTURES, "pc_results_2026-12-02", "R1", "fom")
    TG = "fsturm_3x3_nz25_ball_R2.5_b1_jls_"
    REC = [("fomA_sb_w0.90", "sine burst", 1600), ("bw_a020_01", "noise, level 0.2", 3200),
        ("bw_te01", "noise, level 0.35, first", 3200),
        ("bw_te02", "noise, level 0.35, second", 3200), (
            "bw_a050_01", "noise, level 0.5", 3200)]
    FIGM = ["two letters {1 3}" => "words, two letters, two master pairs",
        "one letter {1 3}" => "words, one letter, two master pairs",
        "projection {1 3}" => "load projected, two master pairs"]
    fig = Dict((r["record"], r["model"]) => parse(Float64, r["relative_error"])
    for r in _dict_rows(joinpath(FIXTURES, "docs", "thesis_draft_2026-11-29", "figures",
        "review_0212", "tower_records_marks_0212.csv")))
    lev = Dict(r["record"] => r
    for r in _dict_rows(joinpath(FIXTURES, "pc_results_2026-12-02", "R1", "r1_levels.csv"))
    if r["readout"] == "tip")
    q1 = Dict(r["record"] => r
    for r in _dict_rows(joinpath(FIXTURES, "pc_results_2026-12-02", "Q1", "q1_rescored.csv"))
    if r["model"] == "condensation 4 pairs" && r["readout"] == "tip drift")
    rel(a, b) = norm(a .- b) / norm(b)
    out_rows = []
    for (rec, label, npt) in REC
        L = readlines(joinpath(series, "ball_$rec.csv"))
        hdr = _sq(L[1])
        S = permutedims(hcat([parse.(Float64, split(l, ","))
                              for l in L[2:end] if !isempty(l)]...))
        t, full = S[:, 1], S[:, findfirst(==("full"), hdr)]
        F = _dict_rows(joinpath(FOM, TG * rec * "_npt$npt", "obs.csv"))
        tf = [parse(Float64, r["time_ms"]) for r in F]
        yf = [parse(Float64, r["tip_drift_mm"]) for r in F]
        m = npt ÷ 400
        tfs, yfs = tf[1:m:end], yf[1:m:end]
        (length(tfs) == length(t) && all(isapprox.(tfs, t; rtol = 1e-6, atol = 1e-9))) ||
            error("grids differ: $rec")
        own = parse(Float64, lev[rec]["own_$npt"])
        own400 = parse(Float64, lev[rec]["own_400"])
        e_full400 = rel(full, yfs)
        for (col, fname) in FIGM
            y = S[:, findfirst(==(col), hdr)]
            e400 = rel(y, full)
            ef = fig[(label, fname)]
            g = abs(e400 / ef - 1)
            efin = g <= 0.05 ? rel(y, yfs) : NaN
            push!(out_rows,
                (rec, label, fname, e400, ef, _pyb(g <= 0.05), efin, "T_m/$npt",
                    own, isnan(efin) ? "" : _pyb(efin >= 3own), own400, e_full400))
        end
        c = q1[rec]
        e4 = parse(Float64, c["e400"])
        ef4 = fig[(label, "static condensation, 4 pairs")]
        er = parse(Float64, c["e_ref"])
        push!(out_rows,
            (rec, label, "static condensation, 4 pairs", e4, ef4,
                _pyb(abs(e4 / ef4 - 1) <= 0.05), er, c["ref_level"],
                own, _pyb(er >= 3own), own400, e_full400))
    end
    mkpath(out)
    open(joinpath(out, "tower_records_rescored_0212e.csv"), "w") do f
        print(f,
            "# D1 (DATA, eve 2026-12-02): tower, five records of a figure of an earlier draft (tower_records_marks, not in the thesis), tip drift, relative L2 over the whole record; e_400 against the stored T_m/400 full model ",
            "(gate: = the figure's value within 5 %), e_finer against the PC's finer full model (pc_results_2026-12-02/R1/fom) sampled at the T_m/400 times; ",
            "own_finer = the finer run's own step error (r1_levels.csv); resolved = e_finer >= 3 own_finer. Words and load projected: histories ",
            "night_2026-11-25/runs/series/ball_<record>.csv, masters {1 3}; condensation: pc_results_2026-12-02/Q1/q1_rescored.csv (same_build.jl, rescore: port of d1_rescore.py)\n")
        print(f,
            "record,label,model,e_400,e_400_figure,gate_ok,e_finer,finer_level,own_finer,resolved,own_400,full400_vs_finer\r\n")
        for r in out_rows
            print(f,
                join(
                    (r[1], _pq(r[2]), _pq(r[3]), _pyf(r[4]), _pyf(r[5]), r[6],
                        _pyf(r[7]), r[8], _pyf(r[9]), r[10], _pyf(r[11]), _pyf(r[12])),
                    ","),
                "\r\n")
        end
    end
    for r in out_rows
        tsay(@sprintf("%-26s %-40s e400 %.4g fig %.4g gate %s finer %.4g (%s) own %.2g resolved %s | full400 vs finer %.3g",
            r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[12]))
    end
    return out_rows
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = parse_args(ARGS)
    if get(kw, :only, "") == "rescore"
        rescore(; (k => v for (k, v) in kw if k != :only)...)
    else
        o = get(kw, :out, joinpath(@__DIR__, "out", "same_build"))
        same_build_main(; out = o)
        rescore(; out = o)
    end
end
