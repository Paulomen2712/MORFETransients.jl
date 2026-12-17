# readouts.jl (tower): the four readouts of the tower on the record with both motions (Section 6.3 (Television tower under an
# earthquake), Table 7.2 of an earlier draft and Figure tower_error_by_masters, not in the thesis). Two tables:
#   i4_compare: the full model at T1/400 and T1/800 and the stored reduced models (vertical_split.jl's i2_series_raw.csv, T1/400)
#     against the full model at T1/1600: relative L2 over the whole record on the T1/400 grid, tip and ball drift, base shear and
#     moment.
#   dots: the figure's markers, each model's error against the full model at T1/400 over the whole record: the words {1 3}, the
#     words {1} and the load projected {1 3} from i2_series_raw.csv (the same record, step
#     and full model), the condensation and plain Galerkin on four pairs read from the stored scores
#     (b_tower/score/b4_gm14_vh067/scores.csv; their runs are not carried). The figure's stored table ball_readouts_dots_2911.csv
#     has no stored writer.
#
#   main(; series = joinpath(@__DIR__, "out", "vertical_split", "i2_series_raw.csv"), out = joinpath(@__DIR__, "out", "readouts"))
#     writes <out>/i4_compare.csv and <out>/ball_readouts_dots_2911.csv
#
# From Git Bash: julia --project="$EX" readouts.jl          (after vertical_split.jl; seconds)
#                julia --project="$EX" readouts.jl series=<an i2_series_raw.csv> out=<folder>
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using Printf, LinearAlgebra
const RFIX = thesis_data("tower", "fixtures")
const RINV = joinpath(RFIX, "investigations")

function _rq(l)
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
function _rfom(p)                                   # i4_compare.py's fom(): the four readouts of a full-model obs.csv
    L = [l for l in readlines(p) if !startswith(l, "#") && !isempty(l)]
    hd = _rq(L[1])
    A = [_rq(l) for l in L[2:end]]
    Dict(k => [parse(Float64, a[findfirst(==(c), hd)]) for a in A]
    for (k, c) in (("tip", "tip_drift_mm"), ("ball", "ball_drift_mm"),
        ("shear", "base_shear_N"), ("moment", "base_moment_Nmm")))
end
function _rseries(p)
    L = [l for l in readlines(p) if !isempty(l)]
    hd = _rq(L[1])
    A = [parse.(Float64, split(l, ",")) for l in L[2:end]]
    Dict(hd[j] => [a[j] for a in A] for j in eachindex(hd))
end
function _rrel(a, b)
    (m = min(length(a), length(b));
        sqrt(sum((a[i] - b[i])^2 for i in 1:m) / sum(b[i]^2 for i in 1:m)))
end
const RK = ("tip", "ball", "shear", "moment")

function i4_compare(; series, out)
    F16 = _rfom(joinpath(
        RINV, "night_2026-11-27", "runs", "fom", "ball_gm14_vh0.6667_npt1600", "obs.csv"))
    F8 = _rfom(joinpath(
        RINV, "night_2026-11-26", "runs", "fom", "ball_gm14_vh0.6667_npt800", "obs.csv"))
    F4 = _rfom(joinpath(RINV, "night_2026-11-22", "runs", "b_tower", "fom",
        "fsturm_3x3_nz25_ball_R2.5_b1_jls_gm14_6T1_vh0.6667_npt400", "obs.csv"))
    length(F16["tip"]) - 1 == 9600 ||
        error("the T1/1600 run has $(length(F16["tip"]) - 1) steps")
    S = _rseries(series)
    mkpath(out)
    open(joinpath(out, "i4_compare.csv"), "w") do io
        println(io,
            "# tower headline record (gm14 H+V), relative L2 over the whole record on the T1/400 grid against the full model at T1/1600 (readouts.jl, port of i4_compare.py)")
        println(io, "row,tip,ball,shear,moment")
        row(name, d) = (v = [_rrel(d[k], F16[k][1:4:end]) for k in RK];
            println(io, name, ",", join((@sprintf("%.4e", x) for x in v), ","));
            @printf("%-40s %s\n", name, join((@sprintf("%.3e", x) for x in v), "  ")))
        row("full model T1/400", F4)
        row("full model T1/800", Dict(k => F8[k][1:2:end] for k in RK))
        for m in ("words {1 3}", "one letter {1 3}", "projection {1 3}", "words {1}", "projection {1}")
            row("$m (T1/400)", Dict(k => S["$m|HV|$k"] for k in RK))
        end
    end
end

function dots(; series, out)
    S = _rseries(series)
    LN = Dict("tip" => "tip drift", "ball" => "ball drift", "shear" => "base shear", "moment" => "base moment")
    sc = Dict{Tuple{String, String}, String}()
    for l in readlines(joinpath(RINV, "night_2026-11-22", "runs", "b_tower",
        "score", "b4_gm14_vh067", "scores.csv"))
        (startswith(l, "#") || startswith(l, "model")) && continue
        r = _rq(l)
        r[3] == "whole record" && (sc[(r[1], r[2])] = r[4])
    end
    mkpath(out)
    open(joinpath(out, "ball_readouts_dots_2911.csv"), "w") do io
        println(io,
            "# ball tower, both ground motions: relative error of four readouts, one marker each (no stems) (words and load projected: vertical_split.jl's i2_series_raw.csv against its full model at T1/400, as r2_ball_vertical.csv; condensation and Galerkin from b4_gm14_vh067/scores.csv) (readouts.jl)")
        println(io, "readout,model,relative_error")
        for k in RK
            full = S["full|HV|$k"]
            for (lab, m) in (
                ("words, two pairs", "words {1 3}"), ("words, one pair", "words {1}"),
                ("load projected, two pairs", "projection {1 3}"))
                println(io, LN[k], ",\"", lab, "\",",
                    repr(norm(S["$m|HV|$k"] .- full) / norm(full)))
            end
            println(io, LN[k], ",\"static condensation, 4 pairs\",",
                sc[("condensation 4 pairs (RK4 at T1/800)", LN[k])])
            println(io, LN[k], ",\"plain Galerkin, 4 pairs\",",
                sc[("plain Galerkin 4 pairs (RK4 at T1/800)", LN[k])])
        end
    end
end

function readouts_main(;
        series = joinpath(@__DIR__, "out", "vertical_split", "i2_series_raw.csv"),
        out = joinpath(@__DIR__, "out", "readouts"))
    i4_compare(; series, out)
    dots(; series, out)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = Dict(Symbol(split(a, "=")[1]) => String(split(a, "="; limit = 2)[2]) for a in ARGS)
    readouts_main(; kw...)
end
