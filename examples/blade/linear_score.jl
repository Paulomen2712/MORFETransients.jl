# linear_score.jl (blade): the linear full model on the eight records of Figure blade_error_per_record (Figure 6.11,
# fig:E-blade-marks; Section 6.4 (Turbine blade under pressure loads)): the full mesh model (full_model.jl) at 1e-5 of the load, its
# tip times (record level / run level) on each stored record's grid against the stored nonlinear record; E_linear = relative L2 of the
# tip over the whole record.
#
#   runs(; out = joinpath(@__DIR__, "out", "linear"))   the six full-model runs, one after the other (about 80 min here)
#   score(; fom = joinpath(out, "fom"), out)          writes <out>/linear_blade.csv and <out>/linear_histories/
#     a1_rules/a1_blade_errors.csv is not on this machine: its five columns (E_words_two_letters, E_words_one_letter,
#     E_load_projected, E_condensation_4) are taken from the stored linear_blade.csv; E_words_mc_blade from mc_blade.csv.
#
# From Git Bash: julia --project="$EX" linear_score.jl            (runs, then score)
#                julia --project="$EX" linear_score.jl score_only=1 fom=<runs folder> out=<folder>   (fom: the folder of the six runs)
using Printf, LinearAlgebra
const LB = @__DIR__
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
const LFIX = thesis_data("blade", "fixtures", "investigations")
const LREC = joinpath(LFIX, "afternoon_2026-11-13", "blade_rom", "data", "pulse")
const LSTORED = joinpath(LFIX, "day_2026-12-02", "BLADE")
const LMC = joinpath(LFIX, "pm_2026-11-22", "runs", "mc_master_curves", "mc_blade.csv")
const T1P, T1S, T1R, LV = 0.14913488661612775, 0.595824, 0.074478, 1e5
const TQ, TS, TPR = "pulse_P0_0p149135_tp0p25_npt400", "pulse_P0_0p595824_tp0p0625_npt800",
"pulse_P0_0p074478_npt400"
const LRECORDS = [  # name (as a1/mc), record dir, run dir, factor (b2_score.py's list, production 1e-5)
    ("pulse T1, full load", "pulse_P0_7447p8_npt400", TPR, 7447.8 / T1R),
    ("pulse T1, half load", "pulse_P0_3723p9_npt400", TPR, 3723.9 / T1R),
    ("pulse T1/4", "pulse_P0_14913p5_tp0p25_npt400", TQ, 14913.488661612775 / T1P),
    ("pulse T1/4, half impulse", "pulse_P0_7456p74_tp0p25_npt400", TQ, 7456.744331 / T1P),
    ("pulse T1/16", "pulse_P0_59582p4_tp0p0625_npt800", TS, 59582.4 / T1S),
    ("random path 1", "noise_sines_npt400", "noise_sines_s1em5_npt400", LV),
    ("random path 2", "noise_sines_p2_npt400", "noise_sines_p2_s1em5_npt400", LV),
    ("random path 3", "noise_sines_p3_npt400", "noise_sines_p3_s1em5_npt400", LV)
]
# the six runs of b2_chain3.sh (shortest first), as full_model.jl's keywords
const LRUNS = [(; p0 = 0.14913488661612775, tp = 0.25, periods = 6.25, npt = 400),
    (; p0 = 0.595824, tp = 0.0625, periods = 4.0625, npt = 800),
    (; p0 = 0.074478, tp = 1.0, periods = 16.0, npt = 400),
    [(; p0 = 1.0, tp = 1.0, periods = 20.0, npt = 400,
         sines = joinpath(LSTORED, "fom", "sines", "$(f)_s1em5.csv"))
     for f in ("sines", "sines_p2", "sines_p3")]...]

function _lsplit(l)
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
function lcol(f, n)
    L = filter(l -> !startswith(l, "#") && !isempty(l), readlines(f))
    hd = _lsplit(L[1])
    k = findfirst(==(n), hd)
    [parse(Float64, _lsplit(l)[k]) for l in L[2:end]]
end
_py(x::Float64) = (s = repr(x); s)                                    # Python's str(float): the shortest repr, as Julia's
_g12(x) = (s = @sprintf("%.12g", x); s)
_q(s) = occursin(',', s) ? "\"$s\"" : s

function runs(; out = joinpath(LB, "out", "linear"))
    include(joinpath(LB, "full_model.jl"))
    for r in LRUNS
        kw = haskey(r, :sines) ?
             (; p0 = r.p0, periods = r.periods, npt = r.npt, sines = r.sines) :
             (; p0 = r.p0, tp = r.tp, periods = r.periods, npt = r.npt)
        Base.invokelatest(main; kw..., out = joinpath(out, "fom"))
    end
end

function score(; out = joinpath(LB, "out", "linear"), fom = joinpath(out, "fom"))
    S = filter(l -> !startswith(l, "#"), readlines(joinpath(LSTORED, "linear_blade.csv")))
    shd = _lsplit(S[1])
    stored = Dict(_lsplit(l)[1] => Dict(zip(shd, _lsplit(l))) for l in S[2:end])
    mc = Dict{String, String}()
    let L = filter(l -> !startswith(l, "#"), readlines(LMC))
        hd = _lsplit(L[1])
        for l in L[2:end]
            r = Dict(zip(hd, _lsplit(l)))
            r["model"] == "two letters, 1 master pair(s)" && (mc[r["record"]] = r["E"])
        end
    end
    HD = mkpath(joinpath(out, "linear_histories"))
    io = open(joinpath(out, "linear_blade.csv"), "w")
    println(io,
        "# blade, linear full model (full_model.jl at 1e-5 of the load, response x record level / run level) against the stored nonlinear records; relative L2 of the tip over the whole record on the record grid; beside: stored errors (a1_rules/a1_blade_errors.csv is not on this machine: E_words_two_letters, E_words_one_letter, E_load_projected, E_condensation_4 copied from the stored linear_blade.csv of day_2026-12-02/BLADE) and mc_blade two letters 1 master (unpruned) (linear_score.jl, port of b2_score.py)")
    println(io,
        "record,record_dir,linear_run,factor,steps,E_linear,E_words_two_letters,E_words_mc_blade,E_words_one_letter,E_load_projected,E_condensation_4,E_linear_over_E_words,nonlinear_enough_10x")
    for (name, rd, run, fac) in LRECORDS
        fr = joinpath(fom, run, "obs.csv")
        isfile(fr) || (println("missing run ", run); continue)
        yr = lcol(joinpath(LREC, rd, "obs.csv"), "tip_disp_m")
        tr = lcol(joinpath(LREC, rd, "obs.csv"), "time_s")
        yl = lcol(fr, "tip_disp_m") .* fac
        length(yl) < length(yr) && (
            println("$name: linear run has $(length(yl)) of $(length(yr)) samples - not scored");
            continue)
        yl = yl[1:length(yr)]
        E = norm(yl .- yr) / norm(yr)
        st = stored[name]
        ew = parse(Float64, st["E_words_two_letters"])
        println(io,
            join(
                (_q(name), rd, run, _py(fac), length(yr) - 1, _py(E),
                    st["E_words_two_letters"], get(mc, name, ""), st["E_words_one_letter"],
                    st["E_load_projected"], st["E_condensation_4"], _py(E / ew), E >= 10ew ?
                                                                                 "yes" :
                                                                                 "no"),
                ","))
        open(joinpath(HD, rd * "_linear.csv"), "w") do h
            @printf(h,
                "# linear tip displacement (m) on the stored record grid: run %s x %s\nstep,time_s,tip_linear_m,tip_record_m\n",
                run, @sprintf("%.10g", fac))
            for i in eachindex(yr)
                println(h, i - 1, ",", _g12(tr[i]), ",", _g12(yl[i]), ",", _g12(yr[i]))
            end
        end
        @printf("%-26s E_linear %.4g  words %.3g  (ratio %.1f)\n", name, E, ew, E / ew)
    end
    close(io)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = Dict(Symbol(split(a, "=")[1]) => String(split(a, "="; limit = 2)[2]) for a in ARGS)
    if get(kw, :score_only, "") == "1"
        score(; out = kw[:out], fom = get(kw, :fom, joinpath(kw[:out], "fom")))
    else
        o = get(kw, :out, joinpath(LB, "out", "linear"))
        runs(; out = o)
        score(; out = o)
    end
end
