# score.jl (tower): the words models of joint order 1 to 4 (reduced_model.jl's builds in out/builds; joint order 3 the stored
# build) on the record with both motions (gm14_6T1 and the vertical letter at 0.6667 of its peak) at seven sizes
# (Section 6.3.3, Joint order and size of the motion; Figure 6.6, fig:E-lead): tip drift and base shear, the whole-record relative L2
# against the finer reference (T1/1600 at size 1, T1/800 elsewhere) and against T1/400, with the full model's own step error (T1/400
# against the finer run); the local slopes between sizes; the smallest size at which each line exceeds the reference's own error. The
# references: the stored runs in fixtures/ and, for the sizes this machine ran, full_model.jl's runs in out/fom/ (absent ones are left
# out). Before the sizes, the check of a rebuild of joint order 3 (out/builds/..._q3.jls, if there) against the stored build.
#
#   main(; out = joinpath(@__DIR__, "out", "results_<yyyymmdd_HHMM>"))
#     writes build.txt, gate.txt, f_sizes.csv, f_slopes.csv, f_meets.csv
#
# The runs of full_model.jl are found only under the tags of ref_file below: run full_model.jl
# with tag=ball_gm14_vh0.6667_x<s>_npt400 (npt800, or _npt400_ntol1e-12 with ntol=1e-12); its default tag is not looked for.
#
# From Git Bash: julia --project="$EX" score.jl
using MORFETransients, Dates
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
using MORFETransients.OnlineIntegration: integrate_product

function readobs(f)
    (
        A = [parse.(Float64, split(l, ","))
             for l in filter(l -> !startswith(l, "#"), readlines(f))[2:end]];
        (; t = [a[2] for a in A], tip = [a[3] for a in A], shear = [a[5] for a in A]))
end
const PCFOM = joinpath(@__DIR__, "out", "fom")      # full_model.jl's runs on this machine
tagof(s) = s == round(s) ? string(Int(s)) : string(s)
function ref_file(s, kind)
    if kind == "400"
        s == 1 && return joinpath(INV, "night_2026-11-22", "runs", "b_tower", "fom",
            "fsturm_3x3_nz25_ball_R2.5_b1_jls_gm14_6T1_vh0.6667_npt400", "obs.csv")
        s in (2.0, 3.0) && return joinpath(INV, "night_2026-11-27", "runs", "fom",
            "ball_gm14_vh0.6667_x$(tagof(s))_npt400", "obs.csv")
        return joinpath(PCFOM, "ball_gm14_vh0.6667_x$(tagof(s))_npt400", "obs.csv")
    elseif kind == "400ntol"
        return joinpath(PCFOM, "ball_gm14_vh0.6667_x$(tagof(s))_npt400_ntol1e-12", "obs.csv")
    elseif kind == "finer"      # T1/800 (size 1: the stored T1/1600)
        s == 1 && return joinpath(INV, "night_2026-11-27", "runs", "fom",
            "ball_gm14_vh0.6667_npt1600", "obs.csv")
        return joinpath(PCFOM, "ball_gm14_vh0.6667_x$(tagof(s))_npt800", "obs.csv")
    end
end
include(joinpath(@__DIR__, "..", "common", "Errors.jl"))    # relative_l2

function main(;
        out = joinpath(@__DIR__, "out", "results_" * Dates.format(now(), "yyyymmdd_HHMM")))
    LinearAlgebra.BLAS.set_num_threads(1)
    OUT = mkpath(out)
    S = ball_setup()
    T1 = S.T1
    h = T1 / 400
    n = 2400
    pc = deserialize(joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls"))
    tsay("stored build loaded: ", length(pc.rates), " factors")
    open(joinpath(OUT, "build.txt"), "w") do io
        println(io, "stored build: night_2026-11-25/runs/ball_vh_prom1-3_wc_l2_p7_q3.jls; type ", typeof(pc))
        println(io, "fields: ", join(string.(propertynames(pc)), " "))
        if :truncation in propertynames(pc)
            tr = pc.truncation
            println(io, "truncation fields: ", join(string.(propertynames(tr)), " "))
            for k in propertynames(tr)
                println(io, "  ", k, " = ", first(repr(getproperty(tr, k)), 400))
            end
        end
    end
    acc, tend, _, HACC, HDT = record_acceleration(GM14)
    av = vertical_letter(HACC, HDT, 0.6667 * maximum(abs, HACC))
    Xof(sub) = hcat([acc((j - 1) * h / (2sub)) for j in 1:(2n * sub + 1)],
        [av((j - 1) * h / (2sub)) for j in 1:(2n * sub + 1)])
    X1 = Xof(1)
    function load_ref(s, kind)
        f = ref_file(s, kind)
        isfile(f) || return nothing
        F = readobs(f)
        m = length(F.tip)
        st = (m - 1) ÷ n
        (m - 1) % n == 0 || error("$f: $m samples")
        idx = 1:st:m
        abs(F.t[idx[2]] / h - 1) < 1e-8 || error("$f: step")
        return (; tip = F.tip[idx], shear = F.shear[idx], every = st)
    end
    BD = joinpath(@__DIR__, "out", "builds")
    BUILDS = [("joint 1 (letter 1)", 1, joinpath(BD, "ball_vh_prom1-3_wc_l1_p7_q1.jls")),
        ("joint 2 (letter 2)", 2, joinpath(BD, "ball_vh_prom1-3_wc_l2_p7_q2.jls")),
        ("joint 3 (letter 2) stored", 3,
            joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls")),
        ("joint 4 (letter 2)", 4, joinpath(BD, "ball_vh_prom1-3_wc_l2_p7_q4.jls"))]
    GATE = joinpath(BD, "ball_vh_prom1-3_wc_l2_p7_q3.jls")
    SZ = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    R4 = Dict(s => load_ref(s, "400") for s in SZ)
    RF = Dict(s => load_ref(s, "finer") for s in SZ)
    for s in SZ
        tsay(@sprintf("size %-4g T1/400 %s, finer %s", s,
            R4[s] === nothing ? "absent" : "here",
            RF[s] === nothing ? "absent" : (s == 1 ? "T1/1600" : "T1/800")))
    end
    romb(c, s) = (o = integrate_product(c, h, s .* X1);
        (; tip = real.(o.obs[1, :]), shear = real.(o.obs[3, :]), blowup = o.blowup))
    open(joinpath(OUT, "gate.txt"), "w") do io
        if isfile(GATE)
            g = deserialize(GATE)
            a = romb(g, 1.0)
            b = romb(pc, 1.0)
            R = R4[1.0]
            et = relative_l2(a.tip, R.tip)
            es = relative_l2(a.shear, R.shear)
            st = relative_l2(b.tip, R.tip)
            ss = relative_l2(b.shear, R.shear)
            ok = abs(et - st) <= 1e-6 * st && abs(es - ss) <= 1e-6 * ss
            msg = @sprintf("gate: PC rebuild of joint 3 at size 1 vs T1/400: tip %.8e shear %.8e; stored build %.8e %.8e; difference between the two builds' outputs tip %.2e shear %.2e; %s",
                et, es, st, ss, relative_l2(a.tip, b.tip),
                relative_l2(a.shear, b.shear), ok ? "PASS (1e-6)" : "FAIL (1e-6)")
        else
            msg = "gate: the PC rebuild of joint 3 is not there"
        end
        println(io, msg)
        tsay(msg)
    end
    E = Dict{Tuple{Int, String, Float64, String}, Float64}()
    STEP = Dict{Tuple{String, Float64}, Float64}()
    io = open(joinpath(OUT, "f_sizes.csv"), "w")
    println(io,
        "# F: builds of joint order J with the stored masters (FE 1 3) and kept slaves, both loads; whole-record relative L2 at h = T1/400; finer = T1/1600 at size 1, T1/800 elsewhere; ref_step = full model T1/400 against the finer run (its own step error)")
    println(io,
        "size,joint,build,err_tip_vs_400,err_shear_vs_400,err_tip_vs_finer,err_shear_vs_finer,ref_step_tip,ref_step_shear,blowup")
    for (nm, J, f) in BUILDS
        isfile(f) || (tsay("absent: ", nm); continue)
        c = J == 3 ? pc : deserialize(f)
        tsay("loaded ", nm, ": ", length(c.rates), " factors")
        for s in SZ
            a = R4[s]
            b = RF[s]
            o = romb(c, s)
            e4t = a === nothing ? NaN : relative_l2(o.tip, a.tip)
            e4s = a === nothing ? NaN : relative_l2(o.shear, a.shear)
            eft = b === nothing ? NaN : relative_l2(o.tip, b.tip)
            efs = b === nothing ? NaN : relative_l2(o.shear, b.shear)
            rst = (a === nothing || b === nothing) ? NaN : relative_l2(a.tip, b.tip)
            rss = (a === nothing || b === nothing) ? NaN : relative_l2(a.shear, b.shear)
            E[(J, "tip", s, "finer")] = eft
            E[(J, "shear", s, "finer")] = efs
            E[(J, "tip", s, "400")] = e4t
            E[(J, "shear", s, "400")] = e4s
            STEP[("tip", s)] = rst
            STEP[("shear", s)] = rss
            @printf(io, "%g,%d,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n",
                s, J, nm, e4t, e4s, eft, efs, rst, rss, o.blowup)
            tsay(@sprintf("J %d size %-4g vs400 %.4e %.4e  vsfiner %.4e %.4e  ref step %.3e %.3e%s",
                J, s, e4t, e4s, eft, efs, rst, rss, o.blowup > 0 ? "  BLOWUP" : ""))
        end
    end
    close(io)
    open(joinpath(OUT, "f_slopes.csv"), "w") do io
        println(io,
            "# F: local slope between neighbouring sizes = log(e2/e1)/log(s2/s1); finer reference unless marked")
        println(io, "joint,readout,reference,s1,s2,e1,e2,slope")
        for J in sort(unique([k[1] for k in keys(E)])), ro in ("tip", "shear"),
            rf in ("finer", "400")
            ss = [s for s in SZ if isfinite(get(E, (J, ro, s, rf), NaN))]
            for i in 1:(length(ss) - 1)
                e1 = E[(J, ro, ss[i], rf)]
                e2 = E[(J, ro, ss[i + 1], rf)]
                @printf(io, "%d,%s,%s,%g,%g,%.6g,%.6g,%.3f\n", J, ro,
                    rf == "finer" ? "finer" : "T1/400", ss[i], ss[i + 1],
                    e1, e2, log(e2 / e1) / log(ss[i + 1] / ss[i]))
            end
        end
        for ro in ("tip", "shear")
            ss = [s for s in SZ if isfinite(get(STEP, (ro, s), NaN))]
            for i in 1:(length(ss) - 1)
                e1 = STEP[(ro, ss[i])]
                e2 = STEP[(ro, ss[i + 1])]
                @printf(io,
                    "full model step,%s,finer,%g,%g,%.6g,%.6g,%.3f\n", ro, ss[i], ss[i + 1], e1, e2,
                    log(e2 / e1) / log(ss[i + 1] / ss[i]))
            end
        end
    end
    open(joinpath(OUT, "f_meets.csv"), "w") do io
        println(io,
            "# F: per joint order and readout, the smallest size at which the error against the finer reference exceeds the full model's own step error at that size (read from the table, no interpolation); 'never' if at no size")
        println(io, "joint,readout,below_at_sizes,first_size_above")
        for J in sort(unique([k[1] for k in keys(E)])), ro in ("tip", "shear")

            ss = [s
                  for s in SZ
                  if isfinite(get(E, (J, ro, s, "finer"), NaN)) &&
                isfinite(get(STEP, (ro, s), NaN))]
            below = [s for s in ss if E[(J, ro, s, "finer")] <= STEP[(ro, s)]]
            above = [s for s in ss if E[(J, ro, s, "finer")] > STEP[(ro, s)]]
            println(io, J, ",", ro, ",", join(below, " "), ",",
                isempty(above) ? "never" : string(minimum(above)))
        end
    end
    tsay("score done: ", OUT)
end

function parse_args(args)
    Dict(Symbol(first(split(a, "="; limit = 2))) => String(last(split(a, "="; limit = 2)))
    for a in args)
end
abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
