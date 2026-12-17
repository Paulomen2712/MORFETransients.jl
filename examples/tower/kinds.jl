# kinds.jl (tower): the stored words model of the thesis (joint order 3, two letters; the stored build, loaded) read
# as its three kinds, on the record with both motions (gm14_6T1 and the vertical letter at 0.6667 of the horizontal peak) at seven
# sizes (Section 6.3.3, Joint order and size of the motion; Figures tower_state_error and catalogue_tower, not in the thesis):
#   load projected  the same build with every factor's drive set to zero: dz/dt = R(z) + g_M x, y = W(z) (no word is driven);
#   one letter      the same build with every monomial of two or more letters taken out of its rows and readouts;
#   two letters     the build as it is.
# Each at h = T1/400 (and, for sizes 0.25, 0.5 and 1, at h/4 with the input on the finer grid, readouts at the record's times)
# against the full model at T1/400, at T1/400 with Newton tolerance 1e-12, and at the finer step (T1/800; size 1 the stored
# T1/1600): whole-record relative L2 of the tip drift and the base shear over the 2401 samples. The references are those of
# score.jl (the stored runs in fixtures/ and this machine's runs in out/fom/; an absent one is left out).
#
#   main(; out = joinpath(@__DIR__, "out", "kinds_<yyyymmdd_HHMM>"))
#     writes build.txt, fom_steps.csv, d1_size025.csv, d2_sizes.csv, d2_slopes.csv (d_rom.jl's names and columns)
#
# From Git Bash: julia --project="$EX" kinds.jl
include(joinpath(@__DIR__, "score.jl"))       # model, loads, the references (ref_file, readobs, tagof), relative_l2

# the kinds
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))   # load_projected, projection_of, one_letter_of
const KINDS = (("load projected", projection_of),
    ("one letter", one_letter_of), ("two letters", identity))
const SIZES = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

"the record with both motions on the grid of step h/sub (three samples per step), size 1"
function both_motions(h, n, sub)
    acc, _, _, HACC, HDT = record_acceleration(GM14)
    av = vertical_letter(HACC, HDT, 0.6667 * maximum(abs, HACC))
    return hcat([acc((j - 1) * h / (2sub)) for j in 1:(2n * sub + 1)],
        [av((j - 1) * h / (2sub)) for j in 1:(2n * sub + 1)])
end

function kinds_main(;
        out = joinpath(@__DIR__, "out", "kinds_" * Dates.format(now(), "yyyymmdd_HHMM")))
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
    X1 = both_motions(h, n, 1)
    X4 = both_motions(h, n, 4)
    function load_ref(s, kind)
        f = ref_file(s, kind)
        (f === nothing || !isfile(f)) && return nothing
        F = readobs(f)
        m = length(F.tip)
        st = (m - 1) ÷ n
        (m - 1) % n == 0 || error("$f: $m samples")
        idx = 1:st:m
        abs(F.t[idx[2]] / h - 1) < 1e-8 || error("$f: step")
        return (; tip = F.tip[idx], shear = F.shear[idx], every = st)
    end
    rom(g, s, sub) = (o = integrate_product(g(pc), h / sub, s .* (sub == 1 ? X1 : X4));
        idx = 1:sub:size(o.obs, 2);
        (; tip = real.(o.obs[1, idx]), shear = real.(o.obs[3, idx]), blowup = o.blowup))
    REF = Dict((s, k) => load_ref(s, k) for s in SIZES for k in ("400", "400ntol", "finer"))
    for s in SIZES, k in ("400", "400ntol", "finer")

        tsay(@sprintf("reference size %-4g %-8s %s", s, k,
            REF[(s, k)] === nothing ? "absent" : "every $(REF[(s, k)].every)"))
    end
    open(joinpath(OUT, "fom_steps.csv"), "w") do io
        println(io,
            "# full model at size s: T1/400 against the finer run (T1/800; size 1 T1/1600), and T1/400 against T1/400 with Newton tolerance 1e-12; whole-record relative L2 at the 2401 common samples")
        println(io, "size,pair,err_tip,err_shear")
        for s in SIZES
            a = REF[(s, "400")]
            a === nothing && continue
            for (k, nm) in (("finer", s == 1 ? "T1/400 vs T1/1600" : "T1/400 vs T1/800"),
                ("400ntol", "T1/400 vs T1/400 Newton 1e-12"))
                b = REF[(s, k)]
                b === nothing && continue
                @printf(io, "%g,%s,%.6g,%.6g\n", s, nm, relative_l2(a.tip, b.tip),
                    relative_l2(a.shear, b.shear))
            end
        end
    end
    open(joinpath(OUT, "d1_size025.csv"), "w") do io
        println(io,
            "# D.1: reduced models (stored build) at step h = T1/400 and h/4, against the full model at T1/400, T1/400 with Newton tolerance 1e-12, and the finer run; whole-record relative L2")
        println(io, "size,model,rom_step,reference,err_tip,err_shear,blowup")
        for s in (0.25, 0.5, 1.0), (nm, g) in KINDS, sub in (1, 4)
            o = rom(g, s, sub)
            for k in ("400", "400ntol", "finer")
                R = REF[(s, k)]
                R === nothing && continue
                et = relative_l2(o.tip, R.tip)
                es = relative_l2(o.shear, R.shear)
                @printf(io, "%g,%s,%s,%s,%.6g,%.6g,%d\n",
                    s,
                    nm,
                    sub == 1 ? "h" : "h/4",
                    k == "400" ? "T1/400" :
                    k == "400ntol" ? "T1/400 Newton 1e-12" :
                    (s == 1 ? "T1/1600" : "T1/800"),
                    et,
                    es, o.blowup)
            end
            if sub == 4
                o1 = rom(g, s, 1)
                @printf(io,
                    "%g,%s,h vs h/4,(reduced model's own step difference),%.6g,%.6g,%d\n",
                    s, nm, relative_l2(o1.tip, o.tip),
                    relative_l2(o1.shear, o.shear), o.blowup)
            end
        end
    end
    E = Dict{Tuple{String, String, Float64, String}, Float64}()
    open(joinpath(OUT, "d2_sizes.csv"), "w") do io
        println(io,
            "# D.2: reduced models at step h against the full model at T1/400 and the finer reference (T1/800; size 1 T1/1600); ref_step = the full model's T1/400 against the finer run")
        println(io,
            "size,model,err_tip_vs_400,err_shear_vs_400,err_tip_vs_finer,err_shear_vs_finer,ref_step_tip,ref_step_shear,blowup")
        for s in SIZES, (nm, g) in KINDS

            a = REF[(s, "400")]
            b = REF[(s, "finer")]
            (a === nothing && b === nothing) && continue
            o = rom(g, s, 1)
            e4t = a === nothing ? NaN : relative_l2(o.tip, a.tip)
            e4s = a === nothing ? NaN : relative_l2(o.shear, a.shear)
            eft = b === nothing ? NaN : relative_l2(o.tip, b.tip)
            efs = b === nothing ? NaN : relative_l2(o.shear, b.shear)
            rst = (a === nothing || b === nothing) ? NaN : relative_l2(a.tip, b.tip)
            rss = (a === nothing || b === nothing) ? NaN : relative_l2(a.shear, b.shear)
            E[(nm, "tip", s, "400")] = e4t
            E[(nm, "shear", s, "400")] = e4s
            E[(nm, "tip", s, "finer")] = eft
            E[(nm, "shear", s, "finer")] = efs
            E[("full model step", "tip", s, "finer")] = rst
            E[("full model step", "shear", s, "finer")] = rss
            @printf(io,
                "%g,%s,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%d\n", s, nm, e4t, e4s, eft, efs, rst, rss,
                o.blowup)
            tsay(@sprintf("size %-4g %-15s vs400 %.4e %.4e  vsfiner %.4e %.4e  ref step %.3e %.3e",
                s, nm, e4t, e4s, eft, efs, rst, rss))
        end
    end
    open(joinpath(OUT, "d2_slopes.csv"), "w") do io
        println(io,
            "# D.2: local slope between neighbouring sizes = log(e2/e1)/log(s2/s1), sizes 1 to 3 present in d2_sizes.csv")
        println(io, "model,readout,reference,s1,s2,e1,e2,slope")
        for nm in ("load projected", "one letter", "two letters", "full model step"),
            ro in ("tip", "shear"), rf in ("400", "finer")
            nm == "full model step" && rf == "400" && continue
            ss = [s for s in SIZES if s >= 1 && isfinite(get(E, (nm, ro, s, rf), NaN))]
            for i in 1:(length(ss) - 1)
                e1 = E[(nm, ro, ss[i], rf)]
                e2 = E[(nm, ro, ss[i + 1], rf)]
                @printf(io, "%s,%s,%s,%g,%g,%.6g,%.6g,%.3f\n", nm, ro,
                    rf == "400" ? "T1/400" : "finer", ss[i], ss[i + 1],
                    e1, e2, log(e2 / e1) / log(ss[i + 1] / ss[i]))
            end
        end
    end
    tsay("kinds done: ", OUT)
end

abspath(PROGRAM_FILE) == @__FILE__() && kinds_main(; parse_args(ARGS)...)
