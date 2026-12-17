# joint_orders.jl (blade): the blade's reduced model at joint orders 1, 2, 3 (Section 6.4 (Turbine blade under pressure loads), the
# joint orders of the words model): masters FE {1 3 2}, kernel BLADE_KERNEL less the masters (the stored six), two letters, master
# order 3, joint order q; each build scored on the four stored pulse records (one period full and half load, quarter and sixteenth
# period), with the load projected (the same build with its drive set to zero). Error: tip displacement, whole-record relative L2
# against the stored full model at the record's step; the reference's own error 4/3 ||y_record - y_twin|| / ||y_record|| over the span
# of its half-step twin, and the model's error over that same span. Joint order 4 is refused by the package at master order 3.
#
#   main(; joints = [1, 2, 3], out = joinpath(@__DIR__, "out", "joint_orders"))
#     writes <out>/blade_joint_errors.csv (blade_joint.jl's columns), <out>/blade_joint_<record>_p3_q<q>_tip.csv,
#     <out>/joint_orders_blade.csv (score_joint.py's columns for the blade)
#   score(; out) scores the tip files in <out> (also the stored ones, for the port's gate)
#
# From Git Bash: julia --project="$EX" joint_orders.jl joints=1,2,3
const BL = @__DIR__
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
ENV["MORFE_DATA"] = thesis_data("blade", "fixtures", "investigations")
module FigureMetrics end
include(joinpath(BL, "lib", "blade_case.jl"))
using MORFETransients, LinearAlgebra, SparseArrays, Printf
using MORFETransients.StochasticParametrisationMethod: spectral_pair, parametrise
using MORFETransients.OnlineIntegration: integrate_product
tsay(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
const PDIR = joinpath(
    ENV["MORFE_DATA"], "afternoon_2026-11-13", "blade_rom", "data", "pulse")
const RECS = ["pulse_P0_7447p8_npt400", "pulse_P0_3723p9_npt400",
    "pulse_P0_14913p5_tp0p25_npt400", "pulse_P0_59582p4_tp0p0625_npt800"]
const NAMES = Dict(
    "pulse_P0_7447p8_npt400" => ("one-period pulse, full load", "pulse_P0_7447p8_npt800"),
    "pulse_P0_3723p9_npt400" => ("one-period pulse, half load", "pulse_P0_3723p9_npt800"),
    "pulse_P0_14913p5_tp0p25_npt400" =>
        ("quarter-period pulse", "pulse_P0_14913p5_tp0p25_npt800"),
    "pulse_P0_59582p4_tp0p0625_npt800" =>
        ("sixteenth-period pulse", "pulse_P0_59582p4_tp0p0625_npt1600"))
relL2(a, b) = norm(a .- b) / norm(b)
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))   # load_projected, projection_of, one_letter_of
projected_load(c) = load_projected(c)

function obs(tag)                                   # (t, tip) of a stored record, columns 2 and tip_disp_m
    L = readlines(joinpath(PDIR, tag, "obs.csv"))
    hd = split(L[1], ",")
    k = findfirst(==("tip_disp_m"), hd)
    A = [split(l, ",") for l in L[2:end]]
    (parse.(Float64, getindex.(A, 2)), parse.(Float64, getindex.(A, k)))
end
function readrec(tag, T1)
    man = Dict(split(l, ",", limit = 2)[1] => split(l, ",", limit = 2)[2]
    for l in readlines(joinpath(PDIR, tag, "manifest.csv"))[2:end])
    P0 = parse(Float64, man["P0_Pa"])
    TP = haskey(man, "TP_over_T1") ? parse(Float64, man["TP_over_T1"]) : 1.0
    npt = parse(Int, man["steps_per_T1"])
    _, y = obs(tag)
    n = length(y) - 1
    h = T1 / npt
    load = t -> (0 <= t <= TP * T1) ? P0 * 0.5 * (1 - cos(2π * t / (TP * T1))) : 0.0
    (; tag, P0, TP, npt, y, n, h, X = [load((j - 1) * h / 2) for j in 1:(2n + 1)])
end

function main(; joints = [1, 2, 3], out = joinpath(@__DIR__, "out", "joint_orders"))
    BLAS.set_num_threads(1)
    OUT = mkpath(out)
    C = blade_chart_case(; nev = maximum(BLADE_KERNEL) + 2)
    T1 = BLADE_T1
    MASTERS = [1, 3, 2]
    KEPT = [j for j in BLADE_KERNEL if !(j in MASTERS)]
    p = 3
    master = [spectral_pair(C.ops, C.Φ[:, j]) for j in MASTERS]
    kernel = [spectral_pair(C.ops, C.Φ[:, j]) for j in KEPT]
    tsay("masters FE ", MASTERS, ", K ", KEPT, ", joint orders ", joints)
    EF = joinpath(OUT, "blade_joint_errors.csv")
    isfile(EF) || open(EF, "w") do io
        println(io,
            "# blade, masters 1 3 2, two letters, master order p, joint degree q; tip displacement, whole-record relative L2 against the stored full model (joint_orders.jl)")
        println(io,
            "record,P0_Pa,TP,npt,p,q,build_s,factors,err_words,err_projected,peak_full,peak_words,maxrss_GB")
    end
    for Q in joints
        tsay("build p = $p, q = $Q ...")
        t = @elapsed chart = parametrise(
            C.ops, master, kernel; max_load_letters = 2, master_order = p, joint_order = Q)
        tsay(@sprintf("build p = %d, q = %d: %.0f s, %d factors; peak RSS %.2f GB",
            p, Q, t, length(chart.rates), Sys.maxrss() / 1e9))
        pl = projected_load(chart)
        for tag in RECS
            r = readrec(tag, T1)
            ow = integrate_product(chart, r.h, r.X).obs[1, :]
            op = integrate_product(pl, r.h, r.X).obs[1, :]
            ew = relL2(ow, r.y)
            ep = relL2(op, r.y)
            tsay(@sprintf("%s p = %d q = %d: words %.6e, projected load %.6e",
                tag, p, Q, ew, ep))
            open(EF, "a") do io
                @printf(io, "%s,%.1f,%.4f,%d,%d,%d,%.1f,%d,%.6e,%.6e,%.6e,%.6e,%.3f\n",
                    tag, r.P0, r.TP, r.npt, p, Q, t, length(chart.rates), ew, ep,
                    maximum(abs, r.y), maximum(abs, ow), Sys.maxrss() / 1e9)
            end
            open(joinpath(OUT, "blade_joint_$(tag)_p$(p)_q$(Q)_tip.csv"), "w") do io
                println(io,
                    "# blade, tip displacement (m); masters FE $(join(MASTERS, " ")), p = $p, q = $Q; record $tag\nt_s,full,words,projected")
                for j in 0:r.n
                    @printf(io, "%.8e,%.10e,%.10e,%.10e\n", j * r.h, r.y[j + 1], ow[j + 1],
                        op[j + 1])
                end
            end
        end
        chart = nothing
        pl = nothing
        GC.gc()
    end
    score(; out = OUT)
end

# score_joint.py, the blade: per record and q, the whole-record errors of blade_joint_errors.csv, the reference's own error over
# the twin's span, and the model's and the load projected's errors over that span.
function score(; out)
    E = [split(l, ",")
         for l in readlines(joinpath(out, "blade_joint_errors.csv")) if !startswith(l, "#")]
    hd = E[1]
    col(r, n) = r[findfirst(==(n), hd)]
    rows = []
    for tag in RECS
        name, twin = NAMES[tag]
        t, y = obs(tag)
        tt, yt = obs(twin)
        span = t .<= tt[end] + 1e-12
        idx = [searchsortedfirst(tt, s - 1e-9) for s in t[span]]
        maximum(abs.(tt[idx] .- t[span])) < 1e-6 * (t[2] - t[1]) || error("twin grid")
        own = 4 / 3 * relL2(y[span], yt[idx])
        for r in E[2:end]
            col(r, "record") == tag || continue
            q = parse(Int, col(r, "q"))
            f = joinpath(out, "blade_joint_$(tag)_p$(col(r, "p"))_q$(q)_tip.csv")
            A = [parse.(Float64, split(l, ",")) for l in readlines(f) if !(l[1] in "#t")]
            A = permutedims(hcat(A...))
            d = maximum(abs.(A[:, 2] .- y))
            (d == 0 || d < 1e-9 * maximum(abs, y)) ||
                error("full column differs from the record")
            push!(rows,
                (; record = name, q, error = parse(Float64, col(r, "err_words")),
                    load_projected_error = parse(Float64, col(r, "err_projected")),
                    reference_own_error = own, build_s = parse(Float64, col(r, "build_s")),
                    error_on_ref_span = relL2(A[span, 3], y[span]),
                    load_projected_on_ref_span = relL2(A[span, 4], y[span]), ref_span = @sprintf("0-%.3f s of 0-%.3f s (twin %s)",
                        tt[end], t[end], twin)))
        end
    end
    sort!(rows; by = r -> (r.record, r.q))
    open(joinpath(out, "joint_orders_blade.csv"), "w") do io
        println(io,
            "# the blade's joint orders: relative error of the reduced model at joint order q (master order 3), the load projected, the reference's own error (joint_orders.jl, score)")
        println(io,
            "structure,record,q,error,load_projected_error,reference_own_error,build_s,error_on_ref_span,load_projected_on_ref_span,ref_span")
        for r in rows
            println(io,
                join(
                    ("blade", "\"$(r.record)\"", r.q, r.error, r.load_projected_error,
                        r.reference_own_error, r.build_s, r.error_on_ref_span,
                        r.load_projected_on_ref_span, r.ref_span),
                    ","))
        end
    end
    for r in rows
        tsay(@sprintf("%-30s q=%d  err %.4e  proj %.4e  own %.2e  span err %.4e",
            r.record, r.q, r.error, r.load_projected_error,
            r.reference_own_error, r.error_on_ref_span))
    end
    return rows
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s == :joints ? parse.(Int, split(v, ",")) : String(v)
    end
    return kw
end
if abspath(PROGRAM_FILE) == @__FILE__()
    kw = parse_args(ARGS)
    get(kw, :score_only, "") == "1" ? score(; out = kw[:out]) :
    main(; (k => v for (k, v) in kw if k != :score_only)...)
end
