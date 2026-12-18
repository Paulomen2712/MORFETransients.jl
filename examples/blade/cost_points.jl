# cost_points.jl (blade): the blade's models of Figure error_against_online_time (cost_points; not in the thesis
# under that name, whose online cost is Section 6.6.2, Online cost), their errors and their online times.
# On the full-load one-period pulse (P0 7447.8 Pa, 16 T1) at T1/400, tip displacement, whole-record relative L2 against the stored
# full model: per master set {1}, {1 3}, {1 3 2}, {1 3 2 5} the stored two-letter build (p = q = 3, package 60a2b4e; the same as
# series.jl's) as words (two letters), load projected and one letter; each pruned at the first tolerance of 1e-2 ... 1e-6 whose error
# stays within 1.1 of the unpruned one; static condensation and plain Galerkin on the first 1, 2, 4, 8, 16 modes
# (examples/common/Galerkin.jl). Every scored model is serialized to <out>/models for the timing.
# The table and the laws of both structures: examples/tower/cost_points.jl.
#
#   errors_main(; out = joinpath(@__DIR__, "out", "cost_points"))   writes blade_errors.csv, blade_prune_ladder.csv, models/
#   timing(; out, models = "")   times every model in <out>/models alone; writes <out>/blade_times.csv. Needs a quiet machine.
#
# From Git Bash: julia --project="$EX" cost_points.jl                (errors)
#                julia --project="$EX" cost_points.jl only=timing  (after the errors, alone on the machine)
const BL = @__DIR__
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
ENV["MORFE_DATA"] = thesis_data("blade", "fixtures", "investigations")
module FigureMetrics end
include(joinpath(BL, "lib", "blade_case.jl"))
using MORFETransients, Serialization, Statistics, Printf, LinearAlgebra, SparseArrays
using MORFETransients.OnlineIntegration: integrate_product, integrate_modal_exponential,
                                          product_bounds, prune
const SPM = MORFETransients.StochasticParametrisationMethod
isdefined(Main, :galerkin_build) || include(joinpath(BL, "..", "common", "Galerkin.jl"))
const CPB_BR = joinpath(ENV["MORFE_DATA"], "afternoon_2026-11-13", "blade_rom", "data")
const CPB_MC = joinpath(ENV["MORFE_DATA"], "pm_2026-11-22", "runs", "mc_master_curves")
say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
function readcol(f, name)
    (L = readlines(f); hd = split(L[1], ","); k = findfirst(==(name), hd);
        [parse(Float64, split(l, ",")[k]) for l in L[2:end]])
end
# the kinds of one build (as series.jl)
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))   # load_projected, projection_of, one_letter_of
const CPB_TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
cpb_bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
function cpb_relE(a, b)
    (m = min(length(a), length(b));
        all(isfinite, a[1:m]) ? norm(a[1:m] .- b[1:m]) / norm(b[1:m]) : Inf)
end
function cpb_record(T1)
    pulse(P0, TP) = t -> (0 <= t <= TP * T1) ? P0 * 0.5 * (1 - cos(2π * t / (TP * T1))) :
                         0.0
    p = pulse(7447.8, 1.0)
    yf = readcol(joinpath(CPB_BR, "pulse", "pulse_P0_7447p8_npt400", "obs.csv"), "tip_disp_m")
    n = length(yf) - 1
    h = T1 / 400
    (; yf, n, h, X = [p((j - 1) * h / 2) for j in 1:(2n + 1)])
end

function errors_main(; out = joinpath(@__DIR__, "out", "cost_points"))
    BLAS.set_num_threads(1)
    OUT = mkpath(out)
    mkpath(joinpath(OUT, "models"))
    C = blade_chart_case(; nev = max(maximum(BLADE_KERNEL) + 2, 18))
    T1 = BLADE_T1
    R = cpb_record(T1)
    yf, n, h, X = R.yf, R.n, R.h, R.X
    runpc(c) = (o = integrate_product(c, h, X);
        cpb_bad(o) ? fill(NaN, size(o.obs, 2)) : o.obs[1, :])
    lad = open(joinpath(OUT, "blade_prune_ladder.csv"), "w")
    println(lad, "model,pairs,tol,E,E_unpruned,n_mono_kept,n_mono")
    nmono(c) = length(c.mono_letters)
    function pruned_for(pc, tag, k)
        e0 = cpb_relE(runpc(pc), yf)
        bd = product_bounds(pc, h, X)
        best = nothing
        for tol in CPB_TOLS
            P = prune(pc, bd; tol).chart
            e = cpb_relE(runpc(P), yf)
            println(lad, "$tag,$k,$tol,$e,$e0,$(nmono(P)),$(nmono(pc))")
            flush(lad)
            (best === nothing && isfinite(e) && e <= 1.1 * e0) && (best = (P, tol, e))
        end
        best === nothing && (best = (pc, 0.0, e0))
        return best..., e0
    end
    io = open(joinpath(OUT, "blade_errors.csv"), "w")
    println(io,
        "# blade, full-load pulse (P0 7447.8, $(n ÷ 400) periods), T1/400, tip; relative L2 over the record against the stored full model (cost_points.jl)\nfamily,size,E,E_unpruned,prune_tol,model_file,source")
    for Ms in ([1], [1, 3], [1, 3, 2], [1, 3, 2, 5])
        f = joinpath(CPB_MC, "blade_m$(join(Ms, "-"))_60a2b4e.jls")
        pc = deserialize(f)
        k = length(Ms)
        say("pairs $k: monomials $(nmono(pc)), max letters $(maximum(pc.mono_letters))")
        for (fam, c, src) in (("words two letters", pc, basename(f)),
            ("load projected", projection_of(pc), "projection_of " * basename(f)),
            ("words one letter", one_letter_of(pc), "one_letter_of " * basename(f)))
            P, tol, e, e0 = pruned_for(c, fam, k)
            mf = "blade_$(replace(fam, ' ' => '_'))_$(k).jls"
            serialize(joinpath(OUT, "models", "unpruned_" * mf), c)
            serialize(joinpath(OUT, "models", "pruned_" * mf), P)
            println(io, "$fam,$k,$e,$e0,$tol,$mf,$src")
            flush(io)
            say(@sprintf("%s %d: E %.4g (unpruned %.4g, tol %g)", fam, k, e, e0, tol))
        end
        pc = nothing
        GC.gc()
    end
    say("modes available: ", size(C.Φ, 2))
    for (fam, cond) in (("static condensation", true), ("plain Galerkin", false)),
        k in (1, 2, 4, 8, 16)

        k <= size(C.Φ, 2) || (say("skip $fam $k"); continue)
        G = galerkin_build((; ops = C.ops, Φ = C.Φ), collect(1:k); condensed = cond)
        y = vec(integrate_modal_exponential(G, h, X))
        mf = "blade_$(replace(fam, ' ' => '_'))_$(k).jls"
        serialize(joinpath(OUT, "models", mf), G)
        println(io, "$fam,$k,$(cpb_relE(y, yf)),,,$mf,kept 1:$k")
        flush(io)
        say("$fam $k: E $(cpb_relE(y, yf))")
    end
    close(io)
    close(lad)
    say("cost_points blade errors done: ", OUT)
end

# the blade's half of the timing (see examples/tower/cost_points.jl, timing): waits while other julia processes run; warm, median of five.
function cpb_others()
    s = try
        read(`tasklist /FI "IMAGENAME eq julia.exe" /FO CSV /NH`, String)
    catch
        ""
    end
    filter(!=(getpid()), [parse(Int, m[1])
                          for m in eachmatch(r"\"julia\.exe\",\"(\d+)\"", s)])
end
function timing(; out = joinpath(@__DIR__, "out", "cost_points"), models = "")
    BLAS.set_num_threads(1)
    R = cpb_record(BLADE_T1)
    per = R.n / 400
    ONLY = split(models, ",")
    MD = joinpath(out, "models")
    med5(f) = (f(); f(); sort([(GC.gc(); @elapsed f()) for _ in 1:5])[3])
    io = open(joinpath(out, isempty(models) ? "blade_times.csv" : "blade_times_retime.csv"), "w")
    println(io,
        "# alone: before each timing the other julia processes are counted and the timing waits while there are any; warm, median of 5, T1/400 (cost_points.jl, timing)\nstructure,model_file,s_per_period,E_check,waited_s,busy_after")
    for f in sort(readdir(MD))
        (startswith(f, "blade") || startswith(f, "pruned_blade") ||
         startswith(f, "unpruned_blade")) || continue
        (isempty(models) || f in ONLY) || continue
        c = deserialize(joinpath(MD, f))
        g = occursin("condensation", f) || occursin("Galerkin", f) ?
            (() -> vec(integrate_modal_exponential(c, R.h, R.X))) :
            (() -> integrate_product(c, R.h, R.X).obs[1, :])
        e = cpb_relE(g(), R.yf)
        g()
        g()
        wt = 0
        while !isempty(cpb_others()) && wt < 3600
            wt == 0 && say("busy before ", f)
            sleep(20)
            wt += 20
        end
        t = med5(g) / per
        ba = isempty(cpb_others())
        println(io, "blade,$f,$t,$e,$wt,$(ba ? "none" : "busy")")
        flush(io)
        say(@sprintf("blade %s: %.4g s/period, E %.4g", f, t, e))
    end
    close(io)
    say("cost_points blade timing done")
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = Dict(Symbol(first(split(a, "="; limit = 2))) =>
                  String(last(split(a, "="; limit = 2))) for a in ARGS)
    o = get(kw, :only, "")
    rest = Dict(k => v for (k, v) in kw if k != :only)
    o == "timing" ? timing(; rest...) : errors_main(; rest...)
end
