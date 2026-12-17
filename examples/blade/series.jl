# series.jl (blade): the tip histories and errors of the blade's reduced models on its eight records (Section 6.4 (Turbine blade under
# pressure loads); Figures blade_pulse and blade_records_marks, now Figures 6.10 (fig:E-blade-pulse) and 6.11 (fig:E-blade-marks)):
# for each master set {1}, {1 3}, {1 3 2}, {1 3 2 5}, the stored two-letter build (p = q = 3, package 60a2b4e;
# fixtures/investigations/pm_2026-11-22/runs/mc_master_curves/) read as its three kinds (two letters as built; one letter: monomials
# of two or more letters taken out; projection: the drive set to zero), and the Galerkin baselines on the first modes (static
# condensation on 4 and 8, plain Galerkin on 4; examples/common/Galerkin.jl, the exact linear step of the package's
# integrate_modal_exponential). Error: whole-record relative L2 of the tip displacement against the stored full model at the record's
# step.
#
#   main(; out = joinpath(@__DIR__, "out", "series"))
#     writes <out>/r1_blade_same_build.csv (model, masters, record, error, build, growing factors) and
#     <out>/series/blade_<record>.csv (time, full model, every model's tip history)
#
# From Git Bash: julia --project="$EX" series.jl
const BL = @__DIR__
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
ENV["MORFE_DATA"] = thesis_data("blade", "fixtures", "investigations")
module FigureMetrics end
include(joinpath(BL, "lib", "blade_case.jl"))
using MORFETransients, Serialization, Statistics, Printf, LinearAlgebra, SparseArrays
using MORFETransients.StochasticParametrisationMethod: spectral_pair
using MORFETransients.OnlineIntegration: integrate_product, integrate_modal_exponential,
                                          growing_factors
include(joinpath(BL, "..", "common", "Galerkin.jl"))
const BR = joinpath(ENV["MORFE_DATA"], "afternoon_2026-11-13", "blade_rom", "data")
const MOUT = joinpath(ENV["MORFE_DATA"], "pm_2026-11-22", "runs", "mc_master_curves")
const BBR = "60a2b4e"                               # the package of the stored builds (their file names)
function readcol(f, name)
    (L = readlines(f); hd = split(L[1], ","); k = findfirst(==(name), hd);
        [parse(Float64, split(l, ",")[k]) for l in L[2:end]])
end
sayt(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
function relL2(a, b)
    (m = min(length(a), length(b));
        all(isfinite, a[1:m]) ? norm(a[1:m] .- b[1:m]) / norm(b[1:m]) : Inf)
end

# the kinds of one build
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))   # load_projected, projection_of, one_letter_of

function main(; out = joinpath(@__DIR__, "out", "series"))
    BLAS.set_num_threads(1)
    OUT = mkpath(out)
    mkpath(joinpath(OUT, "series"))
    C = blade_chart_case(; nev = maximum(BLADE_KERNEL) + 2)
    T1 = BLADE_T1
    pulse(P0, TP) = t -> (0 <= t <= TP * T1) ? P0 * 0.5 * (1 - cos(2π * t / (TP * T1))) :
                         0.0
    function sinesf(file)
        SW = readlines(joinpath(BR, "noise", file))
        hd = split(SW[1], ",")
        col(n) = [parse(Float64, split(l, ",")[findfirst(==(n), hd)]) for l in SW[2:end]]
        WK, AK, PK = col("omega_rad_s"), col("amp_Pa"), col("phase_rad")
        t -> (t < T1 ? 0.5 * (1 - cos(π * t / T1)) : 1.0) * sum(AK .* cos.(WK .* t .+ PK))
    end
    cases = [
        ("pulse T1, full load", pulse(7447.8, 1.0), 400, "pulse/pulse_P0_7447p8_npt400"),
        ("pulse T1, half load", pulse(3723.9, 1.0), 400, "pulse/pulse_P0_3723p9_npt400"),
        ("pulse T1/4", pulse(14913.488661612775, 0.25),
            400, "pulse/pulse_P0_14913p5_tp0p25_npt400"),
        ("pulse T1/4, half impulse", pulse(7456.74, 0.25),
            400, "pulse/pulse_P0_7456p74_tp0p25_npt400"),
        ("pulse T1/16", pulse(59582.4, 0.0625), 800,
            "pulse/pulse_P0_59582p4_tp0p0625_npt800"),
        ("random path 1", sinesf("sines.csv"), 400, "pulse/noise_sines_npt400"),
        ("random path 2", sinesf("sines_p2.csv"), 400, "pulse/noise_sines_p2_npt400"),
        ("random path 3", sinesf("sines_p3.csv"), 400, "pulse/noise_sines_p3_npt400")]
    RECS = Any[]
    for (nm, p, npt, rd) in cases
        f = joinpath(BR, rd, "obs.csv")
        isfile(f) || error("missing $f")
        yf = readcol(f, "tip_disp_m")
        n = length(yf) - 1
        h = T1 / npt
        push!(RECS, (nm, h, [p((j - 1) * h / 2) for j in 1:(2n + 1)], yf))
    end
    SETS = [[1], [1, 3], [1, 3, 2], [1, 3, 2, 5]]
    bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
    io = open(joinpath(OUT, "r1_blade_same_build.csv"), "w")
    println(io,
        "# blade, stored mass damping: relative L2 of the tip, whole record; per master set one two-letter build p = q = 3, switched; build file named; package $BBR (series.jl)")
    println(io, "model,masters,record,E,build,growing")
    SER = Dict(rn => Any[("time", collect(0:(length(yf) - 1)) .* h), ("full", yf)]
    for (rn, h, X, yf) in RECS)
    for Ms in SETS
        bf = "blade_m$(join(Ms, "-"))_$(BBR).jls"
        isfile(joinpath(MOUT, bf)) || (sayt("no build ", bf); continue)
        pc = deserialize(joinpath(MOUT, bf))
        for (nm, g) in (("two letters", identity), ("one letter", one_letter_of), (
            "projection", projection_of))
            c = g(pc)
            for (rn, h, X, yf) in RECS
                o = integrate_product(c, h, X)
                y = bad(o) ? fill(NaN, length(yf)) : o.obs[1, :]
                println(io,
                    "$nm,\"$(join(Ms, " "))\",\"$rn\",$(relL2(y, yf)),$bf,$(count(growing_factors(pc)))")
                push!(SER[rn], ("$nm {$(join(Ms, " "))}", y))
            end
            flush(io)
            sayt("scored ", nm, " ", Ms)
        end
    end
    for (lab, kept, cond) in (
        ("condensation 4", collect(1:4), true), ("condensation 8", collect(1:8), true),
        ("plain Galerkin 4", collect(1:4), false))
        G = galerkin_build((; ops = C.ops, Φ = C.Φ), kept; condensed = cond)
        for (rn, h, X, yf) in RECS
            y = vec(integrate_modal_exponential(G, h, X))
            println(io, "$lab,\"$(join(kept, " "))\",\"$rn\",$(relL2(y, yf)),,0")
            push!(SER[rn], (lab, y))
        end
        flush(io)
        sayt("scored ", lab)
    end
    close(io)
    for (rn, cols) in SER
        n = minimum(length(c[2]) for c in cols)
        fn = replace(lowercase(rn), r"[ ,/]+" => "_")
        open(joinpath(OUT, "series", "blade_$(fn).csv"), "w") do s
            println(s, join(("\"$(c[1])\"" for c in cols), ","))
            for i in 1:n
                println(s, join((c[2][i] for c in cols), ","))
            end
        end
    end
    sayt("blade series done: ", OUT)
end

function parse_args(args)
    Dict(Symbol(first(split(a, "="; limit = 2))) => String(last(split(a, "="; limit = 2)))
    for a in args)
end
abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
