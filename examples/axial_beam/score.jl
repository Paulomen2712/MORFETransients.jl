# score.jl (axial beam): the five records of an example not in the thesis (Section 7.5 of an earlier draft) scored with the build of
# reduced_model.jl (out/b3b_build.jls: candidates enlarged to 640 modes, kernel 11 pairs, two letters, p = q = 3) against the full
# model of each record (fixtures/fom/, full_model.jl). Models: the words model (two letters), one letter, the load projected (the same
# build, common/ModelVariants.jl); static condensation and plain Galerkin on k = 4 and 8 kept modes (the first k modes either load
# excites, in increasing frequency; both loads projected; the exact linear part integrated, examples/common/Galerkin.jl). Per record:
# the relative L2 of the midspan deflection over the record, the mixing measure rms(y(both) - y(lateral alone)) / rms(y(both)), and
# the series for the figures.
#
#   main(; build = joinpath(@__DIR__, "out", "b3b_build.jls"), npt = 400, out = joinpath(@__DIR__, "out"))
#     writes out/b3b_score.csv and out/b3b_series_rec<k>.csv
#
# From Git Bash: julia --project="$EX" score.jl
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))
include(joinpath(@__DIR__, "..", "common", "Galerkin.jl"))
using MORFETransients.StochasticParametrisationMethod: SparseModelOperators
using MORFETransients.OnlineIntegration: integrate_product, integrate_modal_exponential
const SPM = MORFETransients.StochasticParametrisationMethod

function main(; build = joinpath(@__DIR__, "out", "b3b_build.jls"), npt = 400, out = joinpath(@__DIR__, "out"))
    BLAS.set_num_threads(1)
    mkpath(out)
    pc = deserialize(build)
    TW = 0.125
    LEN = 10.0
    # Galerkin models: kept = the first k modes excited by either load (Φ: the 40 stored modes, by frequency)
    bL = Φ' * glat
    bA = Φ' * gax
    exc = [j
           for j in axes(Φ, 2)
           if abs(bL[j]) > 1e-8 * maximum(abs, bL) || abs(bA[j]) > 1e-8 * maximum(abs, bA)]
    say("Galerkin kept (first 8 excited): ", join(exc[1:8], " "))
    e = zeros(N)
    e[ROW] = 1.0
    G = Any[]
    for (lab, k, cond) in (("condensation 4", 4, true), ("condensation 8", 8, true),
        ("plain Galerkin 4", 4, false), ("plain Galerkin 8", 8, false))
        kept = exc[1:k]
        gm = galerkin_build(
            (;
                ops = SparseModelOperators(M, C, K; force2 = f2c, force3 = f3c,
                    load = glat, sensors = e, threadsafe = true),
                Φ = Φ),
            kept;
            condensed = cond)
        push!(G, (lab, gm, hcat(bL[kept], bA[kept])))
    end
    bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
    rms(v) = sqrt(sum(abs2, v) / length(v))
    io = open(joinpath(out, "b3b_score.csv"), "w")
    println(io,
        "# beam under a pulsating axial force with a lateral impact, five records, T1/400, 10 T1; E = relative L2 of the midspan deflection against the full model; mix = rms(y(both) - y(lateral alone)) / rms(y(both)) in that model; build b3b_build.jls (640 candidate modes, kernel 11 pairs, two letters, p = q = 3)")
    println(io, "record,P0_over_Pcr,Omega_over_omega1,impact_over_thickness,impact_T1,model,E,mix,peak")
    h = T1 / npt
    n = round(Int, LEN * npt)
    for (r, pf, om, amp, ti) in RECORDS
        R = axial_record(pf, om, amp, ti; tw = TW, len = LEN)
        name = R.name
        yF = stored_full(name, npt)
        yF === nothing && (say("no full model for ", name); continue)
        XL = [R.lat((j - 1) * h / 2) for j in 1:(2n + 1)]
        XA = [R.axl((j - 1) * h / 2) for j in 1:(2n + 1)]
        X = hcat(XL, XA)
        X0 = hcat(XL, zeros(2n + 1))
        Y = Dict{String, Vector{Float64}}()
        for (lab, c) in (
            ("words, two letters", pc), ("words, one letter", one_letter_of(pc)),
            ("load projected", projection_of(pc)))
            o = integrate_product(c, h, X)
            y = bad(o) ? fill(NaN, n + 1) : o.obs[1, :]
            o0 = integrate_product(c, h, X0)
            y0 = bad(o0) ? fill(NaN, n + 1) : o0.obs[1, :]
            Y[lab] = y
            println(io,
                "$r,$pf,$om,$amp,$ti,$lab,$(relative_l2_common(y, yF)),$(rms(y .- y0) / rms(y)),$(maximum(abs, y))")
        end
        for (lab, gm, B) in G
            y = integrate_modal_exponential(gm.ω2, gm.d, B, gm.Q, gm.T, gm.c, gm.C2, h, X)
            Y[lab] = y
            y0 = integrate_modal_exponential(gm.ω2, gm.d, B, gm.Q, gm.T, gm.c, gm.C2, h, X0)
            println(io,
                "$r,$pf,$om,$amp,$ti,$lab,$(relative_l2_common(y, yF)),$(all(isfinite, y) ? rms(y .- y0) / rms(y) : NaN),$(all(isfinite, y) ? maximum(abs, y) : NaN)")
        end
        println(io, "$r,$pf,$om,$amp,$ti,full model,0,NaN,$(maximum(abs, yF))")
        flush(io)
        open(joinpath(out, "b3b_series_rec$(r).csv"), "w") do s
            labs = ["words, two letters", "words, one letter", "load projected",
                "condensation 4", "condensation 8", "plain Galerkin 4", "plain Galerkin 8"]
            println(s,
                "# record $r ($name): midspan deflection; inputs at the step ends\nt_T1,lateral,axial,full model," *
                join(("\"$l\"" for l in labs), ","))
            for i in 1:min(n + 1, length(yF))
                println(s,
                    join(
                        vcat((i - 1) / npt, XL[2i - 1], XA[2i - 1],
                            yF[i], [Y[l][i] for l in labs]), ","))
            end
        end
        say(@sprintf("record %d: words %.3e, one letter %.3e, load projected %.3e, condensation 8 %.3e, Galerkin 8 %.3e",
            r,
            relative_l2_common(Y["words, two letters"], yF), relative_l2_common(Y["words, one letter"], yF),
            relative_l2_common(Y["load projected"], yF),
            relative_l2_common(Y["condensation 8"], yF),
            relative_l2_common(Y["plain Galerkin 8"], yF)))
    end
    close(io)
    say("b3b score done")
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
