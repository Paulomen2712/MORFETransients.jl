# reduced_model.jl (axial beam): the words model of an example not in the thesis (Section 7.5 of an earlier draft), Chapter 4's
# parametrisation with the two loads as letters, built by the package (Chapter 5). Master: mode 1's pair (Section 3.3). Kernel: the
# package's default rule (kept_slaves, threshold 0.95) on candidate modes enlarged 40 -> 80 -> 160 -> 320 -> 640 until every load
# pattern's candidates carry the 0.95 the rule asks for, or until a third of the time allowed has passed. The eigenvectors of each
# candidate count are read from fixtures/modes/ (they are inputs). Then one build (two letters, p = q = 3) with that candidate set,
# stored once (out/b3b_build.jls), and the check on record 1 against the stored full model: the words error at most 1/3 of the
# load projected one.
#
#   main(; record = 1, tmax_min = 100, npt = 400, out = joinpath(@__DIR__, "out"))
#     writes out/b3b_ladder.csv (the kernel rule per candidate count), out/b3b_build.jls, out/b3b_gate_<name>.csv and
#     out/b3b_series_<name>.csv (the record by the full model, two letters, one letter, the load projected)
#
# From Git Bash: julia --project="$EX" reduced_model.jl
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))
using MORFETransients.StochasticParametrisationMethod: SparseModelOperators, spectral_pair,
                                                       kept_slaves
using MORFETransients.OnlineIntegration: integrate_product, growing_factors
const SPM = MORFETransients.StochasticParametrisationMethod

function candidate_modes(nc)
    nc == 40 && return (Φ, ω)
    f = joinpath(FIXTURES, "modes", "modes$(nc).jls")
    isfile(f) && return deserialize(f)
    vals, vecs = eigs(
        (K + K') / 2, M; nev = nc, sigma = 0.0, which = :LM, tol = 1e-11, maxiter = 5000)
    o = sortperm(real.(vals))
    P = real.(vecs[:, o])
    for j in 1:nc
        P[:, j] ./= sqrt(dot(P[:, j], M * P[:, j]))
    end
    w = sqrt.(real.(vals[o]))
    serialize(f, (P, w))
    return (P, w)
end

function main(; record = 1, tmax_min = 100, npt = 400, out = joinpath(@__DIR__, "out"))
    BLAS.set_num_threads(1)
    mkpath(out)
    T0 = time()
    TMAX = tmax_min * 60
    _, pf, om, amp, ti = RECORDS[record]
    R = axial_record(pf, om, amp, ti)
    e = zeros(N)
    e[ROW] = 1.0
    ops = SparseModelOperators(M, C, K; force2 = f2c, force3 = f3c,
        load = hcat(glat, gax), sensors = e, threadsafe = true)
    master = spectral_pair(ops, Φ[:, 1])
    lio = open(joinpath(out, "b3b_ladder.csv"), "w")
    println(lio,
        "# kernel_modes (threshold 0.95) per candidate count: per load pattern the candidates' carry and the chosen pairs' carry\nmodes,pattern,letter,candidates_carry,carried,reached,chosen_FE,omega_max_over_omega1,seconds")
    cand = nothing
    km = nothing
    Pn = nothing
    wn = nothing
    for nc in (40, 80, 160, 320, 640)
        t = @elapsed begin
            Pn, wn = candidate_modes(nc)
            maximum(abs, Pn[:, 1] .- Φ[:, 1] .* sign(dot(Pn[:, 1], M * Φ[:, 1]))) <
            1e-6 * maximum(abs, Φ[:, 1]) || error("mode 1 differs")
            cand = [spectral_pair(ops, Pn[:, j]) for j in 2:nc]
            km = kept_slaves(ops, master, cand; threshold = 0.95)
        end
        for p in km.patterns
            println(lio,
                "$nc,\"$(p.label)\",$(p.letter),$(p.candidates_carry),$(p.carried),$(p.reached),\"$(join(p.chosen .+ 1, " "))\",$(wn[nc] / wn[1]),$t")
            flush(lio)
            say(@sprintf("%d modes (ω_max %.0f ω1): %-22s letter %d: candidates carry %.4f, chosen %.4f (%d pairs) %s",
                nc, wn[nc] / wn[1], p.label, p.letter, p.candidates_carry,
                p.carried, length(p.chosen), p.reached ? "reached" : "NOT reached"))
        end
        say(@sprintf("%d modes: kernel %d pairs (FE %s); %.0f s",
            nc, length(km.index), join(km.index .+ 1, " "), t))
        all(p -> p.reached, km.patterns) && break
        time() - T0 > TMAX / 3 && (say("time: stop enlarging"); break)
    end
    close(lio)
    fb = joinpath(out, "b3b_build.jls")
    pc = if isfile(fb)
        deserialize(fb)
    else
        tb = @elapsed (c = SPM.parametrise(
            ops, master; candidates = cand, max_load_letters = 2,
            master_order = 3, joint_order = 3))
        serialize(fb, c)
        say(@sprintf("build %.1f s with %d candidates: %d factors, %d growing",
            tb, length(cand), length(c.rates), count(growing_factors(c))))
        c
    end
    say("truncation: ", pc.truncation)
    h = T1 / npt
    n = round(Int, R.len * npt)
    XL = [R.lat((j - 1) * h / 2) for j in 1:(2n + 1)]
    XA = [R.axl((j - 1) * h / 2) for j in 1:(2n + 1)]
    bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
    runm(c, XA_) = (
        o = integrate_product(c, h, hcat(XL, XA_)); bad(o) ? fill(NaN, n + 1) : o.obs[1, :])
    yF = stored_full(R.name, npt)
    yF === nothing && error("no stored full-model run for $(R.name)")
    rms(v) = sqrt(sum(abs2, v) / length(v))
    io = open(joinpath(out, "b3b_gate_$(R.name).csv"), "w")
    println(io,
        "# b3b gate (second try, enlarged candidates $(length(cand) + 1) modes), $(R.name), h = T1/$npt; mix = rms(y(both) - y(lateral alone)) / rms(y(both)); E = relative L2 of the sensor against the stored full model (both loads)")
    println(io, "model,mix,E_vs_full,peak")
    Y = Dict{String, Vector{Float64}}()
    for (lab, c) in (("two letters", pc), ("one letter", one_letter_of(pc)),
        ("load projected", projection_of(pc)))
        yb = runm(c, XA)
        yl = runm(c, zeros(2n + 1))
        Y[lab] = yb
        mix = rms(yb .- yl) / rms(yb)
        E = relative_l2_common(yb, yF)
        println(io, "$lab,$mix,$E,$(maximum(abs, yb))")
        flush(io)
        say(@sprintf("%-15s mix %.4f, E vs full %.4e, peak %.4e", lab, mix, E,
            maximum(abs, yb)))
    end
    Ew = relative_l2_common(Y["two letters"], yF)
    Ep = relative_l2_common(Y["load projected"], yF)
    pass = Ew <= Ep / 3
    say(@sprintf("GATE %s: words error %.3e, load-projected %.3e, ratio %.3f (need <= 1/3)",
        pass ? "PASSED" : "NOT PASSED", Ew, Ep, Ew / Ep))
    println(io, "# GATE ", pass ? "PASSED" : "NOT PASSED", @sprintf(" ratio %.4f", Ew / Ep))
    close(io)
    open(joinpath(out, "b3b_series_$(R.name).csv"), "w") do s
        println(s, "t_T1,lateral,axial,full,two_letters,one_letter,load_projected")
        for i in 1:min(n + 1, length(yF))
            println(s, (i - 1) / npt, ",", XL[2i - 1], ",", XA[2i - 1], ",", yF[i], ",",
                Y["two letters"][i], ",", Y["one letter"][i], ",", Y["load projected"][i])
        end
    end
    say("b3b done")
    return pc
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:record, :npt) ? parse(Int, v) :
                s == :tmax_min ? parse(Float64, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
