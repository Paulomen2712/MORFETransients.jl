# full_model.jl (blade): the full mesh model of the blade (model.jl) under a pressure history (loads.jl), integrated from rest by
# the implicit midpoint rule (Section 2.2) with modified Newton on the assembled tangent; the load is read at each step's
# midpoint time. Mass damping C = αM, α = 0.0725864 (ζ₁ = 0.05 %). Every step writes a line of obs.csv (time, tip displacement
# and velocity, the modal coordinates q1..q8 and p1..p8, the pressure, Newton iterations) and the state (to resume); every 20
# steps a snapshot and the energy; at every period the manifest.
#
#   main(; p0, periods = 16, npt = 400, steps = 0, resume = false, tp = 1, sines = "", out = joinpath(@__DIR__, "out", "pulse"))
#     p0 (Pa) the pulse's peak; tp its length in T1; periods the record's length in T1 (the pulse and its ring-down); npt the
#     steps per T1; steps > 0 stops after that many steps (a short check); resume continues from <out>/<tag>/state_last.bin;
#     sines = a sines file: the load is sines_pressure(sines) (p0 then only names the run). Writes <out>/<tag>/, tag
#     pulse_P0_<p0>[_tp<tp>]_npt<npt> (or noise_<sines file>_npt<npt>; a short check is prefixed smoke<steps>_).
#
# From Git Bash: julia --project="$EX" full_model.jl p0=14913.488661612775 tp=0.25 npt=400 periods=6.25
module FigureMetrics end   # blade_common.jl loads its logging file unless this module exists; unused here
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))

function main(; p0, periods = 16.0, npt = 400, steps = 0, resume = false,
        tp = 1.0, sines = "", out = joinpath(@__DIR__, "out", "pulse"))
    T00 = time()
    P0 = Float64(p0)
    PER = Float64(periods)
    NPT = Int(npt)
    SMOKE = Int(steps)
    RESUME = resume
    TP = Float64(tp)
    SINES = sines
    SNAP = 20
    EEVERY = 20
    S = nm_setup(; neig = 8)
    N = S.N
    h = S.T1 / NPT
    tip = S.tip
    nmod = size(S.Φ, 2)
    g = S.B.g
    nsteps = SMOKE > 0 ? SMOKE : round(Int, PER * NPT)
    TAG = (SMOKE > 0 ? "smoke$(SMOKE)_" : "") *
          (isempty(SINES) ?
           "pulse_P0_" * replace(@sprintf("%.6g", P0), "." => "p") *
           (TP == 1 ? "" : "_tp" * replace(@sprintf("%g", TP), "." => "p")) :
           "noise_" * splitext(basename(SINES))[1]) * "_npt$(NPT)"
    DIR = joinpath(out, TAG)
    mkpath(DIR)
    pres = isempty(SINES) ? pulse_pressure(P0, TP, S.T1) : sines_pressure(SINES, S.T1)
    say_t(@sprintf("full model %s: N %d, T1 %.8g s, h = T1/%d, %d steps (%.2f T1), P0 %.6g Pa, |g| %.6e, tip row %d",
        TAG, N, S.T1, NPT, nsteps, nsteps / NPT, P0, norm(g), tip))
    W = NM(S, h)
    x = zeros(N)
    v = zeros(N)
    k = 0
    fmt(z) = z isa AbstractFloat ? @sprintf("%.12g", z) : string(z)
    obsp = joinpath(DIR, "obs.csv")
    hdr = vcat(["step", "time_s", "tip_disp_m", "tip_vel_m_s"],
        ["q$j" for j in 1:nmod], ["p$j" for j in 1:nmod],
        ["pressure_mid_Pa", "newton_iterations", "rebuilds", "seconds_step", "wall_s"])
    if RESUME && isfile(joinpath(DIR, "state_last.bin"))
        st = deserialize(joinpath(DIR, "state_last.bin"))
        x = copy(st.x)
        v = copy(st.v)
        k = st.step
        copyto!(W.dv1, st.dv1)
        copyto!(W.dv2, st.dv2)
        W.nprev = st.nprev
        lines = readlines(obsp)
        keep = [l for l in lines[2:end] if parse(Int, split(l, ",")[1]) <= k]
        open(
            io -> (println(io, lines[1]); foreach(l -> println(io, l), keep)), obsp *
                                                                               ".tmp", "w")
        mv(obsp * ".tmp", obsp; force = true)
        say_t("resumed at step $k")
    else
        open(
            io -> (println(io, join(hdr, ","));
                println(io, join(
                    fmt.(vcat([0, 0.0, 0.0, 0.0], zeros(2nmod), [
                        0.0, 0, 0, 0.0, 0.0])), ","))),
            obsp,
            "w")
        open(
            io -> println(io, "step,time_s,kinetic_plus_quadratic_J,nonlinear_potential_J,total_J"),
            joinpath(DIR, "energy.csv"),
            "w")
        open(io -> println(io, "snapshot,step,time_s"), joinpath(DIR, "snap_index.csv"), "w")
    end
    obs = open(obsp, "a")
    eio = open(joinpath(DIR, "energy.csv"), "a")
    sio = open(joinpath(DIR, "snapshots.bin"), "a")
    six = open(joinpath(DIR, "snap_index.csv"), "a")
    nsnap = countlines(joinpath(DIR, "snap_index.csv")) - 1
    function save_state(k)
        p = joinpath(DIR, "state_last.bin")
        serialize(p * ".tmp",
            (; step = k, t = k * h, x, v, dv1 = W.dv1,
                dv2 = W.dv2, nprev = W.nprev, P0, npt = NPT))
        mv(p * ".tmp", p; force = true)
    end
    function manifest(k, extra = Any[])
        csv_write(joinpath(DIR, "manifest.csv"),
            ["item", "value"],
            vcat(
                Any[("tag", TAG),
                    ("P0_Pa", P0),
                    ("pulse",
                        isempty(SINES) ?
                        "p(t) = (P0/2)(1 - cos 2 pi t/(TP T1)), 0 <= t <= TP T1; 0 after" :
                        "noise: r(t) sum amp cos(omega t + phase), sines file " * SINES),
                    ("TP_over_T1", TP),
                    ("load_pattern",
                        "blade_common.jl pp.g (-int N^T n dGamma per Pa), the stored gust's pressure face"), (
                        "steps_per_T1", NPT), ("dt_s", h),
                    ("steps_done", k), ("periods_done", k / NPT), ("steps_planned", nsteps),
                    ("omega1_rad_s", S.ω), ("T1_s", S.T1), ("alpha", S.α),
                    ("L_m", S.B.L), ("tip_row", tip), ("phi_tip", S.φtip),
                    ("tangent_builds", W.nbuild), ("force_evaluations", W.nforce),
                    ("integrator",
                        "implicit midpoint (package step equations and force) + external force at the midpoint time, modified Newton on the assembled TL-SVK tangent, tolerance 1e-10"),
                    ("initial_state", "rest"), ("script", @__FILE__), ("updated", utcnow())],
                extra))
    end
    save_state(k)
    manifest(k)
    tstart = time()
    kstart = k
    tprog = time()
    kprog = k
    itsum = 0
    rebsum = 0
    while k < nsteps
        local it, reb
        tm = (k + 0.5) * h
        pm = pres(tm)
        fe = pm == 0 ? nothing : pm .* g
        ts = @elapsed begin
            try
                it, reb, _ = nm_step!(x, v, W, S; fext = fe)
            catch err
                err isa StepFailure || rethrow()
                say_t(@sprintf("step %d failed (%s): retry with a fresh tangent and the line search",
                    k + 1, sprint(showerror, err)))
                W.rebuild_next = true
                W.linesearch = true
                try
                    it, reb, _ = nm_step!(x, v, W, S; fext = fe)
                catch err2
                    err2 isa StepFailure || rethrow()
                    save_state(k)
                    manifest(k, Any[("FAILED_at_step", k + 1), (
                        "failure", sprint(showerror, err2))])
                    open(io -> println(io, sprint(showerror, err2)), joinpath(DIR, "FAILED.txt"), "w")
                    say_t(@sprintf("FAILED at step %d: %s", k + 1, sprint(showerror, err2)))
                    exit(2)
                end
                W.linesearch = false
            end
        end
        k += 1
        itsum += it
        rebsum += reb
        q = S.Φ' * (S.M * x)
        p = S.Φ' * (S.M * v)
        println(obs,
            join(
                fmt.(vcat([k, k * h, x[tip], v[tip]], q, p, [
                    pm, it, reb, ts, time() - tstart])), ","))
        flush(obs)
        save_state(k)
        if k % EEVERY == 0
            ek, ev = energy(S, x, v)
            println(eio, join(fmt.([k, k * h, ek, ev, ek + ev]), ","))
            flush(eio)
        end
        if k % SNAP == 0
            write(sio, x)
            write(sio, v)
            flush(sio)
            nsnap += 1
            println(six, nsnap, ",", k, ",", fmt(k * h))
            flush(six)
        end
        (all(isfinite, x) && all(isfinite, v)) ||
            (say_t("non-finite state at step $k"); exit(3))
        if k % NPT == 0 || k == nsteps
            sps = (time() - tstart) / (k - kstart)
            manifest(k,
                Any[
                    ("seconds_per_step_mean", sps), (
                        "newton_iterations_mean", itsum / (k - kstart)), (
                        "rebuilds_total", rebsum)])
            say_t(@sprintf("[%s] PERIOD %.2f complete (step %d): tip %+.5e m, %.3f s/step mean, Newton iterations mean %.2f; end at %s",
                TAG, k / NPT, k,
                x[tip], sps,
                itsum / (k - kstart),
                Libc.strftime("%H:%M", floor(Int, time() + (nsteps - k) * sps))))
        end
        if time() - tprog > 300 || (SMOKE > 0 && k % 10 == 0)
            say_t(@sprintf("  [%s] step %d / %d (%.3f T1): tip %+.5e m, p %.4g Pa, %.3f s/step (last %d), iterations %d",
                TAG, k, nsteps, k / NPT,
                x[tip], pm, (time() - tprog) / max(k - kprog, 1), k - kprog, it))
            tprog = time()
            kprog = k
        end
    end
    close(obs)
    close(eio)
    close(sio)
    close(six)
    manifest(k, Any[("seconds_per_step_mean", (time() - tstart) / max(k - kstart, 1)), (
        "complete", true)])
    say_t(@sprintf("[%s] pulse record complete: %d steps (%.2f periods), %.1f min",
        TAG, k, k / NPT, (time() - T00) / 60))
    return DIR
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:p0, :periods, :tp) ? parse(Float64, v) :
                s in (:npt, :steps) ? parse(Int, v) :
                s == :resume ? parse(Bool, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
