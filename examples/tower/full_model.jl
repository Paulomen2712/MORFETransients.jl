# full_model.jl (tower): the reference of Section 6.3 (Television tower under an earthquake), the full mesh model of model.jl under
# the ground motion of loads.jl, integrated by the implicit midpoint rule (Section 2.2, time integration of the full model) with
# Newton's iteration on the assembled Total-Lagrangian tangent (lib/cnm_lib.jl: increment tolerance 1e-10 unless ntol is given), the
# load at the step midpoint, from rest. Readouts per step: tip drift, ball drift (mm), base shear (N), base moment (N mm), the
# master's modal coordinate phi_1^T M x, the Newton iterations and tangent rebuilds. The state is saved every 100 steps and a run
# resumes from it.
#
#   main(; record = GM14, input = "jls:gm14_6T1", scale = 1.0, vh = 0.0, npt = 400, periods = 6.0, snap = 20, tag = nothing,
#          ntol = nothing, hoff = false, out = joinpath(@__DIR__, "out", "fom"))
#     record: the .jls of the horizontal ground acceleration; input: its name in the tag; scale: its factor; vh: the vertical
#     letter's peak over the horizontal one (0: horizontal only; 0.6667 the thesis's both motions); npt: steps per T1;
#     periods: master periods; hoff: the horizontal ground acceleration times 0 (the vertical keeps its peak, vh times the
#     horizontal record's peak; tag suffix _hoff; the tower under the vertical motion alone); snap: a full state every snap steps; writes out/fom/<tag>/obs.csv and snapshots.jls
#
# The tag score.jl and kinds.jl look for: the default tag above is not it. For a size s
# (written 2 for 2.0, 0.5 for 0.5) pass tag=ball_gm14_vh0.6667_x<s>_npt400 with vh=0.6667 npt=400; for the finer reference
# tag=ball_gm14_vh0.6667_x<s>_npt800 with npt=800; for the tighter Newton tolerance tag=ball_gm14_vh0.6667_x<s>_npt400_ntol1e-12
# with ntol=1e-12.
#
# From Git Bash: julia --project="$EX" full_model.jl scale=0.5 vh=0.6667 npt=400 tag=ball_gm14_vh0.6667_x0.5_npt400
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))

function main(; record = GM14, input = "jls:gm14_6T1", scale = 1.0,
        vh = 0.0, npt = 400, periods = 6.0, snap = 20, tag = nothing,
        ntol = nothing, hoff = false, out = joinpath(@__DIR__, "out", "fom"))
    LinearAlgebra.BLAS.set_num_threads(1)
    INPUT = input
    SCALE = scale
    VH = vh
    NPT = npt
    PERIODS = periods
    SNAP = snap
    TAG = tag !== nothing ? tag :
          BALLTAG * "_" * replace(INPUT, ":" => "_") * (SCALE == 1 ? "" : "_x$(SCALE)") *
          (VH > 0 ? "_vh$(VH)" : "") * (hoff ? "_hoff" : "") * "_npt$(NPT)"
    S = ball_setup()
    say_t(@sprintf("setup %.1f s: %s N = %d, mass %.6g g (ball %.5g g, density ratio %.3f), f1 = %.4f Hz (T1 %.6g ms), modes 1–6 ω/ω1 %s; Rayleigh α %.4e β %.4e; tip %d, ball %d",
        S.tsetup, S.name, S.N, S.mass, S.ball_mass, S.ρball / CMAT.ρ, 1000S.ω / 2π, S.T1,
        join([@sprintf("%.3f(%s)", S.ωs[j] / S.ω, S.kinds[j]) for j in 1:6], " "),
        S.α, S.β, S.tip, S.ball))
    kind, rname = split(INPUT, ":")
    kind == "jls" || error("input must be jls:<record>")
    acc0, tend, amax, HACC, HDT = record_acceleration(record)
    ah(t) = (hoff ? 0.0 : 1.0) * SCALE * acc0(t)
    av = VH > 0 ? vertical_letter(HACC, HDT, VH * SCALE * maximum(abs, HACC)) : (t -> 0.0)
    h = S.T1 / NPT
    nst = round(Int, PERIODS * NPT)
    say_t(@sprintf("input %s × %g: %.4g ms (%.3f T1 of this mesh), max |a| %.4g; vertical V/H %g; h = T1/%d, %d steps",
        INPUT, SCALE, tend, tend / S.T1, SCALE * amax, VH, NPT, nst))
    OUT = mkpath(joinpath(out, TAG))
    ck = joinpath(OUT, "state.jls")
    W = ntol !== nothing ? NM(S, h; tol = ntol) : NM(S, h)
    x = zeros(S.N)
    v = zeros(S.N)
    k0 = 0
    rows = String[]
    snaps = Dict{Int, Vector{Float64}}()
    # the tag does not name the Newton tolerance or the record, so a run with another of either would resume the earlier
    # run's state and rewrite its rows; the state keeps them and a resume with others is refused
    settings = (; h, ntol = ntol === nothing ? "default" : string(ntol), record = string(record))
    if isfile(ck)
        st = deserialize(ck)
        if hasproperty(st, :settings)
            st.settings == settings || throw(ArgumentError(
                "$ck was written with $(st.settings), this run has $settings: give another tag or out folder"))
        else
            say_t("the state $ck does not record its step, tolerance and record (written by an earlier version): resumed as it is")
        end
        st.k <= nst || throw(ArgumentError("$ck is at step $(st.k), beyond this run's $nst steps"))
        x .= st.x
        v .= st.v
        k0 = st.k
        rows = st.rows
        snaps = st.snaps
        say_t("resumed at step $k0")
    end
    k0 == 0 && push!(rows, "0,0,0,0,0,0,0,0,0")
    tsteps = 0.0
    for k in (k0 + 1):nst
        tm = (k - 0.5) * h
        local it, reb
        ts = @elapsed begin
            it, reb, _ = nm_step!(
                x, v, W, S; fm = S.gH .* ah(tm) .+ (VH > 0 ? S.gV .* av(tm) : S.ZN))
        end
        tsteps += ts
        push!(rows,
            @sprintf("%d,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%d,%d",
                k, k * h, x[S.tip], x[S.ball], dot(S.sV, x),
                dot(S.sM, x), dot(S.φ, S.M * x), it, reb))
        k % SNAP == 0 && (snaps[k] = copy(x))
        if k % 100 == 0 || k == nst
            serialize(ck, (; x, v, k, rows, snaps, settings))
            k % 400 == 0 &&
                say_t(@sprintf("[%s] step %d of %d (%.2f T1): tip %.4g mm (%.3f %% of H); %.3f s/step so far",
                    TAG, k, nst, k / NPT, x[S.tip], 100x[S.tip] / S.H, tsteps / (k - k0)))
        end
    end
    open(joinpath(OUT, "obs.csv"), "w") do io
        println(io,
            "# full mesh model, television tower with its ball ($(S.name)); input $INPUT × $SCALE, vertical V/H $VH (GM10 shape); h = T1/$NPT; implicit midpoint + Newton (TL-SVK), from rest; readouts: tip and ball drift (mm), base shear (N) and base moment (N mm) = elastic reactions of the linear stiffness at the ground; q_master = φ1ᵀ M x")
        println(io,
            "step,time_ms,tip_drift_mm,ball_drift_mm,base_shear_N,base_moment_Nmm,q_master,newton_iterations,rebuilds")
        foreach(r -> println(io, r), rows)
    end
    serialize(joinpath(OUT, "snapshots.jls"),
        (; steps = sort(collect(keys(snaps))),
            X = [snaps[k] for k in sort(collect(keys(snaps)))], h, T1 = S.T1, tag = TAG,
            note = "full displacement vector (free DOFs of the ball model) every $SNAP steps"))
    sps = tsteps / max(nst - k0, 1)
    say_t(@sprintf("record complete: %d steps, %.1f min, %.3f s/step; peak tip %.4g mm (%.2f %% of H)",
        nst, tsteps / 60, sps,
        maximum(abs(parse(Float64, split(r, ",")[3])) for r in rows),
        100maximum(abs(parse(Float64, split(r, ",")[3])) for r in rows) / S.H))
    return joinpath(OUT, "obs.csv")
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:scale, :vh, :periods, :ntol) ? parse(Float64, v) :
                s in (:npt, :snap) ? parse(Int, v) : s == :hoff ? parse(Bool, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
