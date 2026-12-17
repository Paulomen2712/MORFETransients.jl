# full_model.jl (arch): the reference run of Section 6.5 (Shallow arch under short pulses), the full model of eq. (2.1) under the
# crown impact of loads.jl, integrated by the implicit midpoint rule with a Newton iteration on the undeformed tangent (Section 2.2,
# time integration of the full model): per step the midpoint state x_m = x + (h/2) v_m solves M (v_m - v)/(h/2) + C v_m + K x_m +
# f2(x_m) + f3(x_m) = b P(t_m), t_m = (k - 1/2) h; the iteration uses the factorised matrix M + (h/2) C + (h^2/4) K, increment
# tolerance 1e-10, at most 60 iterations; then x <- 2 x_m - x, v <- 2 v_m - v.
#
#   main(; level, periods, npt = 1600, damping = "mass", gateonly = false)
#
# level: the impact's size in thicknesses h (0.2, 0.4 or 0.8); periods: the length of the run in master periods T1; npt: steps
# per T1; damping: "mass" (the stored C = alpha M) or "rayleigh" (a_R M + b_R K, with b_R = 2 alpha / (omega_4^2 - omega_3^2),
# a_R = alpha - b_R omega_3^2, the same matrix in the factorised operator and the right-hand side).
# Before the run, the gates: one period at T1/400 against the stored record of the same case (relative to the record's peak over
# the period, tolerance 1e-5; above it the run is not made), and for mass damping one period at T1/800 against the stored twin
# where one exists. gateonly = true stops after the gates. The run writes out/arch_fom_<damping>_L<level>_npt<npt>_<periods>T1.csv
# (crown displacement in mm on the T1/400 grid) and keeps a checkpoint every 400 samples to resume from.
#
# From Git Bash: julia --project="$EX" full_model.jl level=0.4 periods=10 npt=1600 damping=mass
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
using Serialization

const OUTD = joinpath(@__DIR__, "out")

# the one-step map of the implicit midpoint rule at step T1/npt: step!(x, v, k) advances (x, v) by step k in place
function midpoint_solver(A, Cm, level, npt)
    Mm, Km = A.model.M, A.model.K
    b = A.b
    hf = T1 / npt
    Am = Mm .+ (hf / 2) .* Cm .+ (hf^2 / 4) .* Km
    Af = try
        cholesky(Symmetric(Am))
    catch
        lu(Am)
    end
    function step!(x, v, k; tol = 1e-10, maxit = 60)
        tm = (k - 0.5) * hf
        rhs0 = Mm * x .+ (hf / 2) .* (Cm * x) .+ (hf / 2) .* (Mm * v) .+
               (hf^2 / 4) .* (b .* impact(tm, level))
        xm = x .+ (hf / 2) .* v
        it = 0
        nd = Inf
        while true
            it += 1
            r = Am * xm .- rhs0 .+ (hf^2 / 4) .* internal_force(A, xm)
            d = Af \ r
            xm .-= d
            nd = norm(d) / max(norm(xm), 1e-30)
            (nd <= tol || it >= maxit) && break
        end
        vm = (2 / hf) .* (xm .- x)
        x .= 2 .* xm .- x
        v .= 2 .* vm .- v
        return it, nd
    end
    return step!
end

# the crown displacement from rest on the T1/400 grid over the given periods; with a checkpoint file, resumes from it
function run_crown(A, Cm, level, npt, periods; ck = nothing)
    step! = midpoint_solver(A, Cm, level, npt)
    nst = round(Int, periods * npt)
    sub = npt ÷ 400
    x = zeros(A.n)
    v = zeros(A.n)
    k0 = 0
    crown = Float64[]
    its = Int[]
    worst = 0.0
    if ck !== nothing && isfile(ck)
        st = deserialize(ck)
        x .= st.x
        v .= st.v
        k0 = st.k
        crown = st.crown
        its = st.its
        worst = st.worst
        say("resumed at step $k0")
    end
    t0 = time()
    for k in (k0 + 1):nst
        it, nd = step!(x, v, k)
        push!(its, it)
        worst = max(worst, nd)
        if k % sub == 0
            push!(crown, x[A.crown])
            if ck !== nothing && length(crown) % 400 == 0
                serialize(ck * ".tmp", (; x, v, k, crown, its, worst))
                mv(ck * ".tmp", ck; force = true)
                say(@sprintf("[npt %d] %.0f T1 of %g: crown %.5g, its/step %.2f (max %d), worst increment %.1e; %.3f s/step",
                    npt, length(crown) / 400, periods,
                    x[A.crown], sum(its) / length(its), maximum(its), worst,
                    (time() - t0) / (k - k0)))
            end
        end
    end
    return crown, worst, sum(its) / max(length(its), 1)
end

function damping_matrix(A, damping)
    damping == "mass" && return A.model.C
    damping == "rayleigh" || error("damping must be mass or rayleigh")
    α = A.S["alpha"][1]
    ω3, ω4 = A.omega[3], A.omega[4]
    bR = 2α / (ω4^2 - ω3^2)
    aR = α - bR * ω3^2
    say(@sprintf("Rayleigh C = %.6g M + %.6g K (mode 4 decays three times as fast as mode 3); full digits aR %.17g bR %.17g",
        aR, bR, aR, bR))
    return aR .* A.model.M .+ bR .* A.model.K
end

function main(; level, periods, npt = 1600, damping = "mass", gateonly = false)
    # the crown is kept every npt ÷ 400 steps and written on the T1/400 grid, so npt must be a
    # multiple of 400 (npt = 600 wrote every step under the times of T1/400; npt < 400 divided by zero)
    (npt >= 400 && npt % 400 == 0) ||
        throw(ArgumentError("npt = $npt: the crown is written on the T1/400 grid, so npt must be a multiple of 400"))
    BLAS.set_num_threads(1)
    say("arch full model: level ", level, " h, ", periods, " T1, T1/", npt,
        ", ", damping, " damping; Julia threads ", Threads.nthreads())
    A = arch_model()
    Cm = damping_matrix(A, damping)
    # the gates: the stored record of the same case
    ref = damping == "mass" ? stored_record(level) : stored_rayleigh_record(level)
    g4, _, _ = run_crown(A, Cm, level, 400, 1.0)
    gate4 = maximum(abs.(g4 .- ref.values)) / maximum(abs, ref.values)
    say(@sprintf("gate T1/400, 1 T1: max |crown − stored record| %.2e mm, relative to the record's peak over the period %.2e (tolerance 1e-5); max |crown| %.4g",
        maximum(abs.(g4 .- ref.values)), gate4, maximum(abs, ref.values)))
    tw = damping == "mass" ? stored_twin(level) : nothing
    if tw !== nothing
        g8, _, _ = run_crown(A, Cm, level, 800, 1.0)
        say(@sprintf("gate T1/800, 1 T1: max |crown − stored twin| %.2e mm (twin t[1] = %.6g)",
            maximum(abs.(g8 .- tw.values)), tw.t1))
    end
    gate4 <= 1e-5 ||
        (say("GATE FAILED: the run is not made"); return (; gate4, crown = nothing))
    gateonly && (say("gate only: done"); return (; gate4, g4, crown = nothing))
    # the run
    mkpath(OUTD)
    LP = replace(level_name(level), "." => "p")
    tag = @sprintf("arch_fom_%s_L%s_npt%d_%gT1", damping, LP, npt, periods)
    ck = joinpath(OUTD, tag * ".state.jls")
    t0 = time()
    crown, worst, mit = run_crown(A, Cm, level, npt, periods; ck)
    p = joinpath(OUTD, tag * ".csv")
    open(p * ".tmp", "w") do io
        println(io,
            @sprintf("# crown displacement (mm) of the full mesh arch, crown hit %s h, %s damping, from rest; implicit midpoint, chord Newton on the undeformed tangent, increment tolerance 1e-10 (worst final increment %.1e, mean %.2f iterations per step); step T1/%d, written on the T1/400 grid; full_model.jl, %.0f s",
                level_name(level), damping, worst, mit, npt, time() - t0))
        println(io, "time_ms,crown_mm")
        for (j, c) in enumerate(crown)
            println(io, @sprintf("%.10g,%.12g", j * T1 / 400, c))
        end
    end
    mv(p * ".tmp", p; force = true)
    isfile(ck) && mv(ck, joinpath(OUTD, "done_" * basename(ck)); force = true)
    say(@sprintf("arch full model %s done in %.1f s", tag, time() - t0))
    return (; gate4, crown, file = p)
end

# keyword arguments from the command line: level=0.4 periods=10 npt=1600 damping=mass gateonly=true
function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:level, :periods) ? parse(Float64, v) :
                s == :npt ? parse(Int, v) : s == :gateonly ? parse(Bool, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
