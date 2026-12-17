# reduced_model.jl (arch): the words model of Section 6.5 (Shallow arch under short pulses) under the crown impact (Chapter 4's
# parametrisation with time letters, built and run by the package, Chapter 5). Rayleigh damping set at FE 3 and FE 4 (C = a_R M + b_R
# K, as full_model.jl), one load (the crown pattern b), readout the crown. Masters: the given FE pairs; kernel: FE
# {4 8 12 15 21 25 29 30} less the masters; words of up to two letters, master order p = 3, joint order q. The online run:
# integrate_product on the impact sampled at the step T1/400 and its midpoints, 10 T1 from rest; beside it the load projected (the
# same model with its drive terms set to zero).
#
#   main(; masters = [3, 4, 8], joint = 3, levels = [0.2, 0.4, 0.8], damping = "rayleigh", out = joinpath(@__DIR__, "out"))
#     -> Vector of (; level, words, projected, error_words, error_projected), the errors as score.jl defines them against the
#        stored Rayleigh record at T1/400; writes out/arch_words_m<masters>_q<joint>_L<level>_crown.csv per level.
#
# From Git Bash: julia --project="$EX" reduced_model.jl masters=3,4,8 joint=1 levels=0.2,0.4
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "score.jl"))
using MORFETransients.StochasticParametrisationMethod: spectral_pair, parametrise
using MORFETransients.OnlineIntegration: integrate_product

const KERNEL_FE = [4, 8, 12, 15, 21, 25, 29, 30]

# the same build with its drive terms set to zero: the load projected on the masters
include(joinpath(@__DIR__, "..", "common", "ModelVariants.jl"))   # load_projected, projection_of, one_letter_of
projected_load(c) = load_projected(c)

function build(A; masters, joint, damping = "rayleigh")
    Mm, Km = A.model.M, A.model.K
    α = A.S["alpha"][1]
    ω3, ω4 = A.omega[3], A.omega[4]
    bR = 2α / (ω4^2 - ω3^2)
    aR = α - bR * ω3^2
    CD = damping == "stored" ? A.model.C : aR .* Mm .+ bR .* Km
    ops = SparseModelOperators(Mm, CD, Km; force2 = A.f2, force3 = A.f3,
        load = A.b, sensors = vec(SPM.model_sensors(A.ops)))
    kept = [j for j in KERNEL_FE if !(j in masters)]
    master = [spectral_pair(ops, A.Phi[:, j]) for j in masters]
    kernel = [spectral_pair(ops, A.Phi[:, j]) for j in kept]
    t = @elapsed chart = parametrise(
        ops, master, kernel; max_load_letters = 2, master_order = 3, joint_order = joint)
    say(@sprintf("build masters %s q = %d: %.0f s, %d factors; peak RSS %.2f GB",
        join(masters, " "), joint, t, length(chart.rates), Sys.maxrss() / 1e9))
    t > 1800 && say("TOO LONG: build above 30 minutes")
    return chart, t
end

function main(; masters = [3, 4, 8], joint = 3, levels = [0.2, 0.4, 0.8],
        damping = "rayleigh", out = joinpath(@__DIR__, "out"))
    BLAS.set_num_threads(1)
    damping == "rayleigh" ||
        error("the stored records for scoring are the Rayleigh ones; damping = $damping is not wired")
    A = arch_model()
    chart, tb = build(A; masters, joint, damping)
    pl = projected_load(chart)
    hs = T1 / 400
    n = 4000
    tt = (0:n) .* hs
    mkpath(out)
    res = []
    for level in levels
        X = [impact((j - 1) * hs / 2, level) for j in 1:(2n + 1)]
        ref = stored_rayleigh_full(level)
        ow = integrate_product(chart, hs, X).obs[1, :]
        op = integrate_product(pl, hs, X).obs[1, :]
        ew, ep = window_error(ow, ref), window_error(op, ref)
        say(@sprintf("level %.1f h, masters %s, q = %d: words %.4e, projected load %.4e (against the T1/400 record)",
            level, join(masters, " "), joint, ew, ep))
        open(joinpath(out, "arch_words_m$(join(masters, "-"))_q$(joint)_L$(level)_crown.csv"), "w") do io
            println(io,
                "# arch Rayleigh, crown displacement on the T1/400 grid; masters $(join(masters, " ")), p = 3, q = $joint, impact $(level) h; reduced_model.jl, build $(round(tb; digits = 1)) s")
            println(io, "t_s,full400,words,projected")
            for j in 0:n
                @printf(io, "%.8e,%.12e,%.12e,%.12e\n", tt[j + 1], ref[j + 1], ow[j + 1],
                    op[j + 1])
            end
        end
        push!(res, (;
            level, words = ow, projected = op, error_words = ew, error_projected = ep))
    end
    return res
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s == :masters ? parse.(Int, split(v, ",")) :
                s == :levels ? parse.(Float64, split(v, ",")) :
                s == :joint ? parse(Int, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
