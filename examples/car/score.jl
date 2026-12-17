# score.jl (car): the words models of reduced_model.jl against the full car of full_model.jl on the 50 roads of the thesis
# figures (Figure 6.3, fig:E-car-letters), at every road level: the relative rms error of the wheel travel x_u over 60 s at 2^16 steps,
# per road, and its median, 10th and 90th percentile over the roads (a model that blows up on a road is left out and counted).
# Before the roads, the check of the package's car example: car.jl's own road (level 4, road 1, 2^17 steps), three letters
# 4.32e-4 and the load projected 0.128 as stored.
#
#   main(; levels = [0.0625, ..., 20], roads = 50, out = joinpath(@__DIR__, "out", "r4"))
#     writes out/r4/r4b_errors.csv (level, model, road, error, blow-up) and out/r4/r4b_medians.csv (the files of Figure 6.3)
#
# From Git Bash: julia --project="$EX" score.jl levels=1.5,8 roads=20
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "full_model.jl"))
include(joinpath(@__DIR__, "reduced_model.jl"))

const LEVELS = [0.0625, 0.125, 0.25, 0.5, 1, 1.5, 2.5, 4, 5, 6, 8, 10, 12, 14, 16, 20]

function main(; levels = LEVELS, roads = 50, out = joinpath(@__DIR__, "out", "r4"))
    mkpath(out)
    ops = car_operators()
    master, hop = car_pairs(ops)
    models = build_models(ops, master, hop)
    # the check: car.jl's own road (level 4, road 1, 2^17 steps)
    let nstep = 2^17
        H, Hd = road(check_road_phases(nstep), 4.0, nstep)
        X = road_load(H, Hd)
        yf = car(H, Hd, nstep)
        for (i, L) in ((4, 3), (1, 0))
            o = integrate_product(models[i], T / nstep, X)
            e = relative_l2(o.obs[2, :], yf[2, :])
            say(@sprintf("GATE car.jl road (ε 4, road 1): %s %.4e (stored %s)",
                SPECS[i][1], e, L == 3 ? "4.32e-4" : "0.128"))
        end
    end
    TH = road_phases()
    NS = 2^16
    dt = T / NS
    ef = open(joinpath(out, "r4b_errors.csv"), "w")
    println(ef,
        "# R4b: package build of the car (p 7, q 5), relative rms of x_u against the full car (RK4, 2^16), i1_car's roads\nlevel,model,road,rel_xu,blowup")
    med = Dict{Tuple{Float64, String}, NTuple{4, Float64}}()
    for eps in Float64.(levels)
        t0 = time()
        E_ = Dict(s[1] => Float64[] for s in SPECS)
        nb = Dict(s[1] => 0 for s in SPECS)
        for r in 1:roads
            H, Hd = road(TH[:, r], eps, NS)
            X = road_load(H, Hd)
            yf = car(H, Hd, NS)
            for (s, pc) in zip(SPECS, models)
                o = integrate_product(pc, dt, X)
                e = o.blowup > 0 ? NaN : relative_l2(o.obs[2, :], yf[2, :])
                o.blowup > 0 && (nb[s[1]] += 1)
                isnan(e) || push!(E_[s[1]], e)
                println(ef, join(
                    [
                        eps, "\"$(s[1])\"", r - 1, @sprintf("%.6e", e), o.blowup], ","))
            end
        end
        flush(ef)
        for s in SPECS
            v = E_[s[1]]
            med[(eps, s[1])] = isempty(v) ? (NaN, NaN, NaN, nb[s[1]]) :
                               (median(v), quantile(v, 0.1), quantile(v, 0.9), nb[s[1]])
        end
        say(@sprintf("ε %-6g ", eps),
            join([@sprintf("%s %.3e", s[1], med[(eps, s[1])][1]) for s in SPECS], "; "),
            @sprintf("  (%.0f s)", time() - t0))
    end
    close(ef)
    open(joinpath(out, "r4b_medians.csv"), "w") do io
        println(io,
            "# R4b: median, 10th, 90th percentile over $(roads) of i1_car's roads; package build of the car (p 7, q 5); blown-up roads excluded and counted")
        println(io, "level,model,median,p10,p90,blowup")
        for eps in Float64.(levels), s in SPECS

            m = med[(eps, s[1])]
            println(io,
                join(
                    [eps, "\"$(s[1])\"", @sprintf("%.6e", m[1]),
                        @sprintf("%.6e", m[2]), @sprintf("%.6e", m[3]), Int(m[4])],
                    ","))
        end
    end
    say("done")
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s == :levels ? parse.(Float64, split(v, ",")) :
                s == :roads ? parse(Int, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
