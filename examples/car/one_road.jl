# one_road.jl (car): the data of the figure car_one_road (Figure 6.1, fig:E-car-sketch; Section 6.2 (Car suspension on a rough road)):
# the full car (full_model.jl, RK4 at T / nstep) on road `road` of the 50 stored roads (fixtures/road_phases/, numpy's draws for seed
# 20261209) at level eps, every dec-th step written. As the Python generator car_one_road.py does, the road's half-step
# samples are stored as float32 before the car reads them (f32 = true).
#
#   main(; road = 1, eps = 1.5, nstep = 2^16, dec = 4, f32 = true, out = joinpath(@__DIR__, "out", "car_one_road.csv"))
#     writes t_s, road_m, wheel_travel_m (x_u), body_m (x_s) in SI units, one row per written step.
#
# From Git Bash: julia --project="$EX" one_road.jl
using Printf
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "full_model.jl"))

function main(; road = 1, eps = 1.5, nstep = 2^16, dec = 4, f32 = true,
        out = joinpath(@__DIR__, "out", "car_one_road.csv"))
    th = road_phases()[:, road]
    H, Hd = loads_road(th, eps, nstep)
    if f32
        H = Float64.(Float32.(H))
        Hd = Float64.(Float32.(Hd))
    end
    X = car(H, Hd, nstep)
    mkpath(dirname(out))
    open(out, "w") do io
        @printf(io,
            "# car, full model (full_model.jl, RK4 %d steps over %g s), road %d of the 50 stored roads (numpy seed 20261209) at level %g, every %d-th step; road samples float32 = %s; SI units\n",
            nstep,
            T,
            road,
            eps,
            dec, f32)
        println(io, "t_s,road_m,wheel_travel_m,body_m")
        for k in 0:dec:nstep
            @printf(io, "%.6f,%.8e,%.8e,%.8e\n", k * T / nstep, H[2k + 1], X[2, k + 1],
                X[1, k + 1])
        end
    end
    println("wrote ", out)
    return out
end
loads_road(th, eps, nstep) = road(th, eps, nstep)

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:road, :nstep, :dec) ? parse(Int, v) :
                s == :eps ? parse(Float64, v) : s == :f32 ? parse(Bool, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
