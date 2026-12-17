# acquisition_noise.jl (beam over the electrode): the 1 % sensor noise of the identification records (Section 8.2 of an earlier draft;
# not in the thesis). On the ten training and four validation records, y_A1 = c_A1 + 0.01 w z, w the rms of the clean readings c_A1
# over the training records, z one standard normal per reading in record order (training s1..s10, then validation s11..s14); the test
# records keep y_A1 = c_A1. Every other column is copied as stored. Only chart_electro.py's Python fits (and fastSSM's line, not
# ported) read y_A1: the Julia fits (identify.jl) read c_A1 and draw their own noise, so no figure of the thesis changes with this
# draw.
#
#   main(; draws = "", seed = ELECTRO_NOISE_SEED, out = joinpath(@__DIR__, "out", "acquisition_noise", "records"))
#     draws = "<file>": z from a file (name,k,z; the original's numpy draws, for the port's gate); else Julia's draws,
#     MersenneTwister(seed) (the seed in loads.jl). Writes <out>/manifest.csv and one <name>.csv per record (%.12g, as stored).
#
# From Git Bash: julia --project="$EX" acquisition_noise.jl            (Julia's draws)
include(joinpath(@__DIR__, "loads.jl"))
using Random

const RECDIR = joinpath(INV, "day_2026-11-20", "ident", "electro", "records")
g12(x) = (s = @sprintf("%.12g", x); s == "-0" ? "0" : s)

function read_text(p)
    L = readlines(p)
    hdr = split(L[2], ",")
    (; comment = L[1], hdr, rows = [split(l, ",") for l in L[3:end] if !isempty(l)])
end

function main(; draws = "", seed = ELECTRO_NOISE_SEED,
        out = joinpath(@__DIR__, "out", "acquisition_noise", "records"))
    hm, man = table(joinpath(RECDIR, "manifest.csv"))
    M = [Dict(zip(hm, m)) for m in man]
    R = Dict(m["name"] => read_text(joinpath(RECDIR, m["file"])) for m in M)
    c(name) = parse.(Float64, getindex.(R[name].rows, 5))
    tr = [m["name"] for m in M if m["split"] == "train"]
    va = [m["name"] for m in M if m["split"] == "val"]
    w = sqrt(mean(abs2, reduce(vcat, [c(n) for n in tr])))
    Z = Dict{String, Vector{Float64}}()
    if isempty(draws)
        rng = MersenneTwister(seed)
        for n in vcat(tr, va)
            Z[n] = randn(rng, length(c(n)))
        end
        src = "Julia's draws, MersenneTwister($seed)"
    else
        for l in readlines(draws)[2:end]
            a = split(l, ",")
            push!(get!(Z, String(a[1]), Float64[]), parse(Float64, a[3]))
        end
        src = "the draws of $(basename(draws))"
    end
    mkpath(out)
    open(joinpath(out, "manifest.csv"), "w") do io
        println(io, "split,class,name,file")
        for m in M
            println(io, join((m["split"], m["class"], m["name"], m["file"]), ","))
        end
    end
    for m in M
        r = R[m["name"]]
        noisy = haskey(Z, m["name"])
        cc = c(m["name"])
        y = noisy ? cc .+ 0.01 .* w .* Z[m["name"]] : nothing
        open(joinpath(out, m["file"]), "w") do io
            println(io,
                replace(r.comment, "from chart_electro.py draw 1" => "noise: $src (acquisition_noise.jl)"))
            println(io, join(r.hdr, ","))
            for (k, row) in enumerate(r.rows)
                println(io, join(
                    (
                        row[1], row[2], row[3], noisy ? g12(y[k]) : row[4], row[5]), ","))
            end
        end
    end
    say("acquisition noise: w = ", w, ", ", length(Z), " noisy records, ", src, " -> ", out)
    return (; w, Z)
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s == :seed ? parse(Int, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
