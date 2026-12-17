# identify.jl (tower): the identification of Section 8.2 with the masters declared (examples/common/IdentifyDeclaredMasters.jl,
# Chapter 7): p pairs in the linear start, the m pairs of largest share of the response as masters, draw d of the
# training/validation split and the noise, at most cap function evaluations per parameter.
#
#   main(; p = 5, masters = 1, draw = 1, cap = 60, worker = "G", out = joinpath(@__DIR__, "out", "fits"))
#     writes out/fits/fit_p<p>_m<masters>_d<draw>_cap<cap>.jls (masters, parameters, function evaluations, train loss, the test
#     errors, the backbones) and the linear start linstart_tr_p<p>_d<draw>.jls; an existing fit file is not refitted
#
# The defaults are the fit of the thesis (p 5, the first bending pair as master; masters = 0 is the linear model of all records).
# The records are in identification_records.jl. The stored fits (fixtures/.../tower_fixed) were made with cap 60.
# From Git Bash: julia --project="$EX" identify.jl p=5 masters=1 draw=1
include(joinpath(@__DIR__, "identification_records.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentifyDeclaredMasters.jl"))

function main(; p = 5, masters = 1, draw = 1, cap = 60, worker = "G",
        out = joinpath(@__DIR__, "out", "fits"))
    say(code_line())
    say(stamp(), " identify.jl tower worker ", worker, " out ", out)
    r = tower_records()
    ctx = fit_context("tower", r.records; r.strong, r.aside, out, worker)
    fit_task(ctx, p, masters, draw, cap)
    say(stamp(), " worker $worker: tasks done")
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:p, :masters, :draw, :cap) ? parse(Int, v) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
