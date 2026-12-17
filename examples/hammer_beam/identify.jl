# identify.jl (beam under the hammer): the identification of Section 8.1 (Beam under hammer impacts) with the masters declared
# (examples/common/IdentifyDeclaredMasters.jl, Chapter 7, Data-Driven Identification): p pairs in the linear start, the m pairs of
# largest share of the response as masters, draw d of the training/validation split and the noise, at most cap function evaluations
# per parameter.
#
#   main(; p = 7, masters = 4, draw = 1, cap = 240, worker = "G", out = joinpath(@__DIR__, "out", "fits"))
#     writes out/fits/fit_p<p>_m<masters>_d<draw>_cap<cap>.jls (masters, parameters, function evaluations, train loss, the test
#     errors, the backbones) and the linear start linstart_tr_p<p>_d<draw>.jls; an existing fit file is not refitted
#
# The defaults are the fit of the thesis figures (p 7, the 4 declared masters). From Git Bash: julia --project="$EX" identify.jl p=7 masters=4 draw=1
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentifyDeclaredMasters.jl"))

function main(; p = 7, masters = 4, draw = 1, cap = 240,
        worker = "G", out = joinpath(@__DIR__, "out", "fits"))
    say(code_line())
    say(stamp(), " identify.jl beam worker ", worker, " out ", out)
    ctx = fit_context("beam", beam_records(); out, worker)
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
