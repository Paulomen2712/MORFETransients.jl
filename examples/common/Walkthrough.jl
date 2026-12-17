# Walkthrough.jl (examples/common): what the walkthroughs share.
#
#   load_projected(pc)        the reduced model with the load projected (ModelVariants.jl): the same build with the drive of every
#                             convolution set to zero, so that the load acts on the masters only
#   gate(name, value, stored; digits, source)   prints the value beside the stored one (the thesis's, unless `source` says
#                             otherwise), and PASS or FAIL: the same when both are rounded to `digits` significant digits
#   write_record(file; ...)   one CSV of a run: the time, the loads, and each readout of each model
#   draw(file)                the three plots of that CSV (draw_walkthrough.py, the thesis's plot style)
include(joinpath(@__DIR__, "ThesisData.jl"))
include(joinpath(@__DIR__, "Errors.jl"))
include(joinpath(@__DIR__, "ModelVariants.jl"))
using SparseArrays, Printf

const GATES = Bool[]
function gate(name, value, stored; digits = 2, source = "the thesis prints")
    pass = round(value; sigdigits = digits) == round(stored; sigdigits = digits)
    push!(GATES, pass)
    println("GATE ", name, ": ", round(value; sigdigits = digits + 3),
        ", ", source, " ", stored, "  ", pass ? "PASS" : "FAIL")
    return pass
end

# loads and responses: Vectors of "name" => history; a response's name is "model: readout" with the model one of full model,
# measured, words (the reduced model), load projected, fitted model (the identified model). The plots' legends say "reduced model" and
# "identified model"; the CSV keeps "words" and "fitted model", which the site's generators (website/tools) read. `period` (in the time's unit) is the window of the error plot, `every` the stride.
function write_record(file; title, time, time_label = "time (s)", load_label,
        response_label, loads, responses, period, zoom = nothing, every = 1)
    mkpath(dirname(file))
    open(file, "w") do io
        for (k, v) in (
            "title" => title, "time_label" => time_label, "load_label" => load_label,
            "response_label" => response_label, "period" => period)
            println(io, "# ", k, " = ", v)
        end
        zoom === nothing || println(io, "# zoom = ", zoom[1], " ", zoom[2])
        println(io, join(
            ["time"; ["load: " * first(p) for p in loads];
             [first(p) for p in responses]], ","))
        for i in 1:every:length(time)
            println(io,
                join(
                    [@sprintf("%.10g", x)
                     for x in [time[i]; [last(p)[i] for p in loads];
                               [last(p)[i] for p in responses]]],
                    ","))
        end
    end
    println("written ", file)
end

# the plots need Python with numpy and matplotlib (the environment variable PYTHON names another python); without them the CSV stays
function draw(file)
    python = get(ENV, "PYTHON", "python3")
    clean = filter(p -> !startswith(first(p), "DYLD"), Dict(ENV))
    try
        run(setenv(`$python $(joinpath(@__DIR__, "draw_walkthrough.py")) $file`, clean))
    catch e
        why = e isa Base.IOError ? "could not start $python" : "$python ended with an error"
        println("no plots: ",
            why,
            "; they need Python with numpy and matplotlib (set PYTHON to another one); the CSV is complete")
    end
end
