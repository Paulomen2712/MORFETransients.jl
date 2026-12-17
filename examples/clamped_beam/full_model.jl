# full_model.jl (clamped beam): the beam's own equations under a force at one place, by the package's implicit midpoint rule.
# From a shell, this makes the stored run of the walkthrough again (full_model.csv), in ten to twenty minutes:
#     julia --project=examples examples/clamped_beam/full_model.jl
using LinearAlgebra
if !@isdefined(beam)
    include(joinpath(@__DIR__, "model.jl"))
    include(joinpath(@__DIR__, "loads.jl"))
end

# the displacement at the sensors (one row each) at every step end, from rest; f(t) is the force, `substeps` splits each step
function run_full_model(beam, load, readout, f, duration; dt, substeps = 1)
    model = NthOrderModel(beam.B, Tuple(beam.term_factory(d) for d in beam.nonlinear_degrees), LOAD_SCALE_SYSTEM)
    force = LoadContribution(model; nonlinear_terms = (load_scale_channel(load.g0; order = 2),))
    driven = StochasticFullOrderModel(model, (force,))
    steps = round(Int, duration / dt)
    impulse = [dt / 6 * (f((k - 1) * dt) + 4f((k - 0.5) * dt) + f(k * dt)) for k in 1:steps]     # the force's integral over each step
    rest = zeros(beam.info.n_dofs, 2)
    y = integrate_full_order(driven, rest, permutedims([fill(dt, steps) impulse]); external_state = [1.0], substeps)
    return real.(transpose(readout) * y[:, 1, :])
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    place = (; at = MID, direction = :y)
    seconds = @elapsed x = run_full_model(beam, Load(beam; place...), sensors(beam; place...), hammer, DURATION; dt = STEP, substeps = SUBSTEPS)
    open(joinpath(@__DIR__, "full_model.csv"), "w") do io
        println(io, "# the full model's displacement at node $MID in y (micrometre), step $(STEP / SUBSTEPS) microseconds, every $SUBSTEPS steps")
        println(io, "time,displacement")
        foreach(k -> println(io, round((k - 1) * STEP; digits = 4), ",", round(x[1, k]; sigdigits = 12)), axes(x, 2))
    end
    println("full model: ", round(seconds; digits = 1), " s, largest displacement ", maximum(abs, x))
end
