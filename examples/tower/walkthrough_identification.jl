# # The television tower identified from one sensor
#
# Section 8.2 "Television tower under an earthquake" of the thesis, its first identification. About a minute and a half:
#
#     julia --project=examples examples/tower/walkthrough_identification.jl
#
# ## The structure and its equation
#
# Horizontal base motion bends the tower, and at large amplitude its damping rises while its frequency barely changes. The model is
# identified from the recorded ground acceleration and the tip drift, without the equations of the structure:
#
#     ż = λ z + (cubic resonant term) + G a(t),      y = Φ z + convolutions of the load
#
# z is the master pair. Every other mode pair is a convolution of the load, with one fixed frequency and damping.
#
# ## Which setting runs here
#
# The thesis's first identification of the tower (Section 8.2; Appendix C, Table C.4): five mode pairs, the first bending pair as the
# one master, ten training records (six random motions and GM15 and GM16 at 1.5 and 3 times their size), four validation records.
# Two differences: this walkthrough runs one draw (draw 1) where the thesis runs ten, and its fifteen test records are the thirteen
# named records of the thesis's test set plus GM15 and GM16 at their own size (training motions at another size), without the sixty
# motions of the set and the free decays. The gates compare with the stored identification of draw 1, not with a number the thesis
# prints. The second identification (five motions of the set, tested on the Hector Mine record) is not in a walkthrough.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify.jl"))                                  # the records and the fit with chosen masters

# ## The load and the sensor
#
# The load is the ground acceleration, as its impulses between two readings; the sensor is the tip drift, with noise of 1 % of its
# rms. Ten random motions are split into six to train and four to validate. Two motions of the thesis's data set, at 1.5 and 3 times
# their size, always train. The fifteen test records are other motions, pulses and a shock.

R = tower_records();
tests = [[r for r in R.records if r.split == "test"]; R.aside]
println(count(r -> r.split != "test", R.records), " random motions, ",
    length(R.strong), " strong motions, ", length(tests), " test records")

# ## The master
#
# Five mode pairs, and the one of largest share of the response as master: the first bending pair.
#
# ## The fit
#
# `fit_task` makes the linear start, orders the pairs by their share, and refines all parameters on the simulation error. Draw 1
# fixes the split of the records and the noise.

folder = mkpath(joinpath(@__DIR__, "out", "walkthrough", "fit_" *
                                                         Libc.strftime("%Y%m%d_%H%M%S", time())))      # a new folder: no stored fit is loaded
context = fit_context(
    "tower", R.records; R.strong, R.aside, out = folder, worker = "walkthrough")
fit_task(context, 5, 1, 1, 60)                                              # pairs, masters, draw, evaluations per parameter
fit = deserialize(joinpath(folder, "fit_p5_m1_d1_cap60.jls"))
λ = fit.model.λ[1]
println("master: damping ratio ", round(-real(λ) / abs(λ); digits = 4),
    " at small amplitude; ", fit.parameters, " parameters, ", fit.nfev, " evaluations")

# ## Against the stored fit of the thesis
#
# The gate is the error of the free run on every test record, against the stored fit of the same draw.

ID = joinpath(INV, "night_2026-12-01", "ID", "fits", "tower_fixed")
head, rows = table(joinpath(ID, "classes.csv"));
at(r, name) = r[findfirst(==(name), head)]
stored = Dict(at(r, "record") => parse(Float64, at(r, "err"))
for r in rows if at(r, "model") == "fitted" && at(r, "draw") == "1" && at(r, "m") == "1")
for (name, _, e) in fit.scores
    gate("test error on " * name, e, round(stored[name]; sigdigits = 3);
        digits = 3, source = "the stored identification has")
end

# ## One test record
#
# The longest window of the motion GM14, which no draw trains on.

record = only(r for r in tests if r.name == "gm14_6T1");
h = record.t[2] - record.t[1]
y = simulate(fit.model, record.path)
file = joinpath(@__DIR__, "out", "walkthrough", "tower_identification.csv")
write_record(file; title = "motion GM14, test record", time = record.t,
    time_label = "time (ms)", load_label = "acceleration (mm/ms²)",
    response_label = "tip drift (mm)", period = 2π / imag(λ), loads = ["horizontal" =>
        [record.path[2, :] ./ h; 0.0]],
    responses = [
        "measured: tip drift" => record.Y[1, :], "identified model: tip drift" => y[1, :]])
draw(file)

# ## Another load
#
# `simulate(fit.model, path)` takes any base motion: the first row is the time step, the second the impulses of the acceleration.
# The fit learns the master's damping only up to the amplitude its records reach. `fit_task(context, 5, 2, 1, 60)` fits two masters,
# and 0 masters gives the linear model of all records.
