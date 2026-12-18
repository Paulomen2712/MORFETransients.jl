# # A clamped beam under a hammer, identified from three sensors
#
# Section 8.1 "Beam under hammer impacts" of the thesis. About two minutes:
#
#     julia --project=examples examples/hammer_beam/walkthrough.jl
#
# ## The structure and its equation
#
# A beam clamped at both ends, 1 000 mm long and 10 mm thick, rings after an impact, and the larger the impact, the stiffer it rings.
# The model is identified from the records of the load and of the sensors. It is made of the master pairs z, which are integrated, and of a
# readout (Chapter 7):
#
#     ż = Λ z + (cubic resonant terms) + G u(t),      y = Φ z + words of the load
#
# A pair that is not a master is a word of one letter, with one fixed frequency. A master's frequency can follow the amplitude.
#
# ## Which setting runs here
#
# This walkthrough runs the earlier setting of the thesis's Section 8.1 ("Beam under hammer impacts"): one draw (draw 1) of a pool of
# fourteen records (ten train, four validate), seven mode pairs, the four pairs of largest share of the response as masters, and no
# bound on the damping. The thesis's Chapter 8 uses another setting, which this example does not run: thirty draws, each taking ten
# training and four validation records from a pool of 28 and testing on the other fourteen; the validation records choose the number
# of masters between three and six; a bound keeps each master's damping above half its linear value inside the trained amplitudes;
# the rule asks that at least 27 of the 30 draws pass. The thesis's figures of Section 8.1 come from that setting, not from this
# walkthrough. The gates compare with the stored identification of draw 1 of the earlier setting, not with a number the thesis prints.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify.jl"))                                  # the records and the fit with chosen masters

# ## The load and the sensors
#
# Hammers hit at three positions; each force is one load. The records hold the impulses of the filtered forces between two readings
# and three velocities with noise of 1 % of their rms. The records come from runs of the full model.

records = beam_records();
tests = [r for r in records if r.split == "test"]
println(count(r -> r.split != "test", records), " records to train and validate, ",
    length(tests), " test records of ", length(tests[1].t), " readings")

# ## The masters
#
# The identified model has seven mode pairs, and the four of largest share of the response are masters. `fit_context` gathers the records;
# `fit_task` makes the linear start, orders the pairs by share, and refines all parameters on the simulation error.
# Draw 1 fixes the split of the records and the noise.
#
# ## The identification

folder = mkpath(joinpath(@__DIR__, "out", "walkthrough", "fit_" *
                                                         Libc.strftime("%Y%m%d_%H%M%S", time())))      # a new folder: no stored fit is loaded
context = fit_context("beam", records; out = folder, worker = "walkthrough")
fit_task(context, 7, 4, 1, 240)                                             # pairs, masters, draw, evaluations per parameter
fit = deserialize(joinpath(folder, "fit_p7_m4_d1_cap240.jls"))
for (j, λ) in enumerate(fit.model.λ)
    println("master ", j, ": ",
        round(imag(λ) / imag(fit.model.λ[argmin(imag.(fit.model.λ))]); digits = 2),
        " times the lowest master's frequency, damping ratio ",
        round(-real(λ) / abs(λ); digits = 4))
end

# ## Against the stored identification of draw 1
#
# The gate is the error of the free run on the four test records, against the stored identification of draw 1 of the earlier
# setting. Round-off takes another path on another machine, so two significant digits are asked.

stored = deserialize(thesis_data("hammer_beam", "fixtures", "pc_results_2026-12-01",
    "A", "fits", "beam_tr", "fit_p7_m4_d1_cap240.jls"))
for (new, old) in zip(fit.scores, stored.scores)
    println(rpad(new[1], 42), "relative error ", round(new[3]; sigdigits = 5),
        ", stored ", round(old[3]; sigdigits = 5))
end
for i in 1:length(fit.scores)
    gate("test error on " * fit.scores[i][1], fit.scores[i][3],
        round(stored.scores[i][3]; sigdigits = 2); source = "the stored identification has")
end

# ## One test record
#
# Two impacts at positions and times no training record has. The model runs on the impulses alone.

record = argmax(r -> maximum(abs, r.C), [r for r in tests if occursin("pair", r.name)]);
h = record.t[2] - record.t[1]
y = simulate(fit.model, record.path)
file = joinpath(@__DIR__, "out", "walkthrough", "hammer_beam.csv")
write_record(file; title = "two impacts, test record", time = record.t,
    time_label = "time (ms)", load_label = "force (N)",
    response_label = "velocity (m/s)", period = 2π / minimum(imag, fit.model.λ),
    loads = ["hammer $j" => [record.path[j + 1, :] ./ h; 0.0]
             for j in 1:(size(record.path, 1) - 1)],
    responses = [("$m: sensor $i" => v[i, :] for i in 1:size(record.Y, 1)
    for (m, v) in (("measured", record.Y), ("identified model", y)))...])
draw(file)

# ## Another load
#
# `simulate(fit.model, path)` takes any record of impulses at the three positions: the first row is the time step, the others the
# impulses. For other records, give `fit_context` a vector of named tuples like those of `beam_records`. `fit_task(context, 7, 2, 1, 240)`
# fits two masters instead of four; draws 2, 3, … take another split and another noise.
