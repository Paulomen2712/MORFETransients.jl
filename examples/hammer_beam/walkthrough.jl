# # A clamped beam under a hammer, identified from three sensors
#
# This walkthrough LOADS the stored fit of draw 2 of Chapter 8 (Section 8.1, "Beam under hammer impacts"); it fits nothing. That fit
# was made on another computer, in the thirty-draw run of the thesis. To fit draw 2 again on this computer, run
# `thirty_draws.jl --refit 2` (examples/hammer_beam/; to be added). The tables of all thirty draws are in the data bundle
# (hammer_beam/fixtures/pc_results_2026-12-12/id_draws/). About one minute:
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
# ## The setting of Chapter 8
#
# Each draw takes ten training and four validation records from a pool of 28 and adds 1 % noise; the validation records choose the
# number of masters between three and six; a bound keeps each master's damping above half its linear value inside the trained
# amplitudes; every draw is tested on the same twelve test records. Draw 2 chose four masters.

println("The stored fit of draw 2 of Chapter 8, made on another computer, is loaded (no fit runs here); ",
    "to refit it: thirty_draws.jl --refit 2")

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
isdefined(@__MODULE__, :read_yA) || include(joinpath(@__DIR__, "..", "common", "RecordFiles.jl"))
using Serialization, Random, Statistics
using MORFETransients
const ID = MORFETransients.Identification

# ## The records
#
# Hammers hit at three positions; each force is one load. The records hold the impulses of the filtered forces between two readings
# and three velocities. The pool's 28 records and the twelve test records come from runs of the full model.

H = thesis_data("hammer_beam", "fixtures")
POOL_DIRS = (("P1_", joinpath(H, "investigations", "ident_fastssm_2026-11-15", "data", "beam_mesh_acq")),
             ("P2_", joinpath(H, "pool_acq", "redraw")))
TEST_DIRS = (joinpath(H, "investigations", "night_2026-11-14", "ident_beam", "data", "mesh_acq"),
             joinpath(H, "pc_results_2026-12-01", "A", "hits_r3"))
pool = Any[]
for (pre, dir) in POOL_DIRS, f in sort(readdir(dir))
    (startswith(f, "R1_train_") || startswith(f, "R1_val_")) && endswith(f, ".csv") || continue
    r = read_yA(joinpath(dir, f), "pool", "pool"); push!(pool, merge(r, (; name = pre * r.name)))
end
pool = sort(pool; by = r -> r.name)
tests = [read_yA(joinpath(D, f), "test", f[11:(end - 4)]) for D in TEST_DIRS for f in sort(readdir(D))
         if startswith(f, "test_mesh_") && endswith(f, ".csv")]
println(length(pool), " pool records, ", length(tests), " test records")

# Draw d: the split of the pool and the 1 % noise on the training and validation records (the seeds of Chapter 8's run).
function draw_of(pool, d, noise)
    p = randperm(MersenneTwister(2026121100 + d), length(pool))
    trc = pool[p[1:10]]; vac = pool[p[11:14]]
    wcl = vec(sqrt.(mean(abs2, reduce(hcat, [r.C for r in trc]); dims = 2)))
    rng = MersenneTwister(2026121200 + d)
    noisy(r) = merge(r, (; Y = r.C .+ noise .* wcl .* randn(rng, size(r.C)...)))
    return [noisy(r) for r in trc], [noisy(r) for r in vac]
end
training, validation = draw_of(pool, 2, 0.01)

# ## The stored fit of draw 2
#
# `fit_m4_d2.jls` holds the identified model (four masters, damping bounded: `model_bounded`) with its stored test errors;
# `fit_m0_d2.jls` the linear model of the same draw.

work = thesis_data("hammer_beam", "fixtures", "pc_results_2026-12-11", "id_draws", "work", "n1")
s = deserialize(joinpath(work, "fit_m4_d2.jls"))
s0 = deserialize(joinpath(work, "fit_m0_d2.jls"))
model, linear = s.model_bounded, s0.model
freq_Hz(λ) = imag(λ) * 1000 / 2π
println("masters chosen: ", s.m)
for (j, λ) in enumerate(model.λ)
    println("master ", j, ": ", round(freq_Hz(λ); digits = 2), " Hz, damping ratio ", round(-real(λ) / abs(λ); digits = 5))
end

# ## The twelve test records
#
# The relative error of the free run on each test record, for the identified model and for the linear model, against the errors
# stored with the fit. Round-off takes another path on another machine, so two significant digits are asked.

err(m, r, w) = test_error(m, r; clean = r.C, weights = w, start = max(1, r.start))
stored_error(r) = only([x[2] for x in s.bounded.tests if x[1] == r.name])
println(rpad("test record", 44), rpad("identified", 14), rpad("stored", 14), "linear")
for r in tests
    println(rpad(r.name, 44), rpad(round(err(model, r, s.weights); sigdigits = 4), 14),
        rpad(round(stored_error(r); sigdigits = 4), 14), round(err(linear, r, s0.weights); sigdigits = 4))
end
gate("masters chosen", Float64(s.m), 4.0; digits = 1, source = "Chapter 8's draw 2 has")
for r in tests
    gate("test error on " * r.name, err(model, r, s.weights), round(stored_error(r); sigdigits = 2); source = "the stored fit has")
end

# ## The record of Figure 8.2
#
# Two impacts at positions and times no training record has. The models run on the impulses alone.

record = only([r for r in tests if r.name == "m_pair_0.30_0.70_a0.2_d0.5"])
gate("Figure 8.2 record, identified", err(model, record, s.weights), 0.039; source = "the stored fit has")
gate("Figure 8.2 record, linear", err(linear, record, s0.weights), 0.13; source = "the stored linear model has")
Y, Y0 = ID.free_run(model, record.path), ID.free_run(linear, record.path)
h = record.t[2] - record.t[1]
file = joinpath(@__DIR__, "out", "walkthrough", "hammer_beam.csv")
write_record(file; title = "two impacts, test record " * record.name, time = record.t,
    time_label = "time (ms)", load_label = "force (N)",
    response_label = "velocity (m/s)", period = 2π / minimum(imag, model.λ),
    loads = ["hammer $j" => [record.path[j + 1, :] ./ h; 0.0] for j in 1:(size(record.path, 1) - 1)],
    responses = [("$m: sensor $i" => v[i, :] for i in 1:size(record.Y, 1)
                  for (m, v) in (("measured", record.Y), ("fitted model", Y)))...])
draw(file)
# the record of Figure 8.2 with the linear model beside (not drawn: the plot script knows the measured and the fitted model only)
write_record(joinpath(@__DIR__, "out", "walkthrough", "hammer_beam_figure_8.2.csv"); title = "Figure 8.2 record " * record.name,
    time = record.t, time_label = "time (ms)", load_label = "force (N)", response_label = "velocity (m/s)",
    period = 2π / minimum(imag, model.λ),
    loads = ["hammer $j" => [record.path[j + 1, :] ./ h; 0.0] for j in 1:(size(record.path, 1) - 1)],
    responses = [("$m: sensor $i" => v[i, :] for i in 1:size(record.Y, 1)
                  for (m, v) in (("measured", record.Y), ("identified", Y), ("linear", Y0)))...])

# ## The backbone
#
# The frequency and damping ratio of the lowest master against its amplitude, up to 1.2 times the amplitude it reaches on the
# training records (Figure 8.4 draws these rows for all thirty draws).

j = argmin(abs.(freq_Hz.(model.λ) .- 85.53))
rows = [r for r in backbone_rows(model, training) if r[1] == j]
bfile = joinpath(@__DIR__, "out", "walkthrough", "hammer_beam_backbone.csv")
open(bfile, "w") do io
    println(io, "a,fHz,damping_ratio,a_train")
    for (_, a, ω, ζ, atr) in rows; println(io, join((a, ω * 1000 / 2π, ζ, atr), ",")); end
end
println("backbone of master ", j, ": trained amplitude ", round(rows[1][5]; sigdigits = 4), ", frequency ",
    round(rows[1][3] * 1000 / 2π; digits = 2), " Hz at 0 and ", round(rows[end][3] * 1000 / 2π; digits = 2),
    " Hz at 1.2 a_train; damping ratio at a_train ", round(rows[68][4]; sigdigits = 3), "  (", bfile, ")")
stored_bb = [parse.(Float64, split(l, ",")) for l in readlines(thesis_data("hammer_beam", "fixtures", "figures_8.2_and_8.4",
    "beam_backbones_30_draws.csv"))[2:end] if startswith(l, "2,")]
gate("trained amplitude of the backbone", rows[1][5], round(stored_bb[1][7]; sigdigits = 2); source = "Figure 8.4's rows have")
gate("damping ratio at the trained amplitude", rows[68][4], round(stored_bb[68][6]; sigdigits = 2); source = "Figure 8.4's rows have")

# ## Another load
#
# `ID.free_run(model, path)` takes any record of impulses at the three positions: the first row is the time step, the others the
# impulses.
