# # A swimmer identified from two sensors
#
# The swimmer of the example boxes of Chapter 7. About a minute:
#
#     julia --project=examples examples/swimmer/walkthrough.jl
#
# ## The structure and its equation
#
# A three-link swimmer moves in a fluid without inertia. Two torques u₁, u₂ bend its two elastic joints by the angles θ₁, θ₂:
#
#     G θ̇ + k θ = (u₁, u₂),      ẋ = θᵀ H θ̇
#
# The joints relax at two real rates. The net displacement x is, to second order, the signed area the two angles enclose, so it
# remembers which torque came first. Here these equations are unknown: the model is fitted to recorded torques and sensors.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify_two_sensors.jl"))                      # the records and the two steps of the fit

# ## The load and the sensors
#
# Each record holds the impulses of the two torques between two readings, and two sensors: the displacement x and the angle of the
# first joint, with noise of 1 % of their rms. Time is in stroke periods T, with 40 readings per period. Sixteen records train, four
# validate, and the test records are not used in the fit.

training, validation, tests = thesis_draw(1)
println(
    length(training), " training records, ", length(validation), " validation records, ",
    length(tests), " test records of the kinds ", join(unique(r.cls for r in tests), ", "))

# ## The masters
#
# None. Turning both torques round leaves x as it is: x has no linear part, so no rate can be read from it. The joint's angle is
# linear in the torques and decays without oscillating: two real rates, no mode pair, no master. The model of x is its readout alone,
# a sum of terms in the torques.
#
# ## The fit
#
# `two_sensor_fit` first reads the two rates from the angle (`identify_linear_part`). Then it offers x every convolution of one torque
# and every nested convolution of two torques at the rates zero and these two, and every product of two convolutions of one torque, and solves one least-squares problem (`identify`). The
# validation records accept or reject the whole set.

seconds = @elapsed fit = two_sensor_fit(training, validation)
println("identified in ", round(seconds; digits = 0), " s: ", fit.terms,
    " terms", fit.kept ? "" : " (rejected on the validation records)")
println("the rates of the joints in the equations, for comparison only: ", TRUE_RATES)
# the thesis prints both (no macro): the table of Example 7.2 in Section 7.3, "read from θ₁: −0.997/T, −2.352/T"
gate("first rate, read from the joint's angle, per T", fit.rates[1], -0.997; digits = 3)
gate("second rate, read from the joint's angle, per T", fit.rates[2], -2.352; digits = 4)

# ## Against the measured sensor
#
# The identified model runs freely on the impulses of a test record: it never sees x. The error is against the reading without noise.

for kind in unique(r.cls for r in tests)
    println(rpad(kind, 14),
        "median relative error ",
        round(median(error_on_x(fit.model, r) for r in tests if r.cls == kind); sigdigits = 2))
end
longest = argmax(r -> length(r.t), [r for r in tests if r.cls == tests[1].cls])
record = longest;
h = record.t[2] - record.t[1]
file = joinpath(@__DIR__, "out", "walkthrough", "swimmer.csv")
write_record(file; title = "test record $(record.name)", time = record.t,
    time_label = "time (stroke periods)", load_label = "torque",
    response_label = "net displacement", period = 1.0, loads = ["joint $j" =>
                                                                    [record.path[j + 1, :] ./
                                                                     h; 0.0] for j in 1:2],
    responses = ["measured: net displacement" => record.Y[1, :],
        "identified model: net displacement" => F.simulate(fit.model, record.path)[1, :]])
draw(file)

# ## Another load
#
# `F.simulate(fit.model, path)` takes any record of impulses: a matrix whose first row is the time step and whose rows 2 and 3 are
# the impulses of the two torques in each step. To fit other records, build the same named tuples (t, Y, path) and call
# `two_sensor_fit`. A model with at most two torques in a term is of second order in the torques: at larger strokes it needs terms with more of them.
