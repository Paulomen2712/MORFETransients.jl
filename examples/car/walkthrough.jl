# # Car suspension on a rough road
#
# Section 6.2 of the thesis. About two and a half minutes for the 50 roads of the gate (`roads=5` for a quick look):
#
#     julia --project=examples examples/car/walkthrough.jl
#
# ## The structure and its equation
#
# A rough road drives the wheel through the tyre, and the body rides on the suspension above it. Body m_s and wheel m_u move
# vertically, x = (x_s, x_u); r(t) is the elevation of the road under the wheel:
#
#     m_s ẍ_s + c_s (ẋ_s − ẋ_u) + k_s (x_s − x_u) + κ₁ (x_s − x_u)³ = 0
#     m_u ẍ_u − c_s (ẋ_s − ẋ_u) − k_s (x_s − x_u) − κ₁ (x_s − x_u)³ + c_u (ẋ_u − ṙ) + k_u (x_u − r) + κ₂ (x_u − r)³ = 0
#
# The values are those of Xu et al. (2025); they are in `model.jl` with the function that makes the package's operators.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
include(joinpath(@__DIR__, "model.jl"))
ops = car_operators()
println("body ", ms, " kg, wheel ", mu, " kg; springs ", ks, " and ",
    ku, " N/m; their cubic terms ", k1, " and ", k2, " N/m³")

# ## The load
#
# The tyre's force contains the road in four ways, so the road is four loads: r and ṙ as forces on the wheel, r² times the wheel's
# displacement, and r³ as a force; the first also multiplies x_u². `road_letters` in model.jl writes them, and `road_load` in
# loads.jl computes the four histories from r and ṙ.
#
# A road is a sum of 3 819 cosines up to 400 rad/s with the road spectrum of Xu et al. at 30 m/s and random phases, 60 s long.
# The road level scales its elevation. The 50 sets of phases are drawn here with the seed of the thesis's roads.

include(joinpath(@__DIR__, "loads.jl"))
module Levels
include(joinpath(@__DIR__, "levels_spectra.jl"))
end        # the thesis's road phases and its periodogram

options = Dict(split(a, "="; limit = 2) for a in ARGS)
level = 5.0;
number_of_roads = parse(Int, get(options, "roads", "50"))
steps = 2^16;
h = T / steps
generator = Levels.numpy_rng(Levels.seed_of(level))
phases = [Levels.numpy_uniform(generator, 0.0, 2π, 3819) for _ in 1:number_of_roads]
r, rdot = road(phases[1], level, steps)                                     # at the ends and the middle of every step
println("road 1 at level ", level, ": largest elevation ",
    round(100 * maximum(abs, r); digits = 1), " cm")

# ## The master and the kept slave
#
# The body mode, near 1.24 Hz, is the master. The wheel mode, near 8.4 Hz, is a slave, and the road drives it.

body, wheel = car_pairs(ops)
println("master: body mode at ", round(imag(body.λ) / 2π; digits = 2),
    " Hz; kept slave: wheel mode at ", round(imag(wheel.λ) / 2π; digits = 2), " Hz")

# ## The build
#
# The master alone to order seven; terms with a load to joint order five (degree in the master plus number of load letters); up to
# three load letters. The load projected is the same build without its convolutions.

seconds = @elapsed pc = parametrise(
    ops, body, [wheel]; master_order = 7, joint_order = 5, max_load_letters = 3)
projected = load_projected(pc)
println("built in ", round(seconds; digits = 1), " s: ", length(pc.rates), " convolutions")

# ## One run, and the full model
#
# The full model is the car's two equations, integrated by the Runge-Kutta rule at the same step (`car` in full_model.jl).

include(joinpath(@__DIR__, "full_model.jl"))
X = road_load(r, rdot)
full = car(r, rdot, steps)
words = integrate_product(pc, h, X).obs
without_words = integrate_product(projected, h, X).obs
println("road 1, relative error of the wheel's displacement: reduced model ",
    round(relative_l2(words[2, :], full[2, :]); sigdigits = 3),
    ", load projected ", round(relative_l2(without_words[2, :], full[2, :]); sigdigits = 3))

file = joinpath(@__DIR__, "out", "walkthrough", "car.csv")
write_record(file; title = "one road at level 5", time = (0:steps) .* h,
    load_label = "road elevation (m)", response_label = "displacement (m)",
    period = 2π / imag(body.λ), zoom = (30.0, 32.0), every = 8, loads = ["road under the wheel" =>
        r[1:2:end]],
    responses = [("$name: $what" => y[i, :] for (i, what) in ((2, "wheel"), (1, "body"))
    for (name, y) in (("full model", full), ("load projected", without_words), (
        "reduced model", words)))...])
draw(file)

# ## The power in the wheel mode's band
#
# Only a model that keeps the slave's own response to the road can keep the wheel mode's band. The gate is the power of the wheel's
# displacement between 6.5 and 10.5 Hz, averaged over the roads, as a ratio to the full model's. The thesis prints no such ratio: it
# says that across the band the reduced model stays within a few per cent of the full model's PSD (Section 6.2.2, Figure 6.2). The gate
# compares with the release's own run of this walkthrough over 50 roads.

function band_power(y)
    ω, S = Levels.periodogram(y[2, 1:4:end], 4h)
    return sum(S[6.5 .<= ω ./ 2π .<= 10.5])
end
power = [band_power(full) band_power(words) band_power(without_words)]
for k in 2:number_of_roads
    rk, rdotk = road(phases[k], level, steps)
    Xk = road_load(rk, rdotk)
    global power = [power;
                    band_power(car(rk, rdotk, steps)) band_power(integrate_product(pc, h, Xk).obs) band_power(integrate_product(projected, h, Xk).obs)]
end
total = sum(power; dims = 1)
println("over ", number_of_roads, " roads, power in the band over the full car's: reduced model ",
    round(total[2] / total[1]; digits = 4),
    ", load projected ", round(total[3] / total[1]; sigdigits = 3))
number_of_roads == 50 ?
gate("power of the reduced model in the wheel mode's band", total[2] / total[1], 1.004; digits = 4,
    source = "the release's run of this walkthrough has") :
println("the gate needs the 50 roads of the thesis")

# ## Another load
#
# Another road: change `level`, or give `road` other phases. Another excitation: any r and ṙ at the ends and the middle of every step
# go through `road_load` into `integrate_product`, with no new build. The thesis (Section 6.2.3): the reduced model follows the full car up to
# road level 5; at level 8 its power in the wheel's band is a fifth too large, and at level 10 an order of magnitude too large,
# because the series has left its range. This walkthrough with `level = 8.0` prints 1.21 for that power, with `level = 10.0` 12.0.
