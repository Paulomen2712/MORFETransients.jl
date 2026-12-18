# # A turbine blade under a pressure pulse
#
# Section "A turbine blade: one reduced model for many loads" of the thesis. A few minutes: the mesh's operators; the reduced model
# is loaded (`build=yes` makes it again).
#
#     julia --project=examples examples/blade/walkthrough.jl
#
# ## The structure and its equation
#
# A thin, twisted titanium blade, 1.006 m long, is clamped at its root and loaded by a pressure on one face. Its 8 910 free
# displacements x obey
#
#     M ẍ + α M ẋ + K x + f₂(x, x) + f₃(x, x, x) = g p(t)
#
# p(t) is the pressure in Pa and g the nodal forces of a unit pressure on the undeformed face. Units: m, N, s. `blade_chart_case`
# assembles the model with MORFEFerrite and checks it against the stored matrices.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "joint_orders.jl"))                              # the model, the pulses and the stored records
BLAS.set_num_threads(1)
blade = blade_chart_case(; nev = 28);
T1 = BLADE_T1
println(blade.n, " unknowns; first flapwise frequency ", round(1 / T1; digits = 1), " Hz")

# ## The load
#
# One smooth pulse that rises and falls over one master period, p(t) = P₀ (1 − cos 2πt/T₁)/2, with its peak P₀ chosen so that the
# linear tip displacement is 4 % of the span. `readrec` gives its samples at every half step with the full model's stored tip.

pulse = readrec("pulse_P0_7447p8_npt400", T1)
println("peak pressure ", pulse.P0, " Pa, ", pulse.n ÷ 400,
    " master periods at ", pulse.npt, " steps per period")

# ## The masters and the kept slaves
#
# The masters are the modes 1, 3 and 2, by their response at the tip. Six slaves are kept, the modes 5, 6, 7, 8, 23 and 26: those with
# the largest shares of the tip's response to the load, and those that couple to the masters.

masters = [1, 3, 2];
kept = [j for j in BLADE_KERNEL if !(j in masters)]
println(
    "masters ", masters, ", kept slaves ", kept, "; their frequencies over the first: ",
    round.(blade.ω[kept] ./ blade.ω[1]; digits = 1))

# ## The build
#
# Master order three, joint order three, at most two load letters. The stored build was made with the call below.

if "build=yes" in ARGS
    pair(j) = spectral_pair(blade.ops, blade.Φ[:, j])
    pc = parametrise(blade.ops, pair.(masters), pair.(kept);
        master_order = 3, joint_order = 3, max_load_letters = 2)
else
    using Serialization
    pc = deserialize(joinpath(ENV["MORFE_DATA"], "pm_2026-11-22", "runs",
        "mc_master_curves", "blade_m1-3-2_60a2b4e.jls"))
end
println("6 master coordinates and ", length(pc.rates),
    " convolutions, for ", blade.n, " unknowns")
projected = load_projected(pc)                                              # the same build without its convolutions

# ## One run, and the stored full model
#
# The full model's run at the same step is stored: the implicit midpoint rule over the same record (`full_model.jl` makes such runs).

words = integrate_product(pc, pulse.h, pulse.X).obs[1, :]
without_words = integrate_product(projected, pulse.h, pulse.X).obs[1, :]
println("largest tip displacement: full model ",
    round(1000 * maximum(abs, pulse.y); digits = 2), " mm, reduced model ",
    round(1000 * maximum(abs, words); digits = 2), " mm")
println("relative error with the load projected: ", round(relative_l2(without_words, pulse.y); sigdigits = 3))
# the thesis prints it: \sEBladePFullWThree (thesis/numbers/numbers_story_E.tex), Section 6.4.2 "Choice of masters"
gate("relative error of the reduced model with three master pairs", relative_l2(words, pulse.y), 1.7e-3)

file = joinpath(@__DIR__, "out", "walkthrough", "blade.csv")
write_record(file; title = "one-period pressure pulse", time = (0:pulse.n) .* pulse.h,
    load_label = "pressure (Pa)", response_label = "displacement (mm)",
    period = T1, zoom = (0.0, 3T1), loads = ["pressure" => pulse.X[1:2:end]],
    responses = [("$name: tip" => 1000 .* y
    for (name, y) in (("full model", pulse.y), ("load projected", without_words), (
        "reduced model", words)))...])
draw(file)

# ## Another load
#
# Any pressure history: its values at every half step in place of `pulse.X`, with the same build. `loads.jl` has the pulses of other
# widths and the random histories as sums of sines. The damping is proportional to the mass, so every mode decays at the same rate
# and the convolutions grow slowly: the model is for records short against 318 master periods.
