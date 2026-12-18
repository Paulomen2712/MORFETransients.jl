# # The two masses
#
# The smallest example of the thesis (Chapters 3 and 4). It runs in about 20 seconds, most of it Julia's compilation:
#
#     julia --project=examples examples/two_masses/walkthrough.jl
#
# ## The structure and its equation
#
# Two unit masses are each tied to the ground by a spring k_g and a damper c_g, and to each other by a spring k_c and a damper
# c_c. A cubic spring κ and a force f(t) act on the first mass:
#
#     ẍ₁ + c_g ẋ₁ + c_c (ẋ₁ − ẋ₂) + k_g x₁ + k_c (x₁ − x₂) + κ x₁³ = f(t)
#     ẍ₂ + c_g ẋ₂ + c_c (ẋ₂ − ẋ₁) + k_g x₂ + k_c (x₂ − x₁)         = 0
#
# with k_g = k_c = 1, c_g = 0.02, c_c = 0.04 and κ = 1. `model.jl` gives the package the matrices M, C, K, the cubic spring as a
# function of three vectors, the loads and the sensors (here both displacements):

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
include(joinpath(@__DIR__, "model.jl"))
println("M = ", M, "   C = ", C, "   K = ", K)

# ## The loads
#
# Each load has a number, its load letter. Load 1 is the force f on mass 1. Load 2 multiplies the state: it changes the ground
# spring of mass 1 in time, so it is the force −k_g x₁ times the load's history. `loads.jl` gives both the history of a smooth
# pulse, over three periods of the first mode; `rates(1.0)` samples them at the ends and at the middle of every step.

include(joinpath(@__DIR__, "loads.jl"))
X = rates(1.0)
println(size(X, 1), " samples of ", size(X, 2), " loads, step ", h, ", ", N, " steps")

# ## The masters and the kept slaves
#
# The structure has two mode pairs: the masses move in phase or out of phase. The in-phase pair is the master: the reduced
# model integrates its equation. The out-of-phase pair is the slave: the parametrisation gives it from the master and the loads.
# The force on mass 1 drives both pairs. Its component on the slave, the slave's modal load g₂,₁ = ψ₂ᴴe₁ with the left mode
# ψ₂ᴴ = y₂ᵀ/(2i Im λ₂), is what is lost when the load acts on the master only:

println("master λ₁ = ", round(master.λ; digits = 4), ",  slave λ₂ = ", round(slave.λ; digits = 4))
g21 = slave.φ[1] / (2im * imag(slave.λ))
println("slave's modal load g₂,₁ = ", round(g21; digits = 4))
# the thesis prints it: \tmbB (thesis/numbers/numbers.tex), Example 3.4 "The modes of the two masses"
gate("imaginary part of the slave's modal load", imag(g21), -0.2042; digits = 4)

# ## The build
#
# `parametrise` solves the cohomological equations, one linear system per coefficient. Three orders are chosen:
#   master_order = 5   the terms in the master only, to degree five
#   joint_order = 3   the terms with a load: degree in the master plus number of load letters at most three
#   max_load_letters = 2   at most two load letters in one term
# The slave pair is passed in the list of kept slaves. The loads then enter through convolutions at the slave's rate, which the
# reduced model carries as first-order filters beside the master.

pc = parametrise(ops, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)
println(length(pc.rates), " convolutions, at rates ", round.(pc.rates; digits = 3))

# The same build without its convolutions is the load projected: the load acts on the master only.

projected = load_projected(pc)

# ## One run
#
# `integrate_product` integrates the master and the convolutions and evaluates the sensors at every step.

words = integrate_product(pc, h, X).obs
without_words = integrate_product(projected, h, X).obs

# ## Against the full model
#
# `fom(1.0, 16)` integrates the two equations above with the Runge-Kutta rule at a sixteenth of the step. The error is the norm of
# the difference over the record, both displacements together, over the norm of the full model's.

include(joinpath(@__DIR__, "full_model.jl"))
full = fom(1.0, 16)
error_words = relative_l2(words, full);
error_projected = relative_l2(without_words, full)
println("relative error: reduced model ", round(error_words; sigdigits = 4),
    ", load projected ", round(error_projected; sigdigits = 4))
# the thesis prints neither number: both are points of the figure in Example 4.11 (thesis/figures/ch04/src/
# two_masses_orders_and_kinds.csv: 2.098011e-03 and 3.614036e-01)
source = "the figure of the thesis's Example 4.11 plots"
gate("relative error of the reduced model", error_words, 0.0021; source)
gate("relative error with the load projected", error_projected, 0.36; source)

# The histories go to a CSV, and the CSV to three plots: the loads, the responses, and each model's error in time.

file = joinpath(@__DIR__, "out", "walkthrough", "two_masses.csv")
write_record(file; title = "two smooth pulses", time = (0:N) .* h,
    time_label = "time", load_label = "load",
    response_label = "displacement", period = T / 3,
    loads = [
        "force on mass 1" => X[1:2:end, 1], "change of the ground spring" => X[1:2:end, 2]],
    responses = [("$name: mass $i" => y[i, :] for i in 1:2
    for (name, y) in (("full model", full), ("load projected", without_words), (
        "reduced model", words)))...])
draw(file)

# ## Another load
#
# Any two histories will do: a matrix with a row for every half step and a column for each load. For a force alone, twice as strong:
#
#     X2 = hcat(2 .* X[:, 1], zero(X[:, 2]));  integrate_product(pc, h, X2).obs
#
# The build does not change with the load's history, only with the place where it acts (`letters` in model.jl). `fom` reads the pulses
# of loads.jl, so change them there to compare with the full model. The parametrisation is a series about the rest position: as
# the response grows, the error grows with it; `rates(1.5)` against `fom(1.5, 16)` shows by how much.
