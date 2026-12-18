# # The television tower under an earthquake
#
# Section "The television tower under ground motion" of the thesis. A few minutes: the mesh's operators; the reduced model is loaded.
#
#     julia --project=examples examples/tower/walkthrough.jl
#
# ## The structure and its equation
#
# The tower is a slender cantilever with a heavy ball near its top, shaken at its base. The displacements x relative to the base obey
#
#     M ẍ + C ẋ + K x + f₂(x, x) + f₃(x, x, x) = g_H a_H(t) + g_V a_V(t)
#
# a_H and a_V are the horizontal and the vertical ground acceleration, and g_H, g_V the forces of inertia of a unit acceleration.
# Units: mm, N, ms. `ball_setup` reads the mesh and assembles the model.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
using MORFETransients, Statistics
using MORFETransients.OnlineIntegration: integrate_product
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
S = ball_setup(; nev = 24);
T1 = S.T1
println(S.N, " unknowns; first bending frequency ", round(1000 / T1; digits = 1), " Hz")

# ## The load
#
# The earthquake of Hector Mine, California, 1999: the horizontal and the vertical motion of one station of the U.S. Geological
# Survey. The tower is a small model, 224 mm tall, so the record is played 624 times faster than recorded, and both motions are
# raised by one factor to reach the nonlinear range. The readings are linear in between.

quake = thesis_data("tower", "hector_mine")
function table(file)
    (L = filter(l -> !startswith(l, "#"), readlines(file));
        (split(L[1], ","),
            reduce(hcat, [parse.(Float64, split(l, ",")) for l in L[2:end]])))
end
_, record = table(joinpath(quake, "record_B.csv"))                          # rows: time (ms), horizontal, vertical (mm/ms²)
const dt = record[1, 2]                                                     # the record's own step, 0.0447 ms
function between(t, a)
    (k = floor(Int, t / dt + 1e-9);
        k + 2 > length(a) ? 0.0 :
        a[k + 1] + (a[k + 2] - a[k + 1]) * clamp(t / dt - k, 0, 1))
end
h = T1 / 400;
n = 2400                                                      # 400 steps per master period, six periods
X = [between((j - 1) * h / 2, record[i, :]) for j in 1:(2n + 1), i in 2:3]  # at the ends and the middle of every step
println("peaks: horizontal ", round(maximum(abs, X[:, 1]); digits = 1),
    ", vertical ", round(maximum(abs, X[:, 2]); digits = 1), " mm/ms²")

# ## The masters and the kept slaves
#
# The masters are modes 1 and 3, the bending pairs in the plane of shaking. The vertical motion does not push them: only slaves
# carry it. Ten slaves are kept, the bending modes 6, 9, 12, 14, 18, 19 and 23 of the horizontal load and the modes 8, 15 and 24 the
# vertical load drives most. `g` below is each motion's component on the first modes:

for (name, g) in (("horizontal", S.gH), ("vertical", S.gV))
    println(rpad(name, 11), "load on modes 1, 3, 8: ",
        join([round(abs(S.Φ[:, j]' * g); sigdigits = 2) for j in (1, 3, 8)], ", "))
end

# ## The build
#
# Master order seven, joint order three, at most two load letters. The build is made by `reduced_model.jl joint=3 letter=2`; it takes
# longer than a walkthrough should, so the stored one is loaded here.

using Serialization
pc = deserialize(joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls"))
println("loaded: 4 master coordinates and ", length(pc.rates),
    " convolutions, for ", S.N, " unknowns")
projected = load_projected(pc)                                              # the same build without its convolutions

# ## One run, and the stored full model
#
# The sensors of the build are the tip drift (1) and the base shear (3). The full model's run at the same step is stored; it took 20
# minutes (`full_model.jl` makes such runs).

seconds = @elapsed y = integrate_product(pc, h, X).obs
println("reduced model: ", round(seconds; digits = 2), " s, with compilation")
yp = integrate_product(projected, h, X).obs
head, F = table(joinpath(quake, "fom", "s1_HV_npt400", "obs.csv"))
full = Dict(1 => F[findfirst(==("tip_drift_mm"), head), :], 3 =>
    F[findfirst(==("base_shear_N"), head), :])
for (i, name) in ((1, "tip drift"), (3, "base shear"))
    println(name, ", relative error with the load projected: ",
        round(relative_l2(yp[i, :], full[i]); sigdigits = 3))
end
source = "Figure 6.6 of the thesis plots"
gate("relative error of the reduced model, tip drift", relative_l2(y[1, :], full[1]), 0.0013; source)
gate("relative error of the reduced model, base shear", relative_l2(y[3, :], full[3]), 0.048; source)

file = joinpath(@__DIR__, "out", "walkthrough", "tower.csv")
write_record(file; title = "Hector Mine 1999, both motions", time = (0:n) .* h,
    time_label = "time (ms)", load_label = "acceleration (mm/ms²)",
    response_label = "tip drift (mm) | base shear (N)", period = T1, loads = [
        "horizontal" => X[1:2:end, 1], "vertical" => X[1:2:end, 2]],
    responses = [("$m: $name" => v for (i, name) in ((1, "tip drift"), (3, "base shear"))
    for (m, v) in (("full model", full[i]), ("load projected", yp[i, :]), (
        "reduced model", y[i, :])))...])
draw(file)

# ## Another load
#
# Another earthquake: two accelerations at every half step, in the two columns of X, and `integrate_product` again. `loads.jl` reads
# the synthetic motion GM14 of the thesis (`record_acceleration`). The build does not change: it holds for every pair of base motions.
# The vertical motion alone gives no tip drift; the drift it adds to the horizontal one is the product of the two loads.
