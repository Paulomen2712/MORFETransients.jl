# # A shallow arch under a short pulse
#
# Section "A shallow arch under short pulses" of the thesis. About two and a half minutes: the mesh's operators and one build.
#
#     julia --project=examples examples/arch/walkthrough.jl
#
# ## The structure and its equation
#
# A shallow arch, 1 000 mm long and 10 mm thick with a rise of 30 mm, is clamped at both ends and meshed with 120 hexahedra of 27
# nodes. Its 4 977 free displacements x obey
#
#     M ẍ + C ẋ + K x + f₂(x, x) + f₃(x, x, x) = b p(t)
#
# The quadratic and cubic forces are those of a Saint Venant-Kirchhoff material; b is a unit force at the crown. Units: mm, N, ms.
# `arch_model` assembles the model with MORFEFerrite and checks it against the stored matrices (`examples/common/ThesisData.jl` says
# where the stored data are).

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "reduced_model.jl"))                             # the model, the loads, the scoring and the build
BLAS.set_num_threads(1)
A = arch_model()
println(A.n, " unknowns; mode 3, the first symmetric one, at ", round(1000 / T1; digits = 1), " Hz")

# ## The load
#
# A pulse on the crown: a half sine of a tenth of a master period, starting at half a period. Its size is given by the crown's
# linear peak in thicknesses h: 0.8 h here, the largest pulse of the thesis. `impact(t, level)` in loads.jl is its history.

level = 0.8;
h = T1 / 400;
n = 4000                                         # 400 steps per master period, ten periods
X = [impact((j - 1) * h / 2, level) for j in 1:(2n + 1)]                    # at the ends and the middle of every step

# ## The masters and the kept slaves
#
# The masters are modes 3, 4 and 8, the pairs that carry the crown's response. Six slaves are kept: modes 12, 15, 21, 25, 29 and 30,
# the others of the lowest thirty that the load drives. The damping is Rayleigh's: mode 4 decays three times as fast as mode 3, so
# the slaves forget the pulse faster than the masters.
#
# ## The build
#
# `build` in reduced_model.jl hands the operators and the pairs to `parametrise`: master order three, joint order three, at most two
# load letters.

pc, seconds = build(A; masters = [3, 4, 8], joint = 3)
println("built in ", round(seconds; digits = 0), " s: 6 master coordinates and ",
    length(pc.rates), " convolutions, for ", A.n, " unknowns")
projected = load_projected(pc)                                              # the same build without its convolutions

# ## One run, and the stored full model
#
# The full model's run at the same step is stored: the implicit midpoint rule over ten periods. `full_model.jl` makes it again.
# The error is taken from the pulse on (`window_error` in score.jl).

words = integrate_product(pc, h, X).obs[1, :]
without_words = integrate_product(projected, h, X).obs[1, :]
full = stored_rayleigh_full(level)
println("largest crown displacement: full model ", round(maximum(abs, full); digits = 3),
    " mm, reduced model ", round(maximum(abs, words); digits = 3), " mm")
println("relative error with the load projected: ", round(window_error(without_words, full); sigdigits = 3))
gate("relative error of the reduced model with three master pairs", window_error(words, full), 2.0e-3;
    source = "against the full model at the same step, the stored result has")

file = joinpath(@__DIR__, "out", "walkthrough", "arch.csv")
write_record(file; title = "pulse of 0.8 h at the crown", time = (0:n) .* h,
    time_label = "time (ms)", load_label = "force factor p(t)",
    response_label = "displacement (mm)", period = T1, zoom = (0.4T1, 2.4T1), loads = ["pulse" =>
        X[1:2:end]],
    responses = ["full model: crown" => full,
        "load projected: crown" => without_words, "reduced model: crown" => words])
draw(file)

# ## Another load
#
# The build holds for any history of the crown force: fill X with another p(t) at every half step and call `integrate_product`
# again. Stored runs of the full model exist for the levels 0.2, 0.4 and 0.8. A force at another place changes b, and needs a new build.
