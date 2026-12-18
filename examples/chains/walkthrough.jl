# # Mean and variance of a chain without sampling
#
# Appendix D.6 "Moments without sampling" of the thesis, its Example D.1. About a minute once compiled, with no stored data:
#   julia --project=examples examples/chains/walkthrough.jl
#
# A chain of six masses with quadratic and cubic springs on mass 1 starts from its master pair. A load that varies in time as
# white noise, the derivative of a Brownian driver of intensity σ, modulates the ground spring of mass 1. The load has no
# constant load vector: it multiplies the state, so the words of one letter multiply the chain's own motion. The mean of the
# tip moves away from the deterministic path at second order in σ, and its variance has terms of second and fourth order.
#
# The words give both in closed form, without a sampled path: `word_moments` integrates the moments of the words of up to three
# letters as ordinary differential equations in time. The walkthrough computes them, then draws sampled paths of the reduced
# model (the product chart of the same chain under the same driver, `integrate_product_noise`) and compares.

include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
using MORFETransients, LinearAlgebra, SparseArrays, Random, Statistics, Printf
using MORFETransients.OnlineIntegration: BrownianSampler, integrate_product_noise
using MORFETransients.ResponseStatistics: word_moments

# ## The chain
#
# Six masses on ground springs, coupled by springs, with Rayleigh damping, as in Example D.1. The stiffness is scaled so that the
# fastest mode has the circular frequency 4π/10. Mass 1 carries a quadratic and a cubic spring. The load modulates mass 1's ground
# spring by ε = 0.3 times the white noise: its load vector is zero and its part that multiplies the state is -ε K_p, with
# K_p the ground spring of mass 1.

masses = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8]
n = length(masses)
kg, kc, α28, β28, k2_28, k3_28 = 4.0, 18.0, 0.04, 0.002, 8.0, 0.35
ε = 0.3
M = Matrix(Diagonal(masses))
K28 = zeros(n, n)
for i in 1:n
    K28[i, i] += kg
    i < n && (K28[i, i] += kc; K28[i + 1, i + 1] += kc; K28[i, i + 1] -= kc; K28[i + 1, i] -= kc)
end
s = (4π / 10) / sqrt(maximum(eigvals(Symmetric(K28), Symmetric(M))))
K = s^2 .* K28
C = s * α28 .* M .+ (β28 / s) .* K
κ2, κ3 = s^2 * k2_28, s^2 * k3_28
Kp = zeros(n, n)
Kp[1, 1] = s^2 * kg

# ## The closed form from the words
#
# `word_moments` takes the model in first-order form, ẋ = A x + ½H[x, x] + ⅙T[x, x, x] + (g + G x) σ Ḃ, with x the
# displacements and the velocities, here g = 0. It returns the deterministic path, the shift of the mean at second order and the
# variance from the words of one, two and three letters.

N = 2n
A = [zeros(n, n) I; -(M \ K) -(M \ C)]
G = zeros(N, N)
G[(n + 1):end, 1:n] .= -ε .* (M \ Kp)
H = zeros(N, N, N)
H[n + 1, 1, 1] = -2κ2 / masses[1]
T = zeros(N, N, N, N)
T[n + 1, 1, 1, 1] = -6κ3 / masses[1]

ev, Φ = eigen(A)
order = sortperm(abs.(ev))
ev, Φ = ev[order], Φ[:, order]
λ1 = ev[findfirst(e -> imag(e) > 0, ev)]
φ1 = Φ[:, findfirst(e -> imag(e) > 0, ev)]
φ1 = φ1 ./ φ1[1]
T1 = 2π / imag(λ1)
ωmax = maximum(abs.(ev))
σ = 3 * 0.3 / (ε * sqrt(3π / ωmax))
tend = 5T1
steps = Int(ceil(tend / (2π / ωmax / 60) / 100)) * 100
x0 = 2 .* real.(0.1 .* φ1)
tip = [zeros(1, n - 1) 1.0 zeros(1, n)]        # the readout: the tip's displacement
println(@sprintf("master period T1 = %.6g, fastest mode %.4g rad per unit time, σ = %.6g, %d steps over 5 T1", T1, ωmax, σ, steps))
println(@sprintf("start on the master pair: x1(0) = %.3g", x0[1]))

closed = word_moments(A, zeros(N), G, x0, σ, tend, steps; H, T, readouts = tip)
shift = closed.mean_shift[1, :]
variance = closed.variance[1, :]
println(@sprintf("tip at 5 T1, closed form: mean shift %.4g, variance %.4g (one letter %.4g, two and three letters %.4g)",
    shift[end], variance[end], closed.variance_one_letter[1, end],
    closed.variance_two_letters[1, end] + closed.variance_three_letters[1, end]))

# The thesis's figure of Example D.1 plots these curves; at five master periods it ends at the values below.

source = "the figure of the thesis's Example D.1 plots"
gate("mean shift of the tip at 5 T1", shift[end], -3.1e-4; source)
gate("variance of the tip at 5 T1", variance[end], 3.26e-4; digits = 3, source)

# ## Sampled paths of the reduced model
#
# The same chain as a model of the package: the quadratic and cubic springs as force terms, the load as a `Load` with a zero
# vector and the part that multiplies the state. The masters are the lowest pair and the five others are kept slaves; master and
# joint order 3 and up to three load letters, as the words of the closed form.

f2(u, v) = (y = zeros(ComplexF64, n); y[1] = κ2 * u[1] * v[1]; y)
f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = κ3 * u[1] * v[1] * w[1]; y)
ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
    load = [Load(zeros(n); G1 = -ε .* Kp)], sensors = reshape([zeros(n - 1); 1.0], n, 1))
modes = eigen(Symmetric(K), Symmetric(M)).vectors
master = spectral_pair(ops, modes[:, 1])
kernel = [spectral_pair(ops, modes[:, j]) for j in 2:n]
chart = parametrise(ops, master, kernel; master_order = 3, joint_order = 3, max_load_letters = 3)
println("the reduced model: ", length(chart.rates), " convolutions, ", size(chart.exponents, 1), " master monomials")

# The start: the master coordinate whose linear part puts mass 1 at 0.2, as the closed form starts. Each path draws the
# increments of the driver and the exact one-step increments of the one-letter convolutions jointly (`BrownianSampler`).

z0 = ComplexF64[0.1 / master.φ[1], 0.1 / conj(master.φ[1])]
h = tend / steps
paths = 1000
sampler = BrownianSampler(chart, h; σ = [σ])
rng = MersenneTwister(20261214)
Y = zeros(paths, steps + 1)
seconds = @elapsed for p in 1:paths
    Y[p, :] .= integrate_product_noise(chart, h, steps, rng; σ = [σ], z0, sampler).obs[1, :]
end
quiet = integrate_product(chart, h, zeros(2steps + 1); z0).obs[1, :]          # the same start without the load
println(@sprintf("%d paths of the reduced model in %.0f s", paths, seconds))

# ## The two compared
#
# The sampled mean minus the run without noise, and the sampled variance, against the closed form; two standard errors of the
# sample: of the mean sqrt(v/n), of the variance v sqrt(2/(n-1)). From half a master period on, as the thesis compares.

mean_shift_sampled = vec(mean(Y; dims = 1)) .- quiet
variance_sampled = vec(var(Y; dims = 1))
se_mean = sqrt.(variance_sampled ./ paths)
se_var = variance_sampled .* sqrt(2 / (paths - 1))
k0 = steps ÷ 10 + 1
inside_mean = count(abs.(shift[k0:end] .- mean_shift_sampled[k0:end]) .<= 2 .* se_mean[k0:end]) / length(k0:steps + 1)
inside_var = count(abs.(variance[k0:end] .- variance_sampled[k0:end]) .<= 2 .* se_var[k0:end]) / length(k0:steps + 1)
println(@sprintf("tip at 5 T1, sampled: mean shift %.4g ± %.2g, variance %.4g ± %.2g", mean_shift_sampled[end], 2se_mean[end],
    variance_sampled[end], 2se_var[end]))
println(@sprintf("times from 0.5 T1 on with the closed form inside two standard errors: mean %.0f %%, variance %.0f %%",
    100inside_mean, 100inside_var))
println(@sprintf("largest variance: closed form %.4g, sampled %.4g", maximum(variance), maximum(variance_sampled)))

# Against 10 000 sampled paths of the full chain, the thesis finds the mean inside two standard errors at every time and the
# variance at 94 % of the times. Here the sample is of the reduced model and smaller, so its band is wider.

file = joinpath(@__DIR__, "out", "walkthrough.csv")
write_record(file; title = "the chain's tip under a white-noise ground spring", time = closed.t ./ T1,
    time_label = "t / T1", load_label = "σ", response_label = "tip: mean shift and variance",
    loads = ["σ" => fill(σ, steps + 1)],
    responses = ["reduced model: mean shift" => shift, "sampled: mean shift" => mean_shift_sampled,
        "reduced model: variance" => variance, "sampled: variance" => variance_sampled],
    period = 1.0, every = 1)
