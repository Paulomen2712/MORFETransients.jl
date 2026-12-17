# Mean and variance of a chain under a random load

!!! info "What this page covers"
    A load that is white noise, the derivative of a Brownian driver, on a chain whose load multiplies the state. The mean and the
    variance of the response come from the words in closed form, with no sampled path ([`word_moments`](@ref MORFETransients.ResponseStatistics.word_moments)); then sampled
    paths of the reduced model ([`BrownianSampler`](@ref), [`integrate_product_noise`](@ref)) check them. It is the thesis's
    Example D.1, in Appendix D.6 "Moments without sampling". It reads no stored data and runs in about a minute once compiled.

```@raw html
<!-- source: THESIS_LABELS.txt: ex:chain-moments = Example D.1, app:E-chain-moments = D.6; run time: this walkthrough's run on the laptop (see the log of the gate) -->
```

This page follows `examples/chains/walkthrough.jl`:

```
julia --project=examples examples/chains/walkthrough.jl
```

The other tutorials drive their structures with loads that are given paths: pulses, a road, an earthquake record, impacts. The
thesis's title names stochastic excitations, and this page is the one where the load is random. A random load has no single path
to compare against; what a user wants from it are statistics, here the mean and the variance of a readout against time. The
words give both without drawing a path, because the expected values of the convolutions under a Brownian driver are known in closed
form. That is the point of Appendix D.6.

## The structure and its load

Six masses in a line, each on a ground spring ``k_g``, coupled by springs ``k_c``, with Rayleigh damping
``C = \alpha M + \beta K``. Mass 1 carries a quadratic spring ``\kappa_2 x_1^2`` and a cubic spring ``\kappa_3 x_1^3``. The
stiffness is scaled so that the fastest mode has the circular frequency ``4\pi/10``; the time unit is free.

| quantity | value |
|:--|:--|
| masses ``m_1 \dots m_6`` | 1.0, 1.1, 0.9, 1.2, 1.0, 0.8 |
| ground and coupling springs ``k_g``, ``k_c`` (before the scaling) | 4, 18 |
| Rayleigh damping ``\alpha``, ``\beta`` (before the scaling) | 0.04, 0.002 |
| quadratic and cubic springs on mass 1 ``\kappa_2``, ``\kappa_3`` (before the scaling) | 8, 0.35 |
| fastest mode after the scaling | ``4\pi/10`` |
| strength of the load on the ground spring of mass 1 | ``\varepsilon = 0.3`` |
| start | ``x_1(0) = 0.2`` on the master pair, at rest otherwise |
| length of the run | five master periods |

```@raw html
<!-- masses, ε = 0.3, x1(0) = 0.2, five master periods: appD_mathematical_supplements.tex, Example D.1 (ex:chain-moments) and its caption; kg, kc, α, β, κ2, κ3 and the scaling: test/ResponseStatistics/test_word_moments.jl of the package, which reproduces the figure's closed form -->
```

The load modulates the ground spring of mass 1:

```math
M\ddot x + C\dot x + Kx + f_2(x, x) + f_3(x, x, x) = -\varepsilon K_p\, x\,\dot B(t)\,\sigma ,
```

where ``K_p`` holds only the ground spring of mass 1 and ``\dot B`` is white noise of intensity ``\sigma``, read in the Stratonovich
sense. The load has **no constant load vector**: it is zero when the chain is at rest. So the words of one load letter carry the
chain's own motion, and a chain at rest stays at rest whatever the noise. This is the kind of load the thesis calls a load that
multiplies the state, under the driver the thesis calls Brownian.

The intensity is set by the thesis: ``\sigma`` is three times the value at which ``\varepsilon\sigma\sqrt{T} = 0.3`` over a third
of the period ``T`` of the fastest mode, a strong load.

```@raw html
<!-- σ: caption of Example D.1 ('σ three times the value at which εσ√T = 0.3 over a third of a master period'); the code takes T = 2π/ω_max / 3 as the third of the fastest mode's period, as test_word_moments.jl does -->
```

## The chain

The walkthrough brings the helpers the walkthroughs share (`Walkthrough.jl`: `gate` prints a number beside the one it is
checked against) and the package; it names the sampler, the online run under a Brownian load and `word_moments` from the
submodules that hold them:

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
using MORFETransients, LinearAlgebra, SparseArrays, Random, Statistics, Printf
using MORFETransients.OnlineIntegration: BrownianSampler, integrate_product_noise
using MORFETransients.ResponseStatistics: word_moments
```

It then writes the matrices by hand, as the two masses' page does, and scales them:

```julia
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
```

## The closed form from the words

[`word_moments`](@ref MORFETransients.ResponseStatistics.word_moments) takes the model in first-order form, the state ``x`` being the displacements and the velocities:

```math
\mathrm dx = \bigl(Ax + \tfrac12 H[x, x] + \tfrac16 T[x, x, x]\bigr)\,\mathrm dt + (g + Gx)\circ\sigma\,\mathrm dB ,
```

here with ``g = 0``. It expands the response in the strength of the driver around the path without noise,
``x = x^0 + \sigma x^1 + \sigma^2 x^2 + \sigma^3 x^3 + \dots``, where ``x^k`` is the part carried by the words of ``k`` load
letters. The moments of these parts obey ordinary differential equations in time: the covariance of the words of one letter, the
mean of the words of two, and the cross moments that the variance needs at fourth order. One run of a Runge–Kutta scheme
integrates them. The mean shifts away from the path without noise at second order in ``\sigma``; the variance has a second-order
term (one letter) and fourth-order terms (two and three letters).

```julia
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
println(@sprintf("tip at 5 T1, from the words: mean shift %.4g, variance %.4g (one letter %.4g, two and three letters %.4g)",
    shift[end], variance[end], closed.variance_one_letter[1, end],
    closed.variance_two_letters[1, end] + closed.variance_three_letters[1, end]))


source = "the figure of the thesis's Example D.1 plots"
gate("mean shift of the tip at 5 T1", shift[end], -3.1e-4; source)
gate("variance of the tip at 5 T1", variance[end], 3.26e-4; digits = 3, source)
```

It prints:

```text
master period T1 = 20.8988, fastest mode 1.257 rad per unit time, σ = 1.09545, 1300 steps over 5 T1
start on the master pair: x1(0) = 0.2
tip at 5 T1, from the words: mean shift -0.0003094, variance 0.0003264 (one letter 0.000318, two and three letters 8.429e-06)
GATE mean shift of the tip at 5 T1: -0.00030941, the figure of the thesis's Example D.1 plots -0.00031  PASS
GATE variance of the tip at 5 T1: 0.000326429, the figure of the thesis's Example D.1 plots 0.000326  PASS
```
```@raw html
<!-- the lines printed by the walkthrough's run (candidate_1214_notes/checks/chain_walk*.log) -->
```

Both gates compare with the end of the curves of the thesis's figure in Example D.1: a mean shift of the tip of
``-3.1\times10^{-4}`` and a variance of ``3.26\times10^{-4}`` at five master periods. The one-letter part of the variance is almost
all of it at five master periods; the words of two and three letters add the fourth-order part.

```@raw html
<!-- thesis/figures/appD/src/chain_moments.csv, last row (t/T_m = 5): mean_shift_cf_e3 -0.30941231, var_cf_total_e4 3.2642875; one-letter and two/three-letter parts: the walkthrough's printed line -->
```

![The thesis's Example D.1: mean shift and variance of the chain's tip](../assets/thesis/chain_moments.png)

The figure of the thesis's Example D.1. Left: the shift of the mean of the tip against time, in master periods. Right: its variance,
from the words of one load letter (dashed) and of up to three (solid). Grey: two standard errors of 10 000 sampled paths of the
full chain. The closed form stays inside the band of the mean at every time, and inside that of the variance at 94 % of the times.

```@raw html
<!-- Example D.1's text: '10 000 sampled paths of the full chain', 'inside two standard errors at every time', 'the variance at 94 % of the times' -->
```

## Sampled paths of the reduced model

The same chain is then a model of the package: the quadratic and cubic springs as force terms, the load as a [`Load`](@ref) whose
constant vector is zero and whose part linear in the displacement is ``-\varepsilon K_p``. The masters are the lowest pair and
the five other pairs are kept slaves, with master order, joint order and number of load letters three, as the closed form's words.

```julia
f2(u, v) = (y = zeros(ComplexF64, n); y[1] = κ2 * u[1] * v[1]; y)
f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = κ3 * u[1] * v[1] * w[1]; y)
ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
    load = [Load(zeros(n); G1 = -ε .* Kp)], sensors = reshape([zeros(n - 1); 1.0], n, 1))
modes = eigen(Symmetric(K), Symmetric(M)).vectors
master = spectral_pair(ops, modes[:, 1])
kernel = [spectral_pair(ops, modes[:, j]) for j in 2:n]
chart = parametrise(ops, master, kernel; master_order = 3, joint_order = 3, max_load_letters = 3)
println("the reduced model: ", length(chart.rates), " convolutions, ", size(chart.exponents, 1), " master monomials")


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
```

A path of a Brownian driver is rough, and the product chart's convolutions of one letter are stepped exactly over each step: their
increments over a step are Gaussian, jointly with the driver's own increment, and [`BrownianSampler`](@ref) factorises that joint
law once for the step ``h``. [`integrate_product_noise`](@ref) then draws one path at a time from a seeded generator. The run
without the load, from the same start, gives the path from which the sampled mean shift is measured.

```text
the reduced model: 70 convolutions, 10 master monomials
… paths of the reduced model in … s
```

## The two compared

```julia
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
println(@sprintf("largest variance: words %.4g, sampled %.4g", maximum(variance), maximum(variance_sampled)))


file = joinpath(@__DIR__, "out", "walkthrough.csv")
write_record(file; title = "the chain's tip under a white-noise ground spring", time = closed.t ./ T1,
    time_label = "t / T1", load_label = "σ", response_label = "tip: mean shift and variance",
    loads = ["σ" => fill(σ, steps + 1)],
    responses = ["words: mean shift" => shift, "sampled: mean shift" => mean_shift_sampled,
        "words: variance" => variance, "sampled: variance" => variance_sampled],
    period = 1.0, every = 1)
```

It prints (the sampled values depend on the generator; they are the same on every run of one machine):

```text
tip at 5 T1, sampled: mean shift -0.0005613 ± 0.0012, variance 0.0003362 ± 3e-05
times from 0.5 T1 on with the closed form inside two standard errors: mean 100 %, variance 81 %
largest variance: words 0.0005798, sampled 0.0005906
```

The mean shift is a second-order effect, of the size of the variance itself, so with a thousand paths the standard error of the
sampled mean is larger than the shift: the closed form is inside its band at every time, and the sample cannot measure the shift
at all. This is where the closed form earns most. The variance is inside two standard errors
at fewer times than in the thesis's comparison: the sample here is of the reduced model, not of the full chain, and it has a
tenth of the thesis's paths.

```@raw html
<!-- the printed lines above (this walkthrough's run) -->
```

## The cost

The closed form is one integration of the moment equations over the 1 300 steps of the run, with no path drawn. The sampled
comparison is the bulk of the run, a thousand paths of the reduced model, and its time is printed above. The standard error of a
sampled mean falls only as one over the square root of the number of paths.

```@raw html
<!-- 1 300 steps: the walkthrough's printed line -->
```

## Recap

You have driven a nonlinear chain with a random load that multiplies the state, computed the mean and the variance of its tip from
the words without a sampled path, and checked them against sampled paths of the reduced model drawn with the exact one-step law of
the convolutions. The two gates compare the closed form with what the thesis's Example D.1 plots.

## Where to next?

- [The method](../method.md), section 4: loads as letters and words, and why a Brownian driver needs the Stratonovich reading.
- [Statistics of the response](../reference/statistics.md): `word_moments` and the other statistics without sampling.
