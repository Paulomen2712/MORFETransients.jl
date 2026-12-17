# Two masses: the method on the smallest structure

!!! info "What this page covers"
    The whole method on two degrees of freedom: a model written by hand, one master pair and one kept slave, the build, one
    run, and the error against the full model. It follows the two masses of the thesis's Chapters 3 and 4
    (Example 3.1 "The two masses", Example 3.4 "The modes of the two masses", and Example 4.11 in Section 4.7 "The method end to
    end"). It reads no stored data and takes about 20 seconds (17 s on a laptop of 2019).

```@raw html
<!-- source: THESIS_LABELS.txt (ex:tm-system 3.1, ex:tm-modes 3.4, ex:tm-written-out 4.11, sec:6-method 4.7); 17 s: code_review_1214/topics/WEBSITE.md l. 11 -->
```

This page follows `examples/two_masses/walkthrough.jl`, the one tutorial that writes its structure by hand:

```
julia --project=examples examples/two_masses/walkthrough.jl
```

## The structure and its load

Two unit masses are each tied to the ground by a spring ``k_g`` and a damper ``c_g``, and to each other by a spring ``k_c`` and a
damper ``c_c``. A cubic spring ``\kappa`` acts on the first mass, and two loads act on the structure: a force ``f(t)`` on mass 1, and
a change in time of the ground spring of mass 1.

```math
\begin{aligned}
\ddot x_1 + c_g \dot x_1 + c_c(\dot x_1 - \dot x_2) + k_g x_1 + k_c(x_1 - x_2) + \kappa x_1^3 &= f(t) - k_g x_1\, s(t)\\
\ddot x_2 + c_g \dot x_2 + c_c(\dot x_2 - \dot x_1) + k_g x_2 + k_c(x_2 - x_1) &= 0
\end{aligned}
```

The second load ``s(t)`` multiplies the state: it enters through the displacement ``x_1``. The thesis's Example 3.1 has the
force alone; its Example 4.1 adds the change of the spring. The values are the thesis's:

| quantity | symbol | value |
|:--|:--|:--|
| masses | ``m`` | 1 |
| ground springs | ``k_g`` | 1 |
| coupling spring | ``k_c`` | 1 |
| ground dampers | ``c_g`` | 0.02 |
| coupling damper | ``c_c`` | 0.04 |
| cubic spring on mass 1 | ``\kappa`` | 1 |
| master pair (in phase) | ``\lambda_1`` | ``-0.01 + 0.9999\,i`` |
| slave pair (out of phase) | ``\lambda_2`` | ``-0.05 + 1.7313\,i`` |
| master period | ``T_1 = 2\pi/\mathrm{Im}\,\lambda_1`` | 6.283 |

```@raw html
<!-- source: numbers/numbers.tex \tmM, \tmKg, \tmKc, \tmCg, \tmCc, \tmKappa, \tmLamA, \tmLamB, \tmTA; Example 4.1: ch04 l. 85-91 -->
```

## The model

`model.jl` gives the package the mass, damping and stiffness matrices, the cubic spring as a function of three vectors, the loads
and the sensors (here both displacements). It builds the structure with [`SparseModelOperators`](@ref) and the two loads with
[`Load`](@ref). `Load([1.0, 0.0])` is the force on mass 1, the thesis's ``G_1 = g_1 = e_1``. `Load([0.0, 0.0]; G1 = G1)` is the
change of the spring: it has no constant part, and its part linear in the displacement is the matrix
``G_{2,\mathrm x} = -k_g e_1 e_1^\mathsf{T}`` (the keyword `G1` names this linear part, whatever the load's number). Each load has a number, its *load letter*: letter 1 is the force, letter 2 the change
of the spring.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
include(joinpath(@__DIR__, "model.jl"))
println("M = ", M, "   C = ", C, "   K = ", K)
```

`Walkthrough.jl` brings the helpers the walkthroughs share: `gate` prints a number beside the one the thesis prints (or, where the
thesis prints none, beside the value it says where it comes from), `write_record` and `draw` write a run to a CSV file and plot it,
and `load_projected` makes the comparison model of the last section below.

## The loads

`loads.jl` defines a smooth pulse for each load, both inside three periods of the first mode:

```math
\begin{aligned}
\dot B_1(t) &= \varepsilon A_1 \sin^2(\pi t/2)\,\bigl(1 + \cos 3.1t\bigr), && 0 \le t < 2,\\
\dot B_2(t) &= \varepsilon A_2 \sin^2\bigl(\pi (t - 0.5)/4\bigr)\,\bigl(0.6 + \cos 2.3t\bigr), && 0.5 < t < 4.5,
\end{aligned}
```

with ``A_1 = 0.2``, ``A_2 = 0.4``, and zero outside; ``\varepsilon`` scales both. They are the histories of the record behind
the thesis's Figure 4.10 and Example 4.11, which name the loads, not their formulas. `rates(1.0)` samples both at the ends and at the middle of every step, so it returns a matrix with ``2N + 1`` rows and
one column per load letter. This is the form every load history takes in the package.

```@raw html
<!-- source: examples/two_masses/loads.jl l. 4-6; same pulses in docs/workorders_2026-12-05_night/figs/examples/e23_two_masses.jl l. 66-69 (the run behind the figures); questions_pairA.md Q1 -->
```

```julia
include(joinpath(@__DIR__, "loads.jl"))
X = rates(1.0)
println(size(X, 1), " samples of ", size(X, 2), " loads, step ", h, ", ", N, " steps")
```

## The masters and the kept slaves

The structure has two mode pairs: the masses move in phase or out of phase, with the modes ``(1, \pm 1)/\sqrt 2``. A *master* is a
mode pair whose equation the reduced model integrates. A *slave* is a mode pair that the reduced model does not integrate: the
parametrisation gives it as a function of the masters and of the loads. Here the in-phase pair is the master and the out-of-phase
pair the slave (the thesis's Example 3.4). `model.jl` made both with [`spectral_pair`](@ref), which returns the eigenvalue
``\lambda``, the right mode ``\varphi`` and the left mode.

The force on mass 1 drives both pairs. Its component on the slave, the slave's modal load
``g_{2,1} = \psi_2^\mathsf{H} e_1`` with the left mode ``\psi_2^\mathsf{H} = \varphi_2^\mathsf{T}/(2i\,\mathrm{Im}\,\lambda_2)``, is
what a model loses when the load acts on the master only. The master's is ``g_{1,1} = -0.3536\,i``.

```@raw html
<!-- source: ch03 l. 386-398 (Example 3.4); numbers.tex \tmbA, \tmbB -->
```

```julia
println("master λ₁ = ", round(master.λ; digits = 4), ",  slave λ₂ = ", round(slave.λ; digits = 4))
g21 = slave.φ[1] / (2im * imag(slave.λ))
println("slave's modal load g₂,₁ = ", round(g21; digits = 4))
gate("imaginary part of the slave's modal load", imag(g21), -0.2042; digits = 4)
```

The gate compares ``g_{2,1}`` with the thesis's Example 3.4.

## The build

[`parametrise`](@ref) computes the reduced model: it solves the cohomological equations, one linear system on the structure's own
matrices per coefficient, and no run of the full model is needed. Three orders set its size:

- `master_order = 5`: the terms in the master alone, to degree five (the thesis's ``o``),
- `joint_order = 3`: the terms with a load, with their degree in the master plus their number of load letters at most three (the
  thesis's ``o_{\mathrm w}``),
- `max_load_letters = 2`: at most two load letters in one term.

These are the orders of the thesis's Example 4.11 figure. The slave pair goes in the list of *kept slaves*. A kept slave
answers the load through *convolutions*: integrals of the load history against the slave's own decaying oscillation. The reduced
model carries each convolution as a first-order filter, an ordinary differential equation integrated beside the master.
`parametrise` returns a [`ProductParametrisation`](@ref): its field `rates` holds the rate of each convolution.

```@raw html
<!-- source: chapters/ex_tm_kinds_n3.tex l. 17-18 -->
```

The smallest such model shows what a convolution is. The thesis's Example 4.11 writes it out under the force alone, with
``o = 3`` and ``o_{\mathrm w} = 1``: one complex reduced coordinate ``z`` and one complex convolution ``\mathcal Z``,

```math
\begin{aligned}
x &= \varphi_1 z + \bar\varphi_1 \bar z + \sum_{|\gamma| = 3} W_\gamma\, \mathbf z^\gamma
     + \varphi_2\, g_{2,1}\, \mathcal Z + \bar\varphi_2\, \bar g_{2,1}\, \bar{\mathcal Z},\\
\dot z &= \lambda_1 z + \sum_{|\gamma| = 3} R_{1,\gamma}\, \mathbf z^\gamma + g_{1,1}\, \dot B_1,\\
\dot{\mathcal Z} &= \lambda_2 \mathcal Z + \dot B_1, \qquad \mathcal Z(0) = 0 .
\end{aligned}
```

The convolution is the slave's own response to the load; without it this is the load projected. The build below has more
terms; its rates are ``\lambda_2`` or ``\bar\lambda_2`` less zero, one or two master eigenvalues (``-0.04 + 0.731i`` is
``\lambda_2 - \lambda_1``).

```@raw html
<!-- source: chapters/ex_tm_kinds_n3.tex l. 3-13; rates: printed "18 convolutions, at rates ComplexF64[... -0.04 + 0.731im ... ...]" (check_tutorials_logs/two_masses.log) -->
```

```julia
pc = parametrise(ops, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)
println(length(pc.rates), " convolutions, at rates ", round.(pc.rates; digits = 3))
```

The same build without its convolutions is the comparison model *load projected*: the load acts on the master only.

```julia
projected = load_projected(pc)
```

## One run

[`integrate_product`](@ref) integrates the master and the convolutions and evaluates the sensors at every step. It returns a named
tuple: `obs` holds the sensors (a row per sensor, a column per step end), `Z` the master coordinates.

```julia
words = integrate_product(pc, h, X).obs
without_words = integrate_product(projected, h, X).obs
```

## Against the full model

`fom(1.0, 16)` integrates the two equations above with the Runge-Kutta rule at a sixteenth of the step. The error is the norm of the
difference over the record, both displacements together, over the norm of the full model's response. The thesis prints neither
error in its text: both are points of the figure in its Example 4.11 (the error by kind of term), and the gates read them from that
figure's data.

```@raw html
<!-- thesis/figures/ch04/src/two_masses_orders_and_kinds.csv: load projected 3.614036e-01, all terms 2.098011e-03 -->
```

```julia
include(joinpath(@__DIR__, "full_model.jl"))
full = fom(1.0, 16)
error_words = relative_l2(words, full);
error_projected = relative_l2(without_words, full)
println("relative error: words ", round(error_words; sigdigits = 4),
    ", load projected ", round(error_projected; sigdigits = 4))
source = "the figure of the thesis's Example 4.11 plots"
gate("relative error of the words", error_words, 0.0021; source)
gate("relative error with the load projected", error_projected, 0.36; source)
```

The histories go to a CSV file, and the file to three plots: the loads, the responses, and each model's error in time.

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "two_masses.csv")
write_record(file; title = "two smooth pulses", time = (0:N) .* h,
    time_label = "time", load_label = "load",
    response_label = "displacement", period = T / 3,
    loads = [
        "force on mass 1" => X[1:2:end, 1], "change of the ground spring" => X[1:2:end, 2]],
    responses = [("$name: mass $i" => y[i, :] for i in 1:2
    for (name, y) in (("full model", full), ("load projected", without_words), (
        "words", words)))...])
draw(file)
```

## What it prints

```text
M = [1.0 0.0; 0.0 1.0]   C = [0.06 -0.04; -0.04 0.06]   K = [2.0 -1.0; -1.0 2.0]
3771 samples of 2 loads, step 0.01, 1885 steps
master λ₁ = -0.01 + 0.9999im,  slave λ₂ = -0.05 + 1.7313im
slave's modal load g₂,₁ = 0.0 - 0.2042im
GATE imaginary part of the slave's modal load: -0.2042093, the thesis prints -0.2042  PASS
18 convolutions, at rates …
relative error: words 0.002098, load projected 0.3614
GATE relative error of the words: 0.002098, the figure of the thesis's Example 4.11 plots 0.0021  PASS
GATE relative error with the load projected: 0.3614, the figure of the thesis's Example 4.11 plots 0.36  PASS
```

The build makes 18 convolutions. The reduced model with its convolutions is within 0.21 % of the full model, and the load projected
misses by 36 %: it loses the slave's response to the force.

```@raw html
<!-- source: printed "relative error: words 0.002098, load projected 0.3614" -->
```

![The two displacements: the full model, the load projected and the reduced model with its convolutions](../assets/two_masses_response.png)

## What the thesis shows

![Figure of the thesis's Example 4.11: the two masses' relative error as the kinds of term are added to the load projected](../assets/thesis/two_masses_orders_and_kinds.png)

The figure inside the thesis's Example 4.11 runs this record with this page's orders and adds the four kinds of term to the load
projected one after another. The relative error of the displacements falls from 0.36 (load projected)
to 0.094 with the slaves' linear response to the load, 0.013 with the master times one convolution, 0.0097 with words of several
letters, and 0.0021 with the master times such a word. All four kinds together lower it by two orders of magnitude. The first and
the last point are the two errors this page prints.

```@raw html
<!-- source: the figure prints 0.36, 0.094, 0.013, 0.0097, 0.0021 (figures/ch04/src/two_masses_orders_and_kinds.csv); "two orders": ex_tm_kinds_n3.tex l. 18-19 -->
```

![Figure 4.10 of the thesis: the two masses' invariance residual and error against the load amplitude, joint orders 1, 2 and 3](../assets/thesis/two_masses_error_by_order.png)

Figure 4.10 of the thesis scales both loads by ``\varepsilon`` from 1/32 to 1. Left: the invariance residual, which needs no
run of the full model; right: the error of the displacements over the full model's peak. Both fall as ``\varepsilon`` to the
power of the joint order (slopes 1.00, 2.00, 3.00 and 0.98, 1.99, 2.98), and each joint order still lowers the error at the
largest load, where joint order 3 reaches ``1.2 \times 10^{-3}`` of the peak (a peak measure, not this page's norm over the record).

```@raw html
<!-- source: ch04 l. 1217-1221 (caption), l. 1228; slopes printed in the figure; figures/ch04/src/two_masses_error_by_order.csv: error, joint order 3, eps 1 = 0.00118168 -->
```

On the two masses the thesis compares the reduced model with the load projected only.

## The cost

The thesis gives no time for the two masses, and the page prints none for its stages; the whole page took 17 s in the tutorial
checker's run. The build needs only the structure's matrices, one linear system per coefficient.

```@raw html
<!-- source: code_review_1214/topics/WEBSITE.md l. 11 -->
```

## To change

- **Another load history.** Any matrix with a row for every half step and a column for each load will do. For the force alone,
  twice as strong:

```jl
X2 = hcat(2 .* X[:, 1], zero(X[:, 2]))
integrate_product(pc, h, X2).obs
```

- **Another place for a load.** The build does not change with the history of a load, only with the place where it acts (the
  vector of `Load`). A load at another place needs a new `Load` and a new build.
- **Larger loads.** The parametrisation is a series about the rest position: its error grows with the response. `rates(1.5)`
  against `fom(1.5, 16)` shows by how much.
- **Other orders.** Raise `joint_order` and `max_load_letters` together for loads that multiply the state. `master_order` sets the
  accuracy of the master's free vibration (its backbone).

## Recap

- A structure written by hand is its matrices, nonlinear force, `Load` vectors and sensors in [`SparseModelOperators`](@ref).
- A load that multiplies the state is a `Load` with a matrix part (`G1`), here ``G_{2,\mathrm x} = -k_g e_1 e_1^\mathsf{T}``.
- The master pair is integrated; the kept slave enters through convolutions, filters driven by the load history.
- One build serves every history of the same loads, given as half-step samples.
- Here the convolutions take the error from 36 % (load projected) to 0.21 %, as in the thesis's Example 4.11.

## Where to next?

- [Car suspension on a rough road](car.md): the same steps on a quarter car over 50 random roads.
- [The method](../method.md): the derivation behind the build, in short.
