# Car suspension on a rough road

!!! info "What this page covers"
    A quarter car on 50 random rough roads: a road that enters through a nonlinear tyre as four load letters, one build for
    every road, and a score in frequency. It follows Section 6.2 of the thesis, "Car suspension on a rough road", and takes
    about 2.5 minutes for the 50 roads (152 s on a laptop of 2019).

```@raw html
<!-- source: THESIS_LABELS.txt (sec:E-car 6.2); 152 s: code_review_1214/topics/WEBSITE.md l. 11 -->
```

This page follows `examples/car/walkthrough.jl`. `roads=5` on the command line gives a quicker look:

```
julia --project=examples examples/car/walkthrough.jl roads=5
```

## The structure and its load

A quarter car: the body ``m_s`` rides on the suspension above the wheel ``m_u``, and the wheel rides on the tyre over a rough road
of elevation ``r(t)``. Both springs have a cubic term:

```math
\begin{aligned}
m_s \ddot x_s + c_s(\dot x_s - \dot x_u) + k_s(x_s - x_u) + \kappa_1 (x_s - x_u)^3 &= 0\\
m_u \ddot x_u - c_s(\dot x_s - \dot x_u) - k_s(x_s - x_u) - \kappa_1 (x_s - x_u)^3
  + c_u(\dot x_u - \dot r) + k_u(x_u - r) + \kappa_2 (x_u - r)^3 &= 0
\end{aligned}
```

The values are those of Xu et al. (2025). The road drives the wheel only, through the tyre. The *road level* multiplies the
road's elevation and its rate. The thesis's Table 6.1:

| quantity | | value |
|:--|:--|:--|
| masses | body, wheel | 229 kg, 31 kg |
| frequencies; damping ratios | body mode, wheel mode | 1.24, 8.39 Hz; 0.020, 0.075 |
| springs | suspension, tyre; their cubic terms | 60, 20 kN/m; 250, 30 kN/m³ |
| dampers | suspension, tyre | 120 N s/m each |
| masters, kept slaves | body mode; wheel mode, the only slave | ``o = 7``, ``o_{\mathrm w} = 5``, up to five load letters |
| roads | cosines up to 400 rad/s, the road spectrum of Xu et al. (2025), 30 m/s | 50 per level of 60 s |
| unknowns; states | of the full model; of the reduced model, masters and convolutions | 2; 2 and 62, three letters |
| reference | fourth-order Runge-Kutta | step 0.916 ms |

```@raw html
<!-- source: thesis Table 6.1 (tab:E-car-setup), ch06 l. 99-106; road level: ch06 l. 88-89 -->
```

![Figure 6.1 of the thesis, right panel: the full model of the car on one road at level 1.5](../assets/thesis/car_one_road.png)

The right panel of the thesis's Figure 6.1: the full model on one road at level 1.5. (Its left panel, a sketch of the car, is
a LaTeX drawing, not reproduced here.)

With two degrees of freedom there is no static condensation or plain Galerkin. The thesis compares the words with the load
projected, the leading-order model of Xu et al. (2025), and with that model plus the first term of the anchor trajectory of
Haller and Kaundinya (2024), the wheel's linear response to the road.

```@raw html
<!-- source: ch06 l. 70-71, l. 91, l. 119 (Figure 6.1 caption) -->
```

## The model

`model.jl` writes the two equations as the package's operators with `car_operators()`, a [`SparseModelOperators`](@ref).

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
include(joinpath(@__DIR__, "model.jl"))
ops = car_operators()
println("body ", ms, " kg, wheel ", mu, " kg; springs ", ks, " and ",
    ku, " N/m; their cubic terms ", k1, " and ", k2, " N/m³")
```

## The load

Expanding the tyre force ``\kappa_2 (x_u - r)^3`` shows that the road enters the wheel's equation in four ways. Each becomes one
load letter, built by `road_letters()` in `model.jl`:

| letter | history | acts as | `Load` |
|:--|:--|:--|:--|
| 1 | ``r`` | the force ``k_u r`` and the term ``3\kappa_2 x_u^2 r`` | `Load(ku .* eu; G2 = …)` |
| 2 | ``\dot r`` | the force ``c_u \dot r`` | `Load(cu .* eu)` |
| 3 | ``r^2`` | the term ``-3\kappa_2 x_u r^2``, a load that multiplies the state | `Load(zeros(2); G1 = …)` |
| 4 | ``r^3`` | the force ``\kappa_2 r^3`` | `Load(k2 .* eu)` |

The thesis writes the same right-hand side with the elevation as its one load, ``\dot B_1 = r``; the package gives each of the
four terms its own letter, all four from the one history ``r``. In a `Load`, `G1` is the part linear in the displacement and `G2`
the part quadratic in it.

```@raw html
<!-- source: ch06 l. 75-85; questions_pairA.md Q2 -->
```

`road_load` in `loads.jl` computes the four histories from ``r`` and ``\dot r``. A road is a sum of 3 819 cosines up to 400 rad/s,
with the road spectrum of Xu et al. at 30 m/s and random phases, 60 s long. Its level scales its elevation. The 50 sets of phases are
drawn with the seed of the thesis's roads; the module `Levels` holds the generator, the seed of each level (`seed_of`) and the
periodogram of the band power below.

```julia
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
```

`road` returns ``r`` and ``\dot r`` at the ends and the middle of every step, ``2 \cdot 2^{16} + 1`` values each; the step is the
0.916 ms of Table 6.1.

```@raw html
<!-- source: Table 6.1, ch06 l. 106 -->
```

## The master and the kept slave

The body mode is the master. The wheel mode is the kept slave: the road drives it directly. `car_pairs` returns both as spectral
pairs ([`spectral_pair`](@ref)).

```julia
body, wheel = car_pairs(ops)
println("master: body mode at ", round(imag(body.λ) / 2π; digits = 2),
    " Hz; kept slave: wheel mode at ", round(imag(wheel.λ) / 2π; digits = 2), " Hz")
```

The page prints the damped frequency ``\mathrm{Im}\,\lambda/2\pi`` (8.37 Hz for the wheel); Table 6.1 gives ``|\lambda|/2\pi``
(8.39 Hz), the two differing by the wheel's damping ratio of 0.075.

```@raw html
<!-- source: printed "wheel mode at 8.37 Hz"; Table 6.1, ch06 l. 100; code_review_1214/topics/EXAMPLES.md l. 88 -->
```

## The build

The master alone to order seven, the terms with a load to joint order five (degree in the master plus number of load letters), and
at most three load letters in one term: the thesis's ``o = 7``, ``o_{\mathrm w} = 5`` and three letters. The comparison model
*load projected* is the same build without its convolutions.

```julia
seconds = @elapsed pc = parametrise(
    ops, body, [wheel]; master_order = 7, joint_order = 5, max_load_letters = 3)
projected = load_projected(pc)
println("built in ", round(seconds; digits = 1), " s: ", length(pc.rates), " convolutions")
```

The build makes 62 convolutions, the count of Table 6.1 for three letters.

## One run, and the full model

The full model is the car's two equations, integrated by the Runge-Kutta rule at the same step (`car` in `full_model.jl`).
[`integrate_product`](@ref) returns the sensors in `obs`: row 1 the body, row 2 the wheel.

```julia
include(joinpath(@__DIR__, "full_model.jl"))
X = road_load(r, rdot)
full = car(r, rdot, steps)
words = integrate_product(pc, h, X).obs
without_words = integrate_product(projected, h, X).obs
println("road 1, relative error of the wheel's displacement: words ",
    round(relative_l2(words[2, :], full[2, :]); sigdigits = 3),
    ", load projected ", round(relative_l2(without_words[2, :], full[2, :]); sigdigits = 3))
```

On road 1 the wheel's relative error is 0.00776 for the words and 0.132 for the load projected. The record goes to a CSV file
and three plots.

```@raw html
<!-- source: printed "road 1, ... words 0.00776, load projected 0.132" -->
```

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "car.csv")
write_record(file; title = "one road at level 5", time = (0:steps) .* h,
    load_label = "road elevation (m)", response_label = "displacement (m)",
    period = 2π / imag(body.λ), zoom = (30.0, 32.0), every = 8, loads = ["road under the wheel" =>
        r[1:2:end]],
    responses = [("$name: $what" => y[i, :] for (i, what) in ((2, "wheel"), (1, "body"))
    for (name, y) in (("full model", full), ("load projected", without_words), (
        "words", words)))...])
draw(file)
```

## The power in the wheel mode's band

Only a model that keeps the slave's own answer to the road keeps the wheel mode's band. The gate is the power of the wheel's
displacement between 6.5 and 10.5 Hz, summed over the roads, as a ratio to the full model's. The thesis prints no such ratio: it
says that across the band the words stay within a few per cent of the full model's power spectral density (Section 6.2.2, Figure
6.2). The gate compares with the release's own run of this page over 50 roads. One build serves all 50 roads.

```julia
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
println("over ", number_of_roads, " roads, power in the band over the full car's: words ",
    round(total[2] / total[1]; digits = 4),
    ", load projected ", round(total[3] / total[1]; sigdigits = 3))
number_of_roads == 50 ?
gate("power of the words in the wheel mode's band", total[2] / total[1], 1.004; digits = 4,
    source = "the release's run of this walkthrough has") :
println("the gate needs the 50 roads of the thesis")
```

## What it prints

```text
body 229.0 kg, wheel 31.0 kg; springs 60000.0 and 20000.0 N/m; their cubic terms 250000.0 and 30000.0 N/m³
road 1 at level 5.0: largest elevation 13.9 cm
master: body mode at 1.24 Hz; kept slave: wheel mode at 8.37 Hz
built in … s: 62 convolutions
road 1, relative error of the wheel's displacement: words 0.00776, load projected 0.132
over 50 roads, power in the band over the full car's: words 1.0041, load projected 0.000514
GATE power of the words in the wheel mode's band: 1.004062, the release's run of this walkthrough has 1.004  PASS
```

The load projected keeps 0.05 % of the power in the wheel's band: it has no wheel mode. The reduced model with its convolutions
keeps it to 0.4 %.

```@raw html
<!-- source: printed "words 1.0041, load projected 0.000514" -->
```

![The wheel and the body on road 1: the full model, the load projected and the reduced model](../assets/car_response.png)

## What the thesis shows

![Figure 6.2 of the thesis: PSD of the wheel travel at road level 5 and at four road levels](../assets/thesis/car_wheel_travel_psd_grid.png)

Figure 6.2 of the thesis: the wheel travel's power spectral density, mean over 50 roads. At level 5 (left) the load projected
lies orders of magnitude below the full model in the wheel mode's band; the words stay within a few per cent, and the model with
the anchor trajectory leaves it by several times as much. On the right, the words with three letters follow the full model at
levels 1.5 and 5; at level 8 their band power is a fifth too large, at level 10 an order of magnitude.

```@raw html
<!-- source: ch06 l. 124-128, l. 133, l. 157-158 -->
```

![Figure 6.3 of the thesis: error of the wheel travel against the road level, by number of load letters](../assets/thesis/car_error_by_letters_package.png)

Figure 6.3 of the thesis splits the words by their number of load letters. At level 1.5 one letter lowers the error of the
wheel travel about eighty times, nearly all through the slave's linear response to the road; the second letter lowers it several
times more, the third by more than an order of magnitude. With three letters the error reaches the full model's step error at
level 0.5. The medians grow with the level at slopes 2.0, 2.5, 5.2, 6.0 and 6.1 for one to five letters. At level 8 the words'
median error is 0.023, at level 10 about a tenth, and at level 20 the words with three letters grow without bound on most roads.

```@raw html
<!-- source: ch06 l. 147-158; slopes: legend of Figure 6.3 -->
```

In the thesis's Figure 6.20 (error by kind of term), masters and load with several letters lower the car's error by three
further orders.

```@raw html
<!-- source: ch06 l. 527; fig:E-kinds-levels = 6.20 -->
```

## The cost

The build took 15.9 s in that run, and the whole page, with the full model and two reduced models on each of
50 roads, 152 s. The thesis's online-cost comparison (Section 6.6.2) covers the tower, the blade and the arch, not the car.

```@raw html
<!-- source: printed "built in 15.9 s: 62 convolutions" (check_tutorials_logs/car.log); WEBSITE.md l. 11; ch06 l. 568 -->
```

## To change

- **Another road.** Change `level`, or give `road` other phases. Any ``r`` and ``\dot r`` at the ends and the middle of every step
  go through `road_load` into `integrate_product`, with no new build.
- **The range.** The thesis (Section 6.2.3): the reduced model follows the full car up to road level 5. At level 8 its power in
  the wheel's band is a fifth too large, and at level 10 an order of magnitude too large: the series has left its range. This page
  with `level = 8.0` prints 1.21 for that power, with `level = 10.0` 12.0.
- **Fewer roads.** `roads=5` on the command line. The gate needs the 50 roads of the thesis.

```@raw html
<!-- source: ch06 l. 157-158; printed "words 1.2126", "words 12.0098" in candidate_1214_notes/checks/car_level_8.0.log, car_level_10.0.log -->
```

## Recap

- One road enters a nonlinear tyre in four ways: four load letters, with `G1` and `G2` for the terms that multiply the state.
- The body mode is the master; the wheel mode, which the road drives, the kept slave.
- One build (62 convolutions) serves all 50 roads; each road is only a new history.
- In the wheel mode's band the words keep the full model's power to 0.4 % at level 5; the load projected keeps 0.05 %.
- The series has a range: the thesis finds it up to road level 5.

## Where to next?

- [Television tower](tower.md): a finite-element mesh under an earthquake, with static condensation and plain Galerkin to compare.
- [Two masses](two_masses.md): the same steps on the smallest structure, written by hand.
