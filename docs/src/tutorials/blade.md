# A turbine blade under a pressure pulse

!!! info "What this page covers"
    One reduced model of a 3D solid mesh, a thin twisted blade, driven by a pressure on one face: three master pairs, six kept
    slaves and the words, against the stored full model and the load projected. It is the example of Section 6.4 of the thesis,
    "Turbine blade under pressure loads". It runs in about a minute (65 s) with the data bundle.

```@raw html
<!-- source: 65 s, check_tutorials run, code_review_1214/topics/WEBSITE.md l. 11 -->
```

This page follows `examples/blade/walkthrough.jl`. It assembles the mesh's operators, loads a stored reduced model and reads
32 MB of the data bundle. The argument `build=yes` makes the reduced model again, which takes some minutes:

```
julia --project=examples examples/blade/walkthrough.jl
```

## The structure and its load

A thin, twisted titanium blade, 1.006 m long, is clamped at its root and loaded by a pressure on one face. It does not rotate: it is
a test structure, not the model of a particular machine. The pressure bends it flapwise and also drives slaves of higher frequency.
Its 8 910 free displacements ``x`` obey

```math
M \ddot x + \alpha M \dot x + K x + f_2(x, x) + f_3(x, x, x) = g\, p(t)
```

``p(t)`` is the pressure in Pa and ``g`` the nodal forces of a unit pressure on the undeformed face (a dead
load). ``f_2`` and ``f_3`` are the quadratic and cubic internal forces of the mesh. The damping is
proportional to the mass, so every mode decays at the same rate ``\alpha/2``. Units: m, N, s.

Table 6.3 of the thesis gives the blade's data:

| quantity | value |
|:--|:--|
| material | titanium alloy, ``E`` = 104 GPa, ``\nu`` = 0.3, ``\rho`` = 4 400 kg/m³ |
| geometry | span 1.006 m, tip chord 0.278 m, mass 13.25 kg |
| first frequency | 11.6 Hz, flapwise bending (mode 1) |
| mesh | 472 quadratic prisms, 8 910 unknowns |
| damping | mass-proportional, ``C = \alpha M``, ``\alpha = 0.0726\ \mathrm{s}^{-1}``, damping ratio ``5.0\times10^{-4}`` on mode 1 |
| masters; kept slaves | modes 1, 3 and 2, by their response at the tip; six slaves, by their share of the tip's response to the load and their coupling to the masters |
| orders | master order 3, joint order 3, two load letters |
| states of the reduced model | 6 master coordinates and 420 convolutions |
| pulses (peak pressure) | one master period: 7 448 Pa and 3 724 Pa; a quarter: 14 913 Pa and 7 457 Pa; a sixteenth: 59 582 Pa |
| random histories | 300 cosines up to three times the first frequency, linear tip rms 1 % of the span |
| step | midpoint rule at ``T_1/400`` |

```@raw html
<!-- source: Table 6.3, ch06_reduction_results.tex l. 319-328; \sABlPrisms 472, \sABlDof 8 910 (numbers_story_A.tex); \sEBlAlpha 0.0726, \sEBlZeta 5.0e-4 (numbers_story_E.tex l. 361-362); \sLtBlPkFull, One, Quarter, QuarterHalf, Sixteenth (numbers_text_0212e.tex l. 100-104) -->
```

!!! note "The damping constant in the set-up files"
    The set-up's configuration file holds ten times the thesis's ``\alpha``. The build divides it by ten and uses the thesis's
    value, as the walkthrough's log says: `config Rayleigh α/10 = 0.0725864 (used 0.0725864)`.

```@raw html
<!-- source: check_tutorials_logs/blade.log, "config Rayleigh α/10 = 0.0725864 (used 0.0725864)" -->
```

![Figure 6.9 of the thesis: the blade, its clamped root, the pressure face and the root readouts](../assets/thesis/blade_mesh_sensors.png)

Figure 6.9 of the thesis: the clamped root and the pressure face. The thesis reads the tip displacement and, at the clamp, the root
shear and the root moment. This page reads the tip.

## The model

`joint_orders.jl` brings the model, the pulses and the stored records. `blade_chart_case` assembles the model with MORFEFerrite.jl,
checks it against the stored matrices and computes 28 modes. It returns a named tuple with the size `n`, the operators `ops`, the
modes `Φ` and the frequencies `ω`. Its log lines with a clock time are those checks.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "joint_orders.jl"))                              # the model, the pulses and the stored records
BLAS.set_num_threads(1)
blade = blade_chart_case(; nev = 28);
T1 = BLADE_T1
println(blade.n, " unknowns; first flapwise frequency ", round(1 / T1; digits = 1), " Hz")
```

## The load

One smooth pulse that rises and falls over one master period, ``p(t) = P_0 (1 - \cos 2\pi t/T_1)/2``, with its peak ``P_0`` chosen
so that the linear tip displacement is 4 % of the span. This is the first of the thesis's eight records. `readrec` returns its
samples at every half step (`X`), the step `h`, and the full model's stored tip displacement (`y`). The record lasts 16 master
periods.

```julia
pulse = readrec("pulse_P0_7447p8_npt400", T1)
println("peak pressure ", pulse.P0, " Pa, ", pulse.n ÷ 400,
    " master periods at ", pulse.npt, " steps per period")
```

## The masters and the kept slaves

The masters are the modes 1, 3 and 2, ordered by their response at the tip. Six slaves are kept, the modes 5, 6, 7, 8, 23 and 26:
those with the largest shares of the tip's response to the load, and those that couple to the masters. The kept slaves are the
slaves whose convolutions the reduced model keeps; the other slaves get none.

Why three pairs (Section 6.4.2 of the thesis): with one pair the words' error grows after the pulse; three pairs contain most of
the pressure's response, and the words add what the slaves do. A fourth master raises the error ninefold.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 340-344 (Section 6.4.2) -->
```

```julia
masters = [1, 3, 2];
kept = [j for j in BLADE_KERNEL if !(j in masters)]
println(
    "masters ", masters, ", kept slaves ", kept, "; their frequencies over the first: ",
    round.(blade.ω[kept] ./ blade.ω[1]; digits = 1))
```

## The build

Master order three, joint order three, at most two load letters. The stored build was made with the call in the first branch below:
a [`spectral_pair`](@ref) for each mode, then [`parametrise`](@ref). `load_projected` returns the same build without its
convolutions: the model the thesis calls the load projected.

```julia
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
```

## One run, and the stored full model

The full model's run at the same step is stored: the implicit midpoint rule over the same record. `full_model.jl` makes such runs.
The sensor of the build is the tip's displacement; the error is the rms relative error of the tip over the whole record.

```julia
words = integrate_product(pc, pulse.h, pulse.X).obs[1, :]
without_words = integrate_product(projected, pulse.h, pulse.X).obs[1, :]
println("largest tip displacement: full model ",
    round(1000 * maximum(abs, pulse.y); digits = 2), " mm, words ",
    round(1000 * maximum(abs, words); digits = 2), " mm")
println("relative error with the load projected: ", round(relative_l2(without_words, pulse.y); sigdigits = 3))
gate("relative error of the words with three master pairs", relative_l2(words, pulse.y), 1.7e-3)
```

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "blade.csv")
write_record(file; title = "one-period pressure pulse", time = (0:pulse.n) .* pulse.h,
    load_label = "pressure (Pa)", response_label = "displacement (mm)",
    period = T1, zoom = (0.0, 3T1), loads = ["pressure" => pulse.X[1:2:end]],
    responses = [("$name: tip" => 1000 .* y
    for (name, y) in (("full model", pulse.y), ("load projected", without_words), (
        "words", words)))...])
draw(file)
```

## What it prints

```text
8910 unknowns; first flapwise frequency 11.6 Hz
peak pressure 7447.8 Pa, 16 master periods at 400 steps per period
masters [1, 3, 2], kept slaves [5, 6, 7, 8, 23, 26]; their frequencies over the first: [16.5, 23.3, 27.4, 35.1, 119.8, 127.5]
6 master coordinates and 420 convolutions, for 8910 unknowns
largest tip displacement: full model 41.36 mm, words 41.29 mm
relative error with the load projected: 0.0103
GATE relative error of the words with three master pairs: 0.0016825, the thesis prints 0.0017  PASS
```

The words' error is the 0.0017 printed in Section 6.4.2 of the thesis; the load projected, the same masters without the
convolutions, is six times higher at 0.0103.

```@raw html
<!-- source: \sEBladePFullWThree = 1.7e-3 (numbers_story_E.tex l. 244); blade.log "relative error with the load projected: 0.0103" -->
```

With `build=yes` the new build may differ from the stored one in its last digits; the gate compares two digits.


![The tip's displacement: the full model, the load projected and the reduced model](../assets/blade_response.png)

## To change

- **Any pressure history.** Its values at every half step in place of `pulse.X`, with the same build. `loads.jl` has the pulses of
  other widths and random histories as sums of sines.
- **Long records.** Every mode decays at the same rate here, so some convolutions do not decay and grow slowly: the model is
  for records short against 318 master periods.
- **Other masters.** Change `masters` and run with `build=yes`. The kept slaves are the others of `BLADE_KERNEL`. The
  [how-to on choosing](../howto/choosing.md) explains the choice.

## What the thesis shows

![Figure 6.10 of the thesis: the tip under the one-period pulse](../assets/thesis/blade_pulse_history.png)

Figure 6.10 of the thesis: this page's run, with each model's error per master period. Against the full model at the same step
the words with three pairs are at ``1.7\times10^{-3}``, with one pair at
``5.3\times10^{-3}``, and with four pairs at ``1.6\times10^{-2}``. Static condensation is at ``2.8\times10^{-2}`` on four pairs and
0.1 on eight; plain Galerkin misses the tip entirely, at an error of 1.

```@raw html
<!-- source: \sEBladePFullWOne, WThree, WFour, ScFour, ScEight, Gal (numbers_story_E.tex l. 242-248) -->
```

Adding the kinds of term one at a time: load only with one letter leaves the tip at the load projected's error; masters and load
with one letter lower it sixfold; a second load letter adds nothing. The root shear's error falls threefold, through load only
with one letter.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 353-355 -->
```

![Figure 6.11 of the thesis: the error of each model on the eight records at three master pairs](../assets/thesis/blade_error_per_record.png)

Figure 6.11 of the thesis: the tip's error on the eight records against an extrapolated reference, whose own error is shaded. The
words lie below static condensation on four and eight pairs on all eight, and below the load projected by more than the reference's
error on five, level on three. On the shortest pulse every model stays at several per cent, the words the lowest; doubling the kept
slaves does not change it.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 359-366 (Section 6.4.3) -->
```

![Figure 6.12 of the thesis: the error under turbulence-shaped pressure](../assets/thesis/blade_reference_runs.png)

Figure 6.12 of the thesis: the same build under turbulence-shaped pressure. At small levels every model but plain Galerkin follows
the tip to the reference's own error, and only the root shear separates them: there the words are below every other model on all
sixteen reference runs. At a linear tip rms of 2 and 4 % of the span (the figure) the words are below static condensation on eight
pairs in every readout, and their median tip error is four times below the load projected's at 2 %, one and a half times at 4 %.
The full model made linear is off by up to about 0.4.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 379-392 (Section 6.4.4) -->
```

![Figure 6.13 of the thesis: the tip under a measured wind](../assets/thesis/blade_measured_wind.png)

Figure 6.13 of the thesis: the dynamic pressure of a wind measured on a meteorological mast, scaled to a linear tip rms of 2 % of the
span. The words and the load projected have the same tip error, a few times the reference's own; static condensation on eight
pairs lies an order of magnitude above them.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 394-397 -->
```

## The cost

![Figure 6.22 of the thesis: error against online cost, by family](../assets/thesis/error_against_online_cost_by_family.png)

Figure 6.22 of the thesis, middle panel: the tip's error on the one-period pulse against the online time per master period, each
family numbered by its pairs or by its joint order. Among the reduced models the words cost the most; against the full model at the
reference's step they are faster on the meshes by two to three orders of magnitude.

```@raw html
<!-- source: thesis/chapters/ch06_reduction_results.tex l. 557-559 (Section 6.6.2) and Figure 6.22 (fig:E-cost) -->
```

On the checker's machine the whole walkthrough took 65 s. Its log times two parts: assembling and checking the mesh's model, 12.6 s,
and the 28 modes, 1.5 s. The stored full-model run is read, not repeated: `full_model.jl` makes one.

```@raw html
<!-- source: blade.log "setup 12.6 s", "eigen-solve 28 modes in 1.5 s" -->
```

## Recap

- The blade is a 3D solid mesh of 8 910 unknowns under a dead pressure load; the reduced model has 6 master coordinates and 420
  convolutions.
- The masters are the modes 1, 3 and 2, the three with the largest response at the tip; six kept slaves carry the response of the
  higher modes that the pressure drives.
- On the one-period pulse the words are at ``1.7\times10^{-3}`` against the full model, six times below the load projected; a
  fourth master pair makes it worse, not better.
- Under mass-proportional damping some convolutions grow slowly: the model is for records short against that growth.
- In the thesis the words gain most in the root shear, where the slaves' response counts.

## Where to next?

- [A shallow arch under a short pulse](arch.md): the same build under shorter pulses and white noise, where the damping law decides
  whether the convolutions decay.
- [A television tower under an earthquake](tower.md): a mesh driven at its base by a ground motion.
