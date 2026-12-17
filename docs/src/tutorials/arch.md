# A shallow arch under a short pulse


!!! info "What this page covers"
    A finite element model of a clamped shallow arch, assembled and reduced inside the script, then struck at its crown by a short
    pulse: three master pairs and six kept slaves follow the full model, and the load projected does not. Thesis: Section 6.5,
    "Shallow arch under short pulses". Run time: about two and a quarter minutes with the data bundle (135 s on a laptop of 2019).

This page follows `examples/arch/walkthrough.jl`, which assembles a finite element model and builds in the script, as the
[clamped beam](clamped_beam.md)'s does. It reads 31 MB of the data bundle (the stored matrices and the full model's run):

```
julia --project=examples examples/arch/walkthrough.jl
```

## The structure and the load

A shallow arch, 1 000 mm long and 10 mm thick with a rise of 30 mm, is clamped at both ends and meshed with 120 hexahedra of 27
nodes (Figure 6.14 of the thesis). Its 4 977 free displacements ``x`` obey

```math
M \ddot x + C \dot x + K x + f_2(x, x) + f_3(x, x, x) = b\, p(t)
```

The quadratic and cubic forces ``f_2`` and ``f_3`` are those of a Saint Venant-Kirchhoff material. ``b`` is a unit force at the
crown and ``p(t)`` its history, a half sine a tenth of a master period long. Units: mm, N, ms.

Pushed at its crown, the arch softens: its first symmetric pair's frequency falls by about 4 % at ``0.6\,h``. Its slaves keep the
memory of the pulse in convolutions, and whether these decay depends on the damping law.

```@raw html
<!-- source: thesis ch06 l. 409-410 (about 4 % at 0.6 h); Table 6.4 (tab:E-arch-setup, ch06 l. 427-442) for the table below; material values from Table 6.2 (ch06 l. 188); \sAArDof = 4 977 (numbers_story_A.tex); \sEArAlphaS = 35.6 (numbers_story_E_n28.tex) -->
```

![Figure 6.14 of the thesis: the clamped shallow arch, the pulse at the crown and the antisymmetric load](../assets/thesis/arch_setup.png)

Figure 6.14 of the thesis: the pulse at the crown (red), where the displacement is read, and the antisymmetric load (blue).

| quantity (Table 6.4 of the thesis) | value |
|:--|:--|
| span; thickness ``h``; width; rise | 1 000 mm; 10 mm; 24 mm; ``3h`` |
| material | the tower's: ``E`` = 160 GPa, ``\nu`` = 0.22, ``\rho`` = 2 320 kg/m³ |
| mesh | 27-node hexahedra, 4 977 unknowns |
| frequencies | mode 1, antisymmetric, 202 Hz; mode 3, the first symmetric and a master, 283 Hz |
| Rayleigh damping | ratio 0.010 on mode 3, mode 4 decaying three times faster: ``\alpha = -7.27\ \mathrm{s^{-1}}``, ``\beta = 1.35\times10^{-5}\ \mathrm{s}`` |
| mass-proportional damping | ``\alpha = 35.6\ \mathrm{s^{-1}}``, ratio 0.01 |
| masters; kept slaves | modes 3, 4, 8; the six others of the lowest 30 that the load drives |
| orders | master order 3, joint order 3; ratio (4.26) 3.5 under Rayleigh damping |
| states | 6 and 420 in the reduced model: masters and convolutions |
| records | half-sine pulses of width ``T_m/10`` at ``0.5\,T_m``, of 0.2, 0.4 and 0.8 ``h`` of linear crown peak (impulses 0.55 to 2.2 N s), ten master periods; twenty white-noise paths, thirty periods |
| step | midpoint rule, ``T_m/400``; reference ``T_m/1600``, and ``T_m/3200`` under mass-proportional damping |

The Rayleigh law replaced mass-proportional damping, under which words with one master fail the decay condition below. Its
negative mass coefficient still damps every mode: the least is mode 1 at a ratio of 0.0057, and the kept slaves lie at 0.089 to
0.38, against at most 0.0014 under mass-proportional damping.

```@raw html
<!-- source: thesis ch06 l. 421-423 (0.0057; 0.089 to 0.38; 0.0014) -->
```

## The model

`reduced_model.jl` brings the model, the loads, the scoring and the build. `arch_model()` assembles the mesh's operators with
MORFEFerrite.jl and checks them against the stored matrices. It returns a named tuple with the size `n`, the operators, the modes
`Phi` and the frequencies `omega`.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "reduced_model.jl"))                             # the model, the loads, the scoring and the build
BLAS.set_num_threads(1)
A = arch_model()
println(A.n, " unknowns; mode 3, the first symmetric one, at ", round(1000 / T1; digits = 1), " Hz")
```

## The load

A pulse on the crown: a half sine of a tenth of a master period, starting at half a period. Its size is the crown's linear peak in
thicknesses: 0.8 thicknesses here, the largest pulse of the thesis. `impact(t, level)` in `loads.jl` is its history, sampled at
the ends and the middle of 4 000 steps, ten master periods.

```julia
level = 0.8;
h = T1 / 400;
n = 4000                                         # 400 steps per master period, ten periods
X = [impact((j - 1) * h / 2, level) for j in 1:(2n + 1)]                    # at the ends and the middle of every step
```

## The masters, the kept slaves and the build

The masters are modes 3, 4 and 8, the pairs that carry the crown's response. Six slaves are kept: modes 12, 15, 21, 25, 29 and 30,
the others of the lowest thirty that the load drives.

The damping decides whether this choice works. A kept slave's convolution is multiplied by a monomial of the masters, so its
weight on the past load decays only when the slave decays faster than that monomial (the thesis, Section 4.6, Eq. (4.25)):

```math
\operatorname{Re}\lambda_j < \operatorname{Re}\lambda_\gamma = \sum_{i} \gamma_i \operatorname{Re}\lambda_i .
```

At joint order ``o_\mathrm{w}`` the monomials beside a load letter have degree at most ``o_\mathrm{w}-1``, so the condition holds
for every kept slave when the slowest of them decays more than ``o_\mathrm{w}-1`` times as fast as the fastest master (Eq. (4.26)).
Under Rayleigh damping (``C = a M + b K``) that ratio is 3.5 here, above ``o_\mathrm{w}-1 = 2``: the slaves forget the pulse
faster than the masters.

`build` in `reduced_model.jl` makes the [`SparseModelOperators`](@ref), the spectral pairs ([`spectral_pair`](@ref)) and calls
[`parametrise`](@ref) with master order three, joint order three and at most two load letters. It returns the build and its time.

```julia
pc, seconds = build(A; masters = [3, 4, 8], joint = 3)
println("built in ", round(seconds; digits = 0), " s: 6 master coordinates and ",
    length(pc.rates), " convolutions, for ", A.n, " unknowns")
projected = load_projected(pc)                                              # the same build without its convolutions
```

The build's pre-build screen warns twice: mode 2 has 2.97 times the frequency of master 3 (an internal resonance), and thirteen
rates of the convolutions lie near an eigenvalue of a kept slave, the closest at 1.2 % of it. They say where the build is least
accurate; the gate below shows that the result holds.

```@raw html
<!-- source: check_tutorials_logs/arch.log: "frequency ratio 2.9723 to master 3"; "13 source shift(s) ... at 1.2 % of"; ratio 3.5: Table 6.4 -->
```

## One run, and the stored full model

The full model's run at the same step is stored: the implicit midpoint rule over ten periods. `full_model.jl` makes it again, in
about twenty minutes. The error is taken from the pulse on (`window_error` in `score.jl`).

The thesis prints another quantity for the same words: ``1.4\times10^{-3}`` against a reference at a four times finer step,
``T_m/1600`` (Section 6.5.2). The gate below compares with the full model at the walkthrough's own step, ``T_m/400``, as a stored
result of that comparison has it: ``2.0\times10^{-3}``. Both measure the same model; they differ in the reference.

```@raw html
<!-- thesis: \sEvArRayWC = 1.4e-3 (numbers/numbers_text_0212e.tex); gate value 2.0e-3 = \sEArchRayhitHighhThree (numbers_story_E.tex), used by no chapter -->
```

```julia
words = integrate_product(pc, h, X).obs[1, :]
without_words = integrate_product(projected, h, X).obs[1, :]
full = stored_rayleigh_full(level)
println("largest crown displacement: full model ", round(maximum(abs, full); digits = 3),
    " mm, words ", round(maximum(abs, words); digits = 3), " mm")
println("relative error with the load projected: ", round(window_error(without_words, full); sigdigits = 3))
gate("relative error of the words with three master pairs", window_error(words, full), 2.0e-3;
    source = "against the full model at the same step, the stored result has")
```

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "arch.csv")
write_record(file; title = "pulse of 0.8 h at the crown", time = (0:n) .* h,
    time_label = "time (ms)", load_label = "force factor p(t)",
    response_label = "displacement (mm)", period = T1, zoom = (0.4T1, 2.4T1), loads = ["pulse" =>
        X[1:2:end]],
    responses = ["full model: crown" => full,
        "load projected: crown" => without_words, "words: crown" => words])
draw(file)
```

## What it prints

```text
4977 unknowns; mode 3, the first symmetric one, at 283.3 Hz
built in … s: 6 master coordinates and 420 convolutions, for 4977 unknowns
largest crown displacement: full model 9.973 mm, words 9.985 mm
relative error with the load projected: 0.0158
GATE relative error of the words with three master pairs: 0.0020063, against the full model at the same step, the stored result has 0.002  PASS
```

On the checker's run the build took 71 s, with a peak memory of 1.86 GB. Six master coordinates and 420 convolutions stand for
4 977 unknowns, within 0.2 % of the full model. The load projected misses by 1.6 %.

```@raw html
<!-- source: check_tutorials_logs/arch.log: "build masters 3 4 8 q = 3: 71 s, 420 factors; peak RSS 1.86 GB"; 0.2 % and 1.6 % from the text block's 0.0020063 and 0.0158 -->
```

![The crown's displacement: the full model, the load projected and the reduced model](../assets/arch_response.png)

## To change

- **Another history of the crown force.** Fill `X` with another ``p(t)`` at every half step and call `integrate_product` again. The
  build holds. Stored runs of the full model exist for the levels 0.2, 0.4 and 0.8.
- **A force at another place.** It changes ``b`` and needs a new build.
- **Other masters.** `build(A; masters = [3], joint = 3)` keeps mode 3 alone as master. The kept slaves are then the others of
  `KERNEL_FE` in `reduced_model.jl`.

## What the thesis shows

**The pulse under Rayleigh damping (Section 6.5.2).** With one master pair the words part from the full model within the first
periods. With three pairs the decay condition holds and the words follow the crown, at ``1.4\times10^{-3}`` against the reference
at ``T_m/1600``. Static condensation on four pairs stays far above the words in the error per master period.

![Figure 6.15 of the thesis: the crown under the pulse of 0.8 h](../assets/thesis/arch_impact_history.png)

Figure 6.15 of the thesis: the crown under the pulse of ``0.8\,h`` and each model's error per master period.

**Frequency against amplitude.** After a pulse, the words soften as the full model does, within the scatter of its frequency.
Static condensation on the same mode softens too much and plain Galerkin on it stiffens.

![Figure 6.16 of the thesis: frequency of the first symmetric pair against amplitude](../assets/thesis/arch_backbone.png)

Figure 6.16 of the thesis: the frequency of the first symmetric pair against its amplitude after a pulse.

**An antisymmetric load (Section 6.5.3).** Opposite impacts at the quarter points drive an antisymmetric pair that is only a kept
slave. Three load letters lower the error about fivefold at the smaller impact and hold for about two periods at the larger. As a
second master the pair brings the error to 0.037 at the smaller impact, two to four times below static condensation on the same two
pairs.

![Figure 6.17 of the thesis: error of the words under an antisymmetric load](../assets/thesis/arch_antisymmetric_load.png)

Figure 6.17 of the thesis: the words' error at a quarter point.

**A long record under mass-proportional damping (Section 6.5.4).** Every mode decays at the same rate, so the decay condition fails
for any masters. Under a held crown force the words at joint order three follow the full model for 8.7 ``T_\mu`` (Eq. (4.27), 15.9
master periods), then leave it; joint order two stays bounded. Under the Rayleigh law the same words settle on the static position.

![Figure 6.18 of the thesis: the crown over a long record](../assets/thesis/arch_long_record.png)

Figure 6.18 of the thesis: the crown over 239 master periods under a held force.

**A white-noise force (Section 6.5.5).** The crown force becomes white noise, the derivative of a Brownian driver, of intensity
``\sigma = 2.98\ \mathrm{N\,s^{1/2}}`` (a linear crown rms of ``0.1\,h``). For this additive load the Itô and Stratonovich readings
agree. Figure 6.19 compares the models on twenty paths. The full model's own error, about ``5\times10^{-3}``, lies above the
errors of the words and of static condensation, so each model is compared with the full model at the same step: there the words
are closest, about three times below static condensation on eight pairs, mostly through the slaves' linear response. In the crown's PSD
the words stay within 6 % of the full model up to 10 kHz; the load projected loses most of the power from 5 to 10 kHz.

```@raw html
<!-- source: ch06 l. 447, 456-458, 469-477 (0.037), 503-510 (15.9, 8.7), 514-522 (2.98, 5e-3, 6 %); "about three times" l. 518; no median is printed in the thesis text, so none is given here -->
```

![Figure 6.19 of the thesis: the crown under a white-noise force](../assets/thesis/arch_brownian_driver.png)

Figure 6.19 of the thesis: one path of the driver and the crown (left), each model's error on twenty paths (right) and the PSD of
the crown (bottom).

## The cost

The build is offline: 71 s on the checker's run (above). Online, the words with two letters at joint order three take 0.0505 s per
master period on the pulse of ``0.4\,h``, against 27.6 s for the full model and 0.0013 s for static condensation on eight pairs.
The words cost the most among the reduced models and run two to three orders of magnitude faster than the full model.

```@raw html
<!-- source: thesis/figures/ch06/src/error_against_online_cost_by_family.csv, arch rows: words two letters o_w=3 0.0505021; full model 27.5502; static condensation 8 0.0013382; ch06 l. 557-560 -->
```

![Figure 6.22 of the thesis: error against online cost on the tower, the blade and the arch](../assets/thesis/error_against_online_cost_by_family.png)

Figure 6.22 of the thesis: the error of the crown (right panel) against the online time per master period, for each family of
reduced model.

## Recap

- A mesh model is assembled with MORFEFerrite.jl and reduced in one call to `parametrise`, in a little over a minute.
- The kept slaves must decay faster than the master monomials that multiply them (Eq. (4.25)); the Rayleigh law with three master
  pairs meets this, mass-proportional damping does not.
- At the walkthrough's step the words miss the full model by 0.2 %, the load projected by 1.6 %; the thesis prints
  ``1.4\times10^{-3}`` against a four times finer reference.
- Under a white-noise force the words are the closest model, about three times below static condensation on eight pairs.
- One build serves every history of the crown force.

## Where to next?

- [Television tower](tower.md): two ground motions at once, one of which only the kept slaves carry.
- [Turbine blade](blade.md): pressure pulses of decreasing length on a larger mesh.
