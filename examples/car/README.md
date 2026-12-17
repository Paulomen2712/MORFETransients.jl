# car

The quarter car of Section 6.2 (Car suspension on a rough road): body and wheel, a cubic suspension spring and a cubic tyre, the
parameters of Xu et al. The road enters through the tyre as four load letters. Master: the body pair; kept slave: the wheel-hop
pair. The thesis's items: Table 6.1 and Figure 6.1 (set-up and one road), Figure 6.2 (`fig:E-car-psd`, PSD of the wheel travel,
Section 6.2.2) and Figure 6.3 (`fig:E-car-letters`, error against the road level by load letters, Section 6.2.3).

## Run

From the top folder of the repository:

    julia --project=examples examples/car/walkthrough.jl            # roads=5 for a quick look; the gate needs the 50 roads

Run time on one thread of a laptop of 2019 (one Julia process): about **152 s** with the 50 roads,
compilation included. It reads no stored data: the walkthrough draws the 50 roads' phases with the seed of the thesis's roads.

It prints the masses and springs, road 1 at level 5, the master (body mode, 1.24 Hz) and the kept slave (wheel mode, 8.37 Hz), the
build (62 convolutions), the relative error of the wheel's displacement on road 1 (words 0.00776, load projected 0.132 in the
checker's run), and the power of the wheel's displacement in the wheel mode's band (6.5 to 10.5 Hz) over the 50 roads, as a ratio
to the full car's (words 1.0041, load projected 0.000514). The gate compares 1.004 with **the release's own run of this
walkthrough**: the thesis prints no such ratio; it says the words stay within a few per cent of the full car's PSD across the band
(Section 6.2.2). It writes `examples/car/out/walkthrough/car.csv` and, with Python, `car_load.pdf`, `car_response.pdf`,
`car_error.pdf`.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `model.jl` | the car as the package's operators (both displacements read out); `car_pairs`: the body and wheel-hop pairs | Table 6.1, Figure 6.1 | none | — |
| `loads.jl` | `road`: a random-phase sum of cosines with the road spectrum, 60 s; `road_load`: the four load histories; `road_phases`: the 50 stored roads | the roads of Section 6.2 | `road_phases` only: not in the bundle | — |
| `full_model.jl` | the full car (two degrees of freedom) by the classical Runge-Kutta rule at T/nstep | the reference of Section 6.2 | none | — |
| `reduced_model.jl` | six builds: load projected and words with one to five load letters, master order 7, joint order 5 | the models of Figure 6.3 | none | — |
| `score.jl` | the six models against the full car on the 50 stored roads at 16 levels; writes `out/r4/r4b_errors.csv`, `r4b_medians.csv` | the data of Figure 6.3 | stored roads, not in the bundle | — |
| `one_road.jl` | the full car on stored road 1 at level 1.5; writes `out/car_one_road.csv` | the data of Figure 6.1 (right) | stored roads, not in the bundle | — |
| `letters_chart.jl` | a hand-built reduced model (order 3, graph style, built outside the package) by number of load letters, and the full car's own step floor (2^16 against 2^17 steps); sets `i1`, `r4a`, `i3` | `i1_floor.csv` is the step floor that Figure 6.3's drawing script reads; sets `r4a`, `i3`: no thesis number | stored roads and stored coefficients, not in the bundle | — |
| `levels_spectra.jl` | that hand-built model's rows against the full car per level, numpy's roads per level, mean periodograms; writes `out/levels_spectra/` | an earlier drawing of Figure 6.2; the printed figure uses its `lin` row | stored coefficients, not in the bundle | — |
| `package_spectra.jl` | the spectra with the package's build (load projected, words with three letters) beside the full car and the hand-built rows | Figure 6.2 | stored coefficients, not in the bundle | — |
| `walkthrough.jl` | the method on the car, one build, 50 roads | the band ratio is the release's own number | none | 152 s |

The data bundle has no `car/` folder: every script except the walkthrough and the files it includes (`model.jl`, `loads.jl`'s
`road`, `full_model.jl`) reads `car/fixtures/` (the 50 stored roads, the hand-built model's coefficients), which the bundle does
not ship. Commands as the headers give them, from the top folder:

    julia --project=examples examples/car/score.jl levels=1.5,8 roads=20
    julia --project=examples examples/car/package_spectra.jl levels=1.5,2.5,10 out=examples/car/out/package_spectra

## What does not run as it is

- `score.jl`, `one_road.jl`, `letters_chart.jl`, `levels_spectra.jl`, `package_spectra.jl`: they need the
  stored files under `car/fixtures/`, which are not in the data bundle.
- `package_spectra.jl` needs `out=`: without it it stops with a bare KeyError. Its first gate reads `out/port5/psd_eps<level>.csv`,
  which no script writes, and is skipped silently; both gates print a range with no threshold. Its two CSVs are opened for
  appending: a second run into the same `out` repeats every road.
- `score.jl`'s "GATE" against car.jl's road (4.32e-4 and 0.128) never compares, and neither number is in the thesis.
- `letters_chart.jl` sets `r4a` and `i1` stop with an error if a model diverges on every road of a level (no guard on the median).
- Figure 6.2's left panel is level 5, which is not among the default levels of `levels_spectra.jl` or `package_spectra.jl`: give
  `levels=` explicitly.
- No script here makes the car's panel of Figure 6.20 (error by kind of term).

The headers write `julia --project="$EX" ...`; `$EX` is defined nowhere: use `--project=examples`.
