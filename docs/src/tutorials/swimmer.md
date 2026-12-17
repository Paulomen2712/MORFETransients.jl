# A swimmer identified from two sensors

!!! info "What this page covers"
    A model identified from records alone, with no equations of the structure: the rates read from one sensor, and the other
    sensor's model a sum of 63 words, solved in one least-squares problem. It is the swimmer of the example boxes of Chapter 7 of the
    thesis, "Data-Driven Identification", which runs through Section 7.3, "Identification workflow". It runs in under a minute
    (47 s) with the data bundle.

```@raw html
<!-- source: 47 s, check_tutorials run, code_review_1214/topics/WEBSITE.md l. 11 -->
```

This page follows `examples/swimmer/walkthrough.jl`. Here the equations of the structure are not used: the model is *identified*
from records of the loads and of the sensors. The walkthrough reads 2.4 MB of the data bundle:

```
julia --project=examples examples/swimmer/walkthrough.jl
```

## The structure and its load

A three-link swimmer moves in a fluid without inertia (Stokes flow, as in Purcell, "Life at low Reynolds number", 1977). Two torques
``u_1``, ``u_2`` bend its two elastic joints by the angles ``\theta_1``, ``\theta_2``. To leading order in the angles,

```math
G\,\dot\theta + k\,\theta = (u_1, u_2), \qquad \dot x = \theta^\mathsf{T} H\, \dot\theta
```

with ``G`` the resistance of the fluid and the joints' dampers, ``k`` the joints' stiffness and ``H`` the coupling of their motion to
the net displacement ``x``. The joints relax at two real rates. The displacement is, to second order, the signed area the two angles
enclose, so it remembers which torque came first. A model linear in the torques cannot give it.

![The swimmer of Example 7.1 of the thesis: three links, two torques and two sensors](../assets/thesis/swimmer_setup.png)

The sketch of Example 7.1 of the thesis: the two torques, drawn as the rates ``\dot B_1``, ``\dot B_2`` of their drivers, and the
two sensors (red), the net displacement ``x`` and the angle ``\theta_1`` of the first joint.

The thesis gives the swimmer's records in Example 7.1 and the settings of the identification in Table C.3:

| quantity | value |
|:--|:--|
| loads | two torques, given to the model as impulses between samples |
| sensors | two (``N_\mathrm{o} = 2``): the net displacement ``x`` and the angle ``\theta_1`` |
| time | in stroke periods ``T``; each training record lasts ``10\,T`` |
| sampling | 40 samples per ``T``; with words of degree 2 the sampling rule holds for torque frequencies up to ``13/T`` |
| noise | 1 % of the rms on both sensors |
| records | 16 train, 4 validate, 73 test records of five kinds; the identification repeated on thirty other draws |
| linear part (step 2) | from the angle alone, a window of 4 samples, no mode pair, two real rates |
| readout (step 5) | 63 columns, one least-squares solve; the 4 validation records accept them |
| joint refinement (step 6) | not run: no master |

```@raw html
<!-- source: Example 7.1 (ex:swimmer-records), thesis/chapters/ch07_identification_method.tex l. 133-138; Table C.3 (tab:D-settings), thesis/appendices/appC_records_and_fit.tex l. 70-77; 73 test records: ch07 l. 343 -->
```

## The records

Each record holds the impulses of the two torques between two readings, and the two sensors, with noise of 1 % of their rms. Time is
in stroke periods ``T``, with 40 readings per period. `thesis_draw(1)` returns three vectors of records: sixteen train, four
validate, and the test records are kept out of the identification and used once, at the end. Each record is a named tuple with the
times `t`, the readings `Y`, the load as `path` (first row the time step, then one row of impulses per torque), its name and its kind
`cls`.

Step 1 of the identification workflow is exactly this split. Training records give the coefficients, validation records decide
whether a choice of structure is kept, and the test records differ from the training ones in level, kind of load or both.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify_two_sensors.jl"))                      # the records and the two steps of the fit
```

```julia
training, validation, tests = thesis_draw(1)
println(
    length(training), " training records, ", length(validation), " validation records, ",
    length(tests), " test records of the kinds ", join(unique(r.cls for r in tests), ", "))
```

![Example 7.1 of the thesis: one training record of the swimmer](../assets/thesis/swimmer_records.png)

The records figure of Example 7.1 of the thesis: the two drivers of one training record and its displacement ``x`` without noise
(black) and with the noise, magnified ten times (red); right, one stroke period of all sixteen training records.

## The masters

None. Turning both torques round leaves ``x`` as it is, ``x(-u_1, -u_2) = x(u_1, u_2)``: ``x`` has no linear part, so no rate can be
read from it. The angle of the first joint is linear in the torques, ``\theta_1(-u_1, -u_2) = -\theta_1(u_1, u_2)``, and decays
without oscillating. Step 2 of the workflow, run on the angle alone, reads two real rates and no mode pair (Example 7.2 of the thesis):

| rate | first | second |
|:--|:--|:--|
| read from ``\theta_1`` | ``-0.997/T`` | ``-2.352/T`` |
| relaxation of the joints | ``-1/T`` | ``-2.354/T`` |

```@raw html
<!-- source: Example 7.2 (ex:swimmer-linear), thesis/chapters/ch07_identification_method.tex l. 190-197 -->
```

With no mode pair there is no master, no reduced dynamics, and steps 3, 4 and 6 of the workflow have nothing to do. The model of
``x`` is its readout alone, a sum of *words*: iterated integrals of the torques, each weighted by an exponential at one rate. A word of
one letter is a convolution of one torque; a word of two letters is a convolution of one torque with the convolution of another.
The words take their rates from the set ``\mathcal N = \{0, -0.997, -2.352\}/T``.

Example 7.3 of the thesis shows why two letters suffice. In the modes of the joints, ``x`` is, to second order, 18 terms: 8 words of
two letters whose rates add to zero, and 10 products of two words of one letter. The convolutions of the eight words do not decay:
they hold the distance moved and which torque came first. The products vanish once the joints have relaxed.

```@raw html
<!-- source: Example 7.3 (ex:swimmer-words), thesis/chapters/ch07_identification_method.tex l. 296-314 -->
```

## The identification

`two_sensor_fit` (in `identify_two_sensors.jl`) runs the two steps the swimmer needs. It first reads the two rates from the angle
(`identify_linear_part`, step 2). Then it offers ``x`` every word up to two letters at the rates zero and these two, and every
product of two words of one letter, and solves one least-squares problem (`identify`, step 5). The columns come in three blocks: 6
words of one letter (two torques at three rates), 36 words of two letters and 21 products, 63 in all. The validation records accept
or reject the whole set. The function returns a named tuple with the identified `model`, the two `rates`, the number of `terms`
and whether the validation `kept` them.

In the thesis the training loss is ``1.06\times10^{-4}``, about the square of the 1 % noise, and the validation loss falls from 1 to
``1.6\times10^{-4}``, so the whole set is kept (Example 7.4 of the thesis).

```@raw html
<!-- source: Example 7.4 (ex:swimmer-fit), thesis/chapters/ch07_identification_method.tex l. 317-324 -->
```

```julia
seconds = @elapsed fit = two_sensor_fit(training, validation)
println("identified in ", round(seconds; digits = 0), " s: ", fit.terms,
    " terms", fit.kept ? "" : " (rejected on the validation records)")
println("the rates of the joints in the equations, for comparison only: ", TRUE_RATES)
gate("first rate, read from the joint's angle, per T", fit.rates[1], -0.997; digits = 3)
gate("second rate, read from the joint's angle, per T", fit.rates[2], -2.352; digits = 4)
```

The rates of the joints in the equations are printed only for comparison: the identification never reads them. The two gates check
the rates read from the noisy angle against the values of Example 7.2.

## Against the measured sensor

The identified model runs freely on the impulses of a test record, from rest: it never sees ``x``. `error_on_x` gives the relative
error against the reading without noise. The median over each kind of test record is printed.

```julia
for kind in unique(r.cls for r in tests)
    println(rpad(kind, 14),
        "median relative error ",
        round(median(error_on_x(fit.model, r) for r in tests if r.cls == kind); sigdigits = 2))
end
```

```julia
longest = argmax(r -> length(r.t), [r for r in tests if r.cls == tests[1].cls])
record = longest;
h = record.t[2] - record.t[1]
file = joinpath(@__DIR__, "out", "walkthrough", "swimmer.csv")
write_record(file; title = "test record $(record.name)", time = record.t,
    time_label = "time (stroke periods)", load_label = "torque",
    response_label = "net displacement", period = 1.0, loads = ["joint $j" =>
                                                                    [record.path[j + 1, :] ./
                                                                     h; 0.0] for j in 1:2],
    responses = ["measured: net displacement" => record.Y[1, :],
        "fitted model: net displacement" => F.simulate(fit.model, record.path)[1, :]])
draw(file)
```

## What it prints

```text
16 training records, 4 validation records, 73 test records of the kinds noise, loops, pulse pairs, transients, area law
identified in … s: 63 terms
the rates of the joints in the equations, for comparison only: (-1.0, -2.3545)
GATE first rate, read from the joint's angle, per T: -0.997466, the thesis prints -0.997  PASS
GATE second rate, read from the joint's angle, per T: -2.352245, the thesis prints -2.352  PASS
noise         median relative error 0.017
loops         median relative error 0.0064
pulse pairs   median relative error 0.023
transients    median relative error 0.033
area law      median relative error 0.0098
```

The rates read from the noisy angle are within 0.3 % and 0.1 % of the true ones. The model of 63 words follows the displacement on
every kind of test record within 3.3 %, inside the range of 0.006 to 0.033 by kind that the thesis gives (Example 7.5). On the
checker's machine the identification took 38.0 s (the second line; the `…` stands for the time, which changes from run to run).

```@raw html
<!-- source: check_tutorials_logs/swimmer.log, "GATE first rate ... -0.997466", "GATE second rate ... -2.352245", "the rates of the joints in the equations, for comparison only: (-1.0, -2.3545)", "transients    median relative error 0.033", "identified in 38.0 s: 63 terms"; ch07 l. 343 -->
```

![A test record: the measured displacement and the identified model's](../assets/swimmer_response.png)

## To change

- **Any record of impulses.** `F.simulate(fit.model, path)` takes a matrix whose first row is the time step and whose rows 2 and 3
  are the impulses of the two torques in each step.
- **Other records to identify from.** Build the same named tuples (`t`, `Y`, `path`) and call `two_sensor_fit`.
- **Larger strokes.** A model of words up to two letters is of second order in the torques. At larger strokes it needs longer
  words.

## What the thesis shows

![Example 7.5 of the thesis: the identified model on pulse pairs in both orders and on loops in both senses](../assets/thesis/swimmer_robust.png)

The figure of Example 7.5 of the thesis: two torque pulses in both orders (left, middle) and a loop in both senses (right). The
identified model (red) follows all four records, at errors of 0.0017 to 0.037. A model of the products of convolutions of one
letter alone (blue), identified from the same records, cannot tell the order of the pulses: it ends at 243 and 262 µm where the full
model ends at 47 and −47 µm, an error of 0.65 to 4.3. This is the words' point: a word of two letters tells which load came first,
a product of two convolutions does not.

```@raw html
<!-- source: Example 7.5 (ex:swimmer-result), thesis/chapters/ch07_identification_method.tex l. 343-351 -->
```

Over the 73 test records of five kinds the identified model's median error is 0.006 to 0.033 by kind, the numbers this page
prints. On thirty other draws of the training records and the noise it stays below 0.09 for every kind, and the rates are read
within 1.0 % and 0.4 % of the true ones.

```@raw html
<!-- source: Example 7.5, thesis/chapters/ch07_identification_method.tex l. 343-344 -->
```

The swimmer has no structural model to reduce, so the thesis has no load projected, static condensation or plain Galerkin to
compare with here. Its comparison is with the products alone, above.

## The cost

The identification is one linear least-squares solve of 63 columns after the search for two rates: 38.0 s on the checker's
machine, the whole walkthrough 47 s. Step 6, the nonlinear joint refinement, is not run, since there is no master. The identified
model then runs on any record of impulses without a full model; the thesis gives no timing for this example.

```@raw html
<!-- source: check_tutorials_logs/swimmer.log, "identified in 38.0 s: 63 terms"; Table C.3, appC_records_and_fit.tex l. 74 ("step 6 not run, no master") -->
```

## Recap

- The identified model needs only the recorded loads and sensors: no equations, no full model.
- The rates come from the sensor that responds linearly (the joint angle); the displacement, with no linear part, takes them.
- With two real rates there is no master pair, so the model of ``x`` is a readout of words alone.
- All 63 words up to two letters are offered at once and solved in one least-squares problem; the validation records keep the set.
- Words of two letters tell the order of two loads; products of one-letter convolutions cannot, and miss the net displacement.

## Where to next?

- [A clamped beam under a hammer, identified from three sensors](hammer_beam.md): the same workflow with masters, several loads and
  several sensors.
- [The television tower identified from one sensor](tower_identification.md): identification of a structure under ground motion.
