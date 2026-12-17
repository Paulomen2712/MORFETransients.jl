# The television tower identified from one sensor

!!! info "What this page covers"
    A model with one master pair identified from records of the ground acceleration and the tip drift, without the tower's
    equations, and its prediction of fifteen test records. Thesis: Section 8.2, "Television tower under an earthquake", its first
    identification, here on one draw of the thesis's ten (see "Which setting runs here"). Run time: a little over a minute with the
    data bundle.

```@raw html
<!-- source: 70 s, tutorial checker (code_review_1214/topics/WEBSITE.md l. 11) -->
```

This page follows `examples/tower/walkthrough_identification.jl`. It identifies the model anew and compares it with a stored
identification of the same draw. It reads 8 MB of the data bundle:

```
julia --project=examples examples/tower/walkthrough_identification.jl
```

## Which setting runs here

The thesis identifies the tower twice (Section 8.2; Appendix C, Table C.4). This page runs the **first identification**: five mode
pairs, the first bending pair as the one master, ten training records (six random motions, and GM15 and GM16 at 1.5 and 3 times
their size) and four random validation records. It differs from the thesis's setting in three ways:

- it runs **one draw** (draw 1), where the thesis runs ten and shows medians over them;
- its fifteen test records are the thirteen named records of the thesis's test set plus GM15 and GM16 at their own size, motions it
  trains on at other sizes; the thesis also tests on sixty motions of the set and on free decays;
- it identifies **one master**, the pair of largest share of the response, where the thesis names the first bending pair; the
  thesis's figures also show two masters.

The thirty draws, the rule of 27 of 30, the number of masters chosen between three and six on validation and the damping bound are
the thesis's setting for the **beam** of Section 8.1 (see the [hammer beam](hammer_beam.md)); they are not run here. The gates
compare with the stored identification of draw 1, not with a number the thesis prints. The second identification (five motions of
the set, tested on the Hector Mine record) is not on this page.

```@raw html
<!-- source: ch08_identification_results.tex l. 26-29, 152, 159; Table C.4 (appC_records_and_fit.tex l. 121-124) -->
```

## The structure and the load

Horizontal base motion bends the tower of the [tower tutorial](tower.md), and at large amplitude its damping rises while its
frequency barely changes. The identification uses that tower on a coarser mesh, with the ball as added mass. The load is the
horizontal ground acceleration, the output the tip drift with 1 % sensor noise, every record from rest.

| quantity | value |
|:--|:--|
| tower | 140 m high, a heavy ball near the top; ``E`` = 160 GPa, ``\nu`` = 0.22, ``\rho`` = 2 320 kg/m³ (Table 6.2) |
| first frequency | 0.358 Hz, bending, on the mesh of Chapter 6 |
| full model | coarser mesh, the ball as added mass, 1 512 unknowns |
| load; output | base acceleration; tip drift, noise of 1 % of its rms |
| step; band | ``1/(400 f_1)``; ``100 f_1`` |
| identified model | five mode pairs, the first bending pair as master |
| draws | ten in the thesis, draw 1 here |

```@raw html
<!-- source: ch08 l. 26, 152, 157-159; Table C.4 (appC l. 117-124); Table 6.2 (ch06_reduction_results.tex l. 186-191) -->
```

![Figure 6.4 of the thesis: the tower's mesh, its first two bending shapes and the section through the ball](../assets/thesis/tower_mesh_shapes_readouts.png)

*Figure 6.4 of the thesis: the tower of Chapter 6. The identification uses the same tower on a coarser mesh.*

### The identified model

The model has the form of Chapter 7 of the thesis (Table 8.1). With one master ``z_1``, one load ``\dot B_1`` and pairs 2 to 5 as
words, it reads

```math
\widehat y=2\,\mathrm{Re}\Bigl[\mathbf W_{\mathbf e_1,\varnothing}\,z_1+\sum_{j=2}^{5}\mathbf W_{\mathbf 0,(1,\lambda_j)}\,\mathcal Z_{(1,\lambda_j)}\Bigr],\qquad
\dot z_1=\lambda_1 z_1+R_{1,\,2\mathbf e_1+\bar{\mathbf e}_1}\,z_1|z_1|^2+R^1_{1,\mathbf 0}\,\dot B_1 .
```

The cubic resonant term lets the master's frequency and damping follow its amplitude. Every other pair is a *word of one letter*
``\mathcal Z_{(1,\lambda_j)}``: a convolution of the ground acceleration with one fixed rate. The model starts from rest and runs
freely over the record; the measured drift never corrects it.

## The records

The load is the ground acceleration, as its impulses between two readings. Ten random motions are split into six to train and four
to validate; GM15 and GM16, each at 1.5 and 3 times its size, always train. The test records are other motions, pulses and a shock.
`tower_records()` returns the records (`records`), the strong motions (`strong`) and the test records kept apart (`aside`).

![Figure C.2 of the thesis: the ten training records of one draw](../assets/thesis/tower_identification_training_records.png)

*Figure C.2 of the thesis: the ten training records of one draw of the first identification, the ground acceleration above the tip
drift.*

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify.jl"))                                  # the records and the fit with chosen masters
```

```julia
R = tower_records();
tests = [[r for r in R.records if r.split == "test"]; R.aside]
println(count(r -> r.split != "test", R.records), " random motions, ",
    length(R.strong), " strong motions, ", length(tests), " test records")
```

## The master and the identification

`fit_task` runs three steps of the thesis's workflow (Section 7.3), as on the [hammer beam](hammer_beam.md): the linear part
([`identify_linear_start`](@ref)), the master by its share ([`masters_by_share`](@ref)), and the joint refinement of every
parameter on the error of the free run ([`refine`](@ref)). Draw 1 fixes the split of the records and the noise.

```julia
folder = mkpath(joinpath(@__DIR__, "out", "walkthrough", "fit_" *
                                                         Libc.strftime("%Y%m%d_%H%M%S", time())))      # a new folder: no stored fit is loaded
context = fit_context(
    "tower", R.records; R.strong, R.aside, out = folder, worker = "walkthrough")
fit_task(context, 5, 1, 1, 60)                                              # pairs, masters, draw, evaluations per parameter
fit = deserialize(joinpath(folder, "fit_p5_m1_d1_cap60.jls"))
λ = fit.model.λ[1]
println("master: damping ratio ", round(-real(λ) / abs(λ); digits = 4),
    " at small amplitude; ", fit.parameters, " parameters, ", fit.nfev, " evaluations")
```

On the checker's run the master carried a share of 0.998 of the response, the other four pairs 0.00149 and below.

```@raw html
<!-- source: tower_identification.log, "linear start p 5 d 1: ... shares [0.998, 0.00149, 1.84e-5, 1.09e-6, 6.45e-8]" -->
```

## Against the stored identification of draw 1

The gate is the error of the free run on every test record, against the stored identification of the same draw; the thesis prints
none of these errors.

```julia
ID = joinpath(INV, "night_2026-12-01", "ID", "fits", "tower_fixed")
head, rows = table(joinpath(ID, "classes.csv"));
at(r, name) = r[findfirst(==(name), head)]
stored = Dict(at(r, "record") => parse(Float64, at(r, "err"))
for r in rows if at(r, "model") == "fitted" && at(r, "draw") == "1" && at(r, "m") == "1")
for (name, _, e) in fit.scores
    gate("test error on " * name, e, round(stored[name]; sigdigits = 3);
        digits = 3, source = "the stored identification has")
end
```

## One test record

The longest window of the motion GM14, which no draw trains on.

```julia
record = only(r for r in tests if r.name == "gm14_6T1");
h = record.t[2] - record.t[1]
y = simulate(fit.model, record.path)
file = joinpath(@__DIR__, "out", "walkthrough", "tower_identification.csv")
write_record(file; title = "motion GM14, test record", time = record.t,
    time_label = "time (ms)", load_label = "acceleration (mm/ms²)",
    response_label = "tip drift (mm)", period = 2π / imag(λ), loads = ["horizontal" =>
        [record.path[2, :] ./ h; 0.0]],
    responses = [
        "measured: tip drift" => record.Y[1, :], "fitted model: tip drift" => y[1, :]])
draw(file)
```

## What it prints

The number of evaluations of the loss differs between machines (465 on a Mac, 442 on Windows). The test errors agree to every digit
printed.

```@raw html
<!-- source: 465: tower_identification.log, "master: damping ratio 0.0111 at small amplitude; 22 parameters, 465 evaluations"; 442 as on pages_orig/tower_identification.md -->
```

```text
10 random motions, 4 strong motions, 15 test records
master: damping ratio 0.0111 at small amplitude; 22 parameters, … evaluations
GATE test error on bw_a020_01: 0.0104583, the stored identification has 0.0105  PASS
GATE test error on bw_a020_02: 0.0149171, the stored identification has 0.0149  PASS
GATE test error on bw_a050_01: 0.0128776, the stored identification has 0.0129  PASS
GATE test error on bw_a050_02: 0.0133191, the stored identification has 0.0133  PASS
GATE test error on bw_te01: 0.00899468, the stored identification has 0.00899  PASS
GATE test error on bw_te02: 0.00983718, the stored identification has 0.00984  PASS
GATE test error on fomA_sb_w0.90: 0.0123791, the stored identification has 0.0124  PASS
GATE test error on gm14_2T1: 0.00848544, the stored identification has 0.00849  PASS
GATE test error on gm14_6T1: 0.011892, the stored identification has 0.0119  PASS
GATE test error on pulse_pulse1: 0.00373427, the stored identification has 0.00373  PASS
GATE test error on pulse_pulse3: 0.00459523, the stored identification has 0.0046  PASS
GATE test error on shock_pulse2_x4.00: 0.00406534, the stored identification has 0.00407  PASS
GATE test error on gm10_6T1_x1.0: 0.0606687, the stored identification has 0.0607  PASS
GATE test error on gm15_6T1: 0.00573395, the stored identification has 0.00573  PASS
GATE test error on gm16_6T1: 0.024991, the stored identification has 0.025  PASS
```

One master pair and 22 parameters follow the tip drift within 1.5 % on thirteen of the fifteen test records, within 2.5 % on GM16
and within 6.1 % on GM10 at full size. GM10 is the kind of record on which the thesis, too, finds one master worse than the linear
model of the low records (below).

![The motion GM14: the measured tip drift and the identified model's](../assets/tower_identification_response.png)

## What the thesis shows

The figures are medians over the thesis's ten draws; Figure 8.10 is the second identification, which this page does not run. The
models beside the identified one are the linear model of all records, the linear model of the low records (identified on the records
of low amplitude), ARX and fastSSM (Table 8.1).

**Motions not used in training (Figure 8.8).** The sixty test motions lie at the trained level, inside the trained range, and at
0.3 of it, below. On nearly all, the identified model with one master lies below the best linear model, and with two masters on all.
Below the trained level its error rises, while the linear model of the low records holds.

![Figure 8.8 of the thesis: each model's error on the sixty test motions against the motion's peak](../assets/thesis/tower_identification_fit_range.png)

*Figure 8.8 of the thesis: the tip-drift error of each model, median of ten draws, against the motion's peak over the largest
trained peak.*

**Each kind of test record (Figure 8.9).** On random motion off the trained level the identified model is several times below the
linear model of the low records: that model keeps the one damping of its level, while the master follows the tower's damping. On the
GM14 windows the two tie; on the GM10 shape one master is worse and a second master ties. On free decays fastSSM's median error is
about twice the identified model's. Identified from random motion alone, the model with one master is still below the linear model
of all records on every motion of the set.

![Figure 8.9 of the thesis: tip-drift error per kind of test record](../assets/thesis/tower_identification_error_by_masters.png)

*Figure 8.9 of the thesis: median and range over ten draws.*

**What the master learns (Figure 8.4).** The tower's master, dashed, keeps its frequency while its damping rises with the amplitude,
as the full model's free decays and the computation without records do. The amplitude is over the largest trained one, 17 m of tip
drift.

![Figure 8.4 of the thesis: identified frequency and damping of the first bending master against the amplitude](../assets/thesis/masters_frequency_and_damping_shared_axes.png)

*Figure 8.4 of the thesis: the tower dashed with open points, the [beam](hammer_beam.md) solid.*

**The recorded earthquake (Figure 8.10, second identification, not run here).** Identified on five motions of the set, the model
with one master follows the tip drift under the Hector Mine record, where the linear model of the low records deviates. Over ten
draws its median error is about five times below that model's and half that of the linear model of all records. The record drives
the tower only 5 % away from its linear model.

![Figure 8.10 of the thesis: the tip drift under the Hector Mine record](../assets/thesis/tower_identification_recorded_earthquake.png)

*Figure 8.10 of the thesis: one draw of the second identification.*

```@raw html
<!-- source: ch08 l. 162-165 (Fig. 8.8), 174-182 (Fig. 8.9, fastSSM), 114 (17 m), 152, 193-196 (Fig. 8.10); figure numbers: candidate_1214_notes/THESIS_LABELS.txt l. 237, 326, 332-335, 373 -->
```

## The cost

The thesis gives no timing for its identifications. On the checker's Mac the linear start ends 14.3 s after `fit_task` starts, and
the refinement takes 18.0 s for 465 evaluations of the loss on 22 parameters, below the cap of 1 320; `fit_task` ends at 33.0 s.
The whole walkthrough, with compilation and plots, took 70 s. The full model, with 1 512 unknowns, only makes the records.

```@raw html
<!-- source: tower_identification.log, "[   14.3 s] linear start"; "parameters 22, maxfev 1320"; "[   33.0 s] done p 5 m 1 d 1 cap 60: nfev 465, identification 18.0 s" -->
```

## To change

- **Any base motion.** `simulate(fit.model, path)`: the first row of `path` is the time step, the second the impulses of the
  acceleration.
- **The range.** The identification learns the master's damping only up to the amplitude its records reach. Identified from random
  records alone, the thesis's model keeps a master in only about half the draws.
- **Other masters.** `fit_task(context, 5, 2, 1, 60)` identifies two masters. Zero masters gives the linear model of all records.

```@raw html
<!-- source: ch08 l. 211 (about half the draws) -->
```

## Recap

- One master pair with a cubic resonant term, four words of one letter and 22 parameters model the tip drift from the ground
  acceleration alone.
- This page runs one draw of the thesis's first identification and gates its fifteen test errors against a stored identification of
  that draw.
- Its errors stay within 1.5 % on thirteen records; GM10, at 6.1 %, is the kind on which the thesis finds one master worse than a linear model.
- In the thesis the master follows the damping that rises with amplitude, which a linear model cannot.
- The thirty draws, the rule of 27 of 30 and the damping bound belong to the beam, not to this page.

## Where to next?

- [The clamped beam under a hammer](hammer_beam.md): four masters, three loads and three sensors.
- [The television tower](tower.md): the same tower reduced from its equations, under a recorded earthquake.
