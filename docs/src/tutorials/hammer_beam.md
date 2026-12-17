# A clamped beam under a hammer, identified from three sensors

!!! info "What this page covers"
    A model with four master pairs identified from hammer records on three velocity sensors, and its prediction of records it never
    saw. Thesis: Section 8.1, "Beam under hammer impacts", in the earlier setting of its Figures 8.2 and 8.4, not the thirty draws of
    its other results (see "Which setting runs here"). Run time: about three minutes with the data bundle.

```@raw html
<!-- source: 166 s, tutorial checker (code_review_1214/topics/WEBSITE.md l. 11) -->
```

This page follows `examples/hammer_beam/walkthrough.jl`. The model is identified from records alone, without the beam's equations:
the walkthrough identifies it anew and compares it with a stored identification of the same draw. It reads 2.3 MB of the data
bundle:

```
julia --project=examples examples/hammer_beam/walkthrough.jl
```

## Which setting runs here

This page runs the **earlier setting** of the thesis's Section 8.1, from which its Figures 8.2 and 8.4 come: one draw (draw 1); a
pool of fourteen records, ten to train and four to validate, and four test records; seven mode pairs, the four of largest share of
the response as masters; no bound on the damping.

Chapter 8's other results (Figures 8.3 and 8.5, the reliability rule) come from **another setting**, which the package does not yet
have: thirty draws, each taking ten training and four validation records from a pool of 28 and testing on the other fourteen beside
twelve stored test records; the validation records choose the number of masters between three and six; a bound keeps each master's
damping above half its linear value inside the trained amplitudes; at least 27 of the 30 draws must pass. These numbers are the
thesis's setting, not what this page runs. The gates below compare with the stored identification of draw 1 of the earlier
setting, not with a number the thesis prints.

```@raw html
<!-- source: ch08_identification_results.tex l. 74-77, l. 128 -->
```

## The structure and the load

A beam clamped at both ends rings after an impact, and the larger the impact, the stiffer it rings; a linear model rings alike at
every size. Each of three hammers is one load: a unit force at its position times its history, a half sine. Before recording, the
forces and the three velocities pass a low-pass filter at about ``15 f_1``, with ``f_1`` the first frequency, and the loads are the
impulses of the filtered force between two readings.

| quantity | value |
|:--|:--|
| beam | 1 000 × 24 × 10 mm, clamped at both ends, the tower's material (``E`` = 160 GPa, ``\nu`` = 0.22, ``\rho`` = 2 320 kg/m³) |
| first bending mode | 85.5 Hz, mass-proportional damping of ratio 0.01 on it |
| full model | 4 977 unknowns, quadratic hexahedra |
| hammers | at 0.31, 0.49 and 0.69 of the span; a half sine of ``0.02/f_1``, sized by its impulse in N s |
| sensors | velocity at 0.25, 0.5 and 0.7 of the span, noise of 1 % of their rms |
| step; band | ``1/(133 f_1)``; ``33 f_1`` |
| identified model | seven mode pairs; four masters here, three to six in the thesis's thirty draws |

```@raw html
<!-- source: ch08 l. 26, 56-63; Table C.4 (appC_records_and_fit.tex l. 117-124); material: Table 6.2 (ch06_reduction_results.tex l. 188) -->
```

### The identified model

The model has the form of Chapter 7 of the thesis (Table 8.1), its ``n_{\mathrm p}`` mode pairs numbered with the ``n_{\mathrm m}``
masters first:

```math
\widehat{\mathbf y}=2\,\mathrm{Re}\Bigl[\sum_{j\le n_{\mathrm m}}\mathbf W_{\mathbf e_j,\varnothing}\,z_j+\sum_{l}\sum_{j>n_{\mathrm m}}\mathbf W_{\mathbf 0,(l,\lambda_j)}\,\mathcal Z_{(l,\lambda_j)}\Bigr],\qquad
\dot z_j=\lambda_j z_j+\sum_m R_{j,\,\mathbf e_j+\mathbf e_m+\bar{\mathbf e}_m}\,z_j|z_m|^2+\sum_{l} R^l_{j,\mathbf 0}\,\dot B_l .
```

The masters ``z_j`` are integrated with their eigenvalues ``\lambda_j``, cubic resonant terms that let a master's frequency and
damping follow its amplitude, and load terms; ``\dot B_l`` is the history of hammer ``l``. A pair that is not a master enters the
readout as a *word of one letter* ``\mathcal Z_{(l,\lambda_j)}``: a convolution of the load with one fixed rate. The model starts
from rest and runs freely over the record: the measurements never correct it.

## The records

Each record holds impacts of one to three hammers, from rest, and the three noisy velocities, from runs of the full model.
`beam_records()` returns one named tuple per record, with its `split` (train, validate or test), the times `t`, the readings `Y`,
the clean readings `C` and the load as `path`.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
include(joinpath(@__DIR__, "identify.jl"))                                  # the records and the fit with chosen masters
```

```julia
records = beam_records();
tests = [r for r in records if r.split == "test"]
println(count(r -> r.split != "test", records), " records to train and validate, ",
    length(tests), " test records of ", length(tests[1].t), " readings")
```

## The masters and the identification

`fit_context` gathers the records and the settings. `fit_task(context, pairs, masters, draw, cap)` runs three steps of the thesis's
workflow (Section 7.3):

1. the linear part (step 2): a linear model of the seven pairs, identified on the training records of smallest peaks
   ([`identify_linear_start`](@ref));
2. the masters (step 3): the pairs ordered by their share of the response, the first four kept as masters
   ([`masters_by_share`](@ref), [`start_with_masters`](@ref));
3. the joint refinement (step 6): every parameter refined together on the error of the free run over the training records
   ([`refine`](@ref)), with at most `cap` evaluations of the loss per parameter.

The resonant terms start at zero and the refinement determines them; step 5 is not run. Draw 1 fixes the split of the records and
the noise. The identified model goes to a file in a new folder, read back with `deserialize`; its `model` holds the masters'
eigenvalues `λ`.

```@raw html
<!-- source: ch07_identification_method.tex l. 173, 214-229, 250, 335-337; Table C.3 (appC l. 73): 240 n evaluations -->
```

```julia
folder = mkpath(joinpath(@__DIR__, "out", "walkthrough", "fit_" *
                                                         Libc.strftime("%Y%m%d_%H%M%S", time())))      # a new folder: no stored fit is loaded
context = fit_context("beam", records; out = folder, worker = "walkthrough")
fit_task(context, 7, 4, 1, 240)                                             # pairs, masters, draw, evaluations per parameter
fit = deserialize(joinpath(folder, "fit_p7_m4_d1_cap240.jls"))
for (j, λ) in enumerate(fit.model.λ)
    println("master ", j, ": ",
        round(imag(λ) / imag(fit.model.λ[argmin(imag.(fit.model.λ))]); digits = 2),
        " times the lowest master's frequency, damping ratio ",
        round(-real(λ) / abs(λ); digits = 4))
end
```

`fit_task` prints its progress with the seconds since its start. On the checker's run the four masters had shares of 0.343, 0.3,
0.206 and 0.143 of the response, the other three pairs 0.00815 and below.

```@raw html
<!-- source: hammer_beam.log, "linear start p 7 d 1: ... shares [0.343, 0.3, 0.206, 0.143, 0.00815, 0.000113, 3.44e-5]" -->
```

## Against the stored identification of draw 1

The gate is the error of the free run ([`simulate`](@ref), [`test_error`](@ref)) on the four test records, against the stored
identification of draw 1 of the earlier setting; the thesis prints none of these errors. Round-off takes another path through the
long refinement on another machine, so the gate asks for two significant digits.

```julia
stored = deserialize(thesis_data("hammer_beam", "fixtures", "pc_results_2026-12-01",
    "A", "fits", "beam_tr", "fit_p7_m4_d1_cap240.jls"))
for (new, old) in zip(fit.scores, stored.scores)
    println(rpad(new[1], 42), "relative error ", round(new[3]; sigdigits = 5),
        ", stored ", round(old[3]; sigdigits = 5))
end
for i in 1:length(fit.scores)
    gate("test error on " * fit.scores[i][1], fit.scores[i][3],
        round(stored.scores[i][3]; sigdigits = 2); source = "the stored identification has")
end
```

## One test record

Two impacts at positions and times no training record has. The model runs on the impulses alone.

```julia
record = argmax(r -> maximum(abs, r.C), [r for r in tests if occursin("pair", r.name)]);
h = record.t[2] - record.t[1]
y = simulate(fit.model, record.path)
file = joinpath(@__DIR__, "out", "walkthrough", "hammer_beam.csv")
write_record(file; title = "two impacts, test record", time = record.t,
    time_label = "time (ms)", load_label = "force (N)",
    response_label = "velocity (m/s)", period = 2π / minimum(imag, fit.model.λ),
    loads = ["hammer $j" => [record.path[j + 1, :] ./ h; 0.0]
             for j in 1:(size(record.path, 1) - 1)],
    responses = [("$m: sensor $i" => v[i, :] for i in 1:size(record.Y, 1)
    for (m, v) in (("measured", record.Y), ("fitted model", y)))...])
draw(file)
```

## What it prints

These are the numbers of a Mac. On Windows the four test errors differ in the fourth or fifth digit (0.029847, 0.064451, 0.011978,
0.0093569), so this page's numbers are checked to a relative tolerance of ``10^{-3}``.

```@raw html
<!-- source: Windows values: code_review_1214/topics/ALGORITHMS.md §1 (hammer beam, "The four test errors equal the stored identification's exactly") -->
```

```text
14 records to train and validate, 4 test records of 987 readings
master 1: 2.75 times the lowest master's frequency, damping ratio 0.0038
master 2: 1.0 times the lowest master's frequency, damping ratio 0.0102
master 3: 13.26 times the lowest master's frequency, damping ratio 0.0007
master 4: 5.4 times the lowest master's frequency, damping ratio 0.0018
test_mesh_m_pair_0.30_0.70_a0.1_d1        relative error 0.029848, stored 0.029847
test_mesh_m_pair_0.30_0.70_a0.2_d0.5      relative error 0.06441, stored 0.064451
test_mesh_m_single_0.50_a0.05             relative error 0.011975, stored 0.011978
test_mesh_m_single_0.50_a0.2              relative error 0.0093545, stored 0.0093569
GATE test error on test_mesh_m_pair_0.30_0.70_a0.1_d1: 0.029848, the stored identification has 0.03  PASS
GATE test error on test_mesh_m_pair_0.30_0.70_a0.2_d0.5: 0.06441, the stored identification has 0.064  PASS
GATE test error on test_mesh_m_single_0.50_a0.05: 0.011975, the stored identification has 0.012  PASS
GATE test error on test_mesh_m_single_0.50_a0.2: 0.0093545, the stored identification has 0.0094  PASS
```

The four masters are the pairs of the lowest frequency and of 2.75, 5.4 and 13.26 times it. On records the identification never
saw, the free run stays between 0.94 % and 6.4 % of the measured velocities.

![Two impacts on a test record: the measured velocities and the identified model's](../assets/hammer_beam_response.png)

## What the thesis shows

Each figure names its setting: the earlier one, which this page runs, or the thirty draws, which it does not.

**A test record (Figure 8.2, earlier setting).** Two impacts at 0.31 and 0.69 of the span, a layout no training record has. The
identified model with four masters follows the midspan velocity after the second impact, where the linear model of all records runs
out of phase; in the spectrum that linear model overshoots the first mode by more than an order of magnitude.

![Figure 8.2 of the thesis: a test record with impacts at 0.31 and 0.69 of the span](../assets/thesis/hammer_beam_test_record.png)

*Figure 8.2 of the thesis: the forces, the midspan velocity and its power spectral density.*

**Error against the number of masters (Figure 8.3, thirty draws).** From three to four masters the median test error falls by
nearly an order of magnitude on the stored test records and severalfold on the pool records. A pair that is not a master is a word
of one fixed rate and cannot follow a frequency that moves with amplitude. The median validation loss is lowest at four masters.

![Figure 8.3 of the thesis: validation loss and test error against the number of masters](../assets/thesis/hammer_beam_error_by_masters_distributions.png)

*Figure 8.3 of the thesis: thirty draws, the linear model in the first column, a large marker for the median.*

**What the master learns (Figure 8.4, earlier setting).** The first bending master's identified frequency rises with the amplitude
along the full model's own free decays, as the parametrisation of Chapter 3 computes it without records, and the median damping
stays inside the decays' scatter. In single draws the damping crosses zero inside the trained range, which the bound of the thirty
draws prevents.

![Figure 8.4 of the thesis: identified frequency and damping of the first bending master against the amplitude](../assets/thesis/masters_frequency_and_damping_shared_axes.png)

*Figure 8.4 of the thesis: the beam solid, the [tower](tower_identification.md) dashed; the amplitude over the largest trained, 1.3
m/s at 0.25 of the span on the beam.*

**Each kind of test record (Figure 8.5, thirty draws).** The identified model's median error lies an order of magnitude below its
own linear model's on all single impacts except the two largest and on the pool records, and several times below on the pairs. At
five times the sensor noise it stays below its linear model in all ten draws tried. All thirty draws pass the rule of 27 of 30;
without the bound one fails.

![Figure 8.5 of the thesis: error on each kind of test record](../assets/thesis/hammer_beam_error_by_test_record_30_draws.png)

*Figure 8.5 of the thesis: single impacts, pairs of impacts, impacts of growing impulse at the middle hammer and the pool records.*

On free decays fastSSM's median error is an order of magnitude above the identified model's. At 1.5 times the largest trained
impulse the identified model's error rises by an order of magnitude, still below the linear model of all records.

```@raw html
<!-- source: ch08 l. 79-82, 92-95, 104-107, 114 (1.3 m/s), 118-119, 128, 181-182, 207-208; figure numbers: candidate_1214_notes/THESIS_LABELS.txt l. 324-327 -->
```

## The cost

The thesis gives no timing for its identifications. On the checker's Mac, `fit_task` ends 66.5 s after its start; the refinement
takes 31.1 s for 2 402 evaluations of the loss on 140 parameters, below the cap of 33 600. The whole walkthrough, with compilation
and plots, took 166 s. The full model, with 4 977 unknowns, only makes the records; the identified model replaces it by four master
pairs and three words of one letter per hammer.

```@raw html
<!-- source: hammer_beam.log, "masters (pairs) [6, 1, 4, 2], parameters 140, maxfev 33600"; "done p 7 m 4 d 1 cap 240: nfev 2402, identification 31.1 s" at 66.5 s -->
```

## To change

- **Any record of impulses at the three positions.** `simulate(fit.model, path)`: the first row of `path` is the time step, the
  others the impulses.
- **Other records.** Give `fit_context` a vector of named tuples like those of `beam_records`.
- **Another number of masters.** `fit_task(context, 7, 2, 1, 240)` identifies two masters in place of four. Draws 2, 3, … take
  another split and another noise.
- **Masters you choose.** Pass `fit_task` the keyword `chosen_masters`, a list of pairs as the linear start numbers them (the
  checker's run took 6, 1, 4 and 2), or call [`start_with_masters`](@ref) with your list, then [`refine`](@ref), as
  `examples/common/IdentifyDeclaredMasters.jl` does.

## Recap

- The identified model integrates a few master pairs with cubic resonant terms and reads every other pair as words of one letter;
  it runs freely from rest.
- This page runs the earlier setting (one draw, fourteen records, four masters by share, no damping bound) and gates its four test
  errors against a stored identification of the same draw.
- Its test errors lie between 0.94 % and 6.4 % on records it never saw.
- The thesis's thirty draws choose three to six masters on validation, bound the damping and pass the rule of 27 of 30.
- The model learns only the amplitudes its records reach.

## Where to next?

- [The television tower identified from one sensor](tower_identification.md): one master and one sensor under base motion.
- [The swimmer](swimmer.md): the identification of Chapter 7 on the swimmer's records.
