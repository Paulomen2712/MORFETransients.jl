# swimmer

The three-link swimmer of the example boxes of Chapter 7 (Examples 7.1 to 7.5, Section 7.3, Identification workflow): two torques
bend two elastic joints that relax at two real rates, and the net displacement x remembers which torque came first. The model is
identified from stored records of the torques and two sensors (x and the angle of the first joint), without the swimmer's equations:
there is no `model.jl`. The thesis's numbers made here are the two rates read from the joint's angle (the table of Example 7.2).

## Run

From the top folder of the repository (the stored data download by themselves at the first run):

    julia --project=examples examples/swimmer/walkthrough.jl

Run time on one thread of a laptop of 2019 (one Julia process): about **47 s**, compilation included (the
script's header says about three minutes).

It runs draw 1 of the thesis's noise: 16 training, 4 validation and 73 test records of five kinds (noise, loops, pulse pairs,
transients, area law). It reads the two rates from the joint's angle (step 2), then identifies the model on x with every word up to
two letters at the rates zero and these two (63 terms, one least-squares solve; 38 s in the checker's run). It prints the
equations' rates for comparison (−1.0, −2.3545), two gates that the thesis prints (Example 7.2):

| gate | value of the checker's run | thesis |
|:--|--:|--:|
| first rate, read from the joint's angle, per T | −0.997466 | −0.997 |
| second rate, read from the joint's angle, per T | −2.352245 | −2.352 |

and the median relative error of the test records by kind (0.017, 0.0064, 0.023, 0.033, 0.0098 in the order above; printed, not
gated). It writes `examples/swimmer/out/walkthrough/swimmer.csv` and, with Python, `swimmer_load.pdf`, `swimmer_response.pdf`,
`swimmer_error.pdf`.

**Data.** The walkthrough reads 95 files of the data bundle: the records of draw 1
(`identification_examples_2026-11-13/data/export_swimmer/`) and the joint angles `angles.jls`. The
bundle is the folder named by `MORFE_THESIS_DATA` if that is set, else `examples/data/` if it exists, else it is downloaded
once (`common/ThesisData.jl`); `examples/data_files.txt` lists the files.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `loads.jl` | `swimmer_records(d)`: the records of draw d with their split; `fresh_records()`: the fresh test set | Example 7.1 (records) | draw 1: bundle; draws 2, 3 and the fresh tests: not in the bundle | — |
| `identify_two_sensors.jl` | the two steps of the walkthrough (`two_sensor_fit`); `main`: the three draws of the thesis (`set=thesis`) or thirty draws (`set=random`), each scored on the stored and the fresh tests; writes `errors.csv`, `medians.csv`, `rates.csv`, `fits.csv` | Examples 7.2, 7.4, 7.5, and the thirty-draw statement of Section 7.3 | `main`: not in the bundle | — |
| `walkthrough.jl` | draw 1, the rates, the identified model, its test errors | Example 7.2's two rates | bundle | 47 s |

Command as the header gives it, from the top folder (`$EX` in the header means `examples`):

    julia --project=examples examples/swimmer/identify_two_sensors.jl set=random draws=1:30

## What does not run as it is

- `identify_two_sensors.jl`'s `main` reads the fresh test set (`night_2026-11-25/ident/fresh_swimmer`) for every draw, and
  `set=thesis` also draws 2 and 3 (`export_swimmer_d2`, `_d3`): none is in the data bundle, so the thesis's thirty-draw statement
  cannot be remade from the bundle.
- With `set=random`, odd draws train on 16 records and even draws on 14; the thesis says sixteen train in every draw.
