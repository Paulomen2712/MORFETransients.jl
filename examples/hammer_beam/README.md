# hammer_beam

The beam of Section 8.1 (Beam under hammer impacts): a beam clamped at both ends, 1 000 mm long and 10 mm thick, struck by hammers
at three positions and read by three velocity sensors. The model is identified from the records with the masters declared (Chapter
7's workflow, `common/IdentifyDeclaredMasters.jl`): there is no `model.jl`. The records were made by runs of the full model on a
mesh.

**Which setting.** The scripts here run the **earlier setting** of Section 8.1, from which Figures 8.2 and 8.4 come: a pool of
fourteen records (ten train, four validate), seven mode pairs, the four pairs of largest share of the response as masters, no bound
on the damping. Chapter 8's own results (thirty draws from a pool of 28, three to six masters chosen on validation, the damping bound,
the rule "27 of 30 draws") use a setting that no script here makes: Figure 8.3 (error against the number of masters, thirty
draws) and the other thirty-draw results cannot be remade from this folder.

## Run

From the top folder of the repository (the stored data download by themselves at the first run):

    julia --project=examples examples/hammer_beam/walkthrough.jl

Measured by the tutorial checker (`docs/check_tutorials.jl`, one Julia process, one thread): **166 s**, compilation included.

It identifies draw 1 from scratch: 14 records to train and validate, 4 test records of 987 readings; the linear start with seven
pairs, then the identification with four masters (140 parameters; 2 402 evaluations in the checker's run). It prints each master's
frequency over the lowest master's (2.75, 1.0, 13.26, 5.4) and damping ratio, each test record's relative error beside the stored
one, and four gates: the test errors (0.029848, 0.06441, 0.011975, 0.0093545 in the checker's run) against **the stored
identification of draw 1** (`pc_results_2026-12-01/A/fits/beam_tr/fit_p7_m4_d1_cap240.jls`), not against a number the thesis prints.
It writes `examples/hammer_beam/out/walkthrough/hammer_beam.csv`, with Python `hammer_beam_load.pdf`, `hammer_beam_response.pdf`,
`hammer_beam_error.pdf`, and the identification files into a new folder `out/walkthrough/fit_<date>_<time>/`.

**Data.** The walkthrough reads 19 files of the data bundle: the 14 pool records, the 4 test
records and the stored identification of draw 1. The
bundle is the folder named by `MORFE_THESIS_DATA` if that is set, else `examples/data/` if it exists, else it is downloaded
once (`common/ThesisData.jl`); `examples/data_files.txt` lists the files.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `loads.jl` | `beam_records()`: the pool (`R1_train_*`, `R1_val_*`) and the tests (`test_mesh_*`) | the records of Section 8.1 (earlier setting) | bundle | — |
| `identify.jl` | one identification: `p` pairs, `masters`, `draw`, `cap` evaluations per parameter; writes `out/fits/fit_p<p>_m<m>_d<d>_cap<cap>.jls` | the identifications behind Figures 8.2 and 8.4 (earlier setting) | bundle | — |
| `identification_tables.jl` | the tables of a folder of identifications (classes, backbone, log, and the verdict: nine tenths of the draws must pass); `fits=stored` the stored ones | the backbone values of Figure 8.4's beam row; the header's Figure 8.3 now shows the thirty-draw setting | `fits=stored` and the tap records `hits_r3`: not in the bundle | — |
| `walkthrough.jl` | draw 1 of the earlier setting, identified and gated against the stored identification | none printed by the thesis | bundle | 166 s |

Commands as the headers give them, from the top folder (`$EX` in the headers means `examples`):

    julia --project=examples examples/hammer_beam/identify.jl p=7 masters=4 draw=1

## What does not run as it is

- `identification_tables.jl` asks nine tenths of the draws to pass (9 of 10 for the stored tables, 27 of 30 for thirty draws).
- `common/IdentifyDeclaredMasters.jl` uses neither the damping bound nor the choice of masters on validation records (the package
  has them: `bound_master_damping`, `choose_on_validation`), and the pool of 28 records is not in the bundle: Chapter 8's
  thirty-draw results cannot be remade from the release.
