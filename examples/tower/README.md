# tower

The television tower with its ball, on a finite element mesh (8 232 unknowns, Saint Venant-Kirchhoff, mm-g-ms units), shaken at
its base. Two parts of the thesis use it:

- **Reduction**, Section 6.3 (Television tower under an earthquake): Table 6.2 and Figure 6.4 (set-up), the combined horizontal and
  vertical motion (Section 6.3.2, Figure 6.5), joint order and size of the motion (Section 6.3.3, Figure 6.6), statistics over the
  set of motions (Section 6.3.4, Figures 6.7 and 6.8), and Appendix C (Tables C.1 and C.2). Masters FE 1 and 3, master order 7,
  joint order 3, two load letters (the horizontal and the vertical ground acceleration).
- **Identification**, Section 8.2 (Television tower under an earthquake): the first identification (five mode pairs, the first
  bending pair as master) from the tip drift and the ground acceleration, Figures 8.8 to 8.10, Tables C.3 and C.4.

## Run

From the top folder of the repository (the stored data download by themselves at the first run):

    julia --project=examples examples/tower/walkthrough.jl
    julia --project=examples examples/tower/walkthrough_identification.jl

Run time on one thread of a laptop of 2019 (one Julia process), compilation included:
about **60 s** for `walkthrough.jl`, about **70 s** for `walkthrough_identification.jl`.

`walkthrough.jl` assembles the mesh model, loads the stored build (4 master coordinates, 400 convolutions) and runs it under the
Hector Mine record, horizontal and vertical motion at once, beside the stored full-model run (which took 20 minutes, the script
says). It prints the first bending frequency of the model (223.6 Hz in its units), the peaks of the two motions, each load's share
on modes 1, 3, 8, the online time, the relative error with the load projected (tip drift 0.00922, base shear 0.208), and two gates:
the words' error in the tip drift, 0.0013371 against 0.0013, and in the base shear, 0.04847 against 0.048. Both are values that
Figure 6.6 (`fig:E-lead`) plots; the text prints neither. It writes `examples/tower/out/walkthrough/tower.csv` and, with Python,
`tower_load.pdf`, `tower_response.pdf`, `tower_error.pdf`.

`walkthrough_identification.jl` identifies the model from the stored records (10 random motions, 4 strong motions always training,
15 test records): the linear start with five pairs, then the identification with the first pair as master (22 parameters, 465
evaluations in the checker's run, the master's damping ratio 0.0111 at small amplitude). Its 15 gates compare each test error with
**the stored identification of the same draw** (`night_2026-12-01/ID/fits/tower_fixed/classes.csv`), not with a number the thesis
prints. It writes `out/walkthrough/tower_identification.csv`, its three PDFs, and the identification files into a new folder
`out/walkthrough/fit_<date>_<time>/`.

**Data.** `walkthrough.jl` reads 7 files of the data bundle: the two meshes, the stored build
`ball_vh_prom1-3_wc_l2_p7_q3.jls`, the Hector Mine record and its full-model run. `walkthrough_identification.jl` reads 31: the
records of `tower_rec`, the strong motions and the stored identification's `classes.csv`. The
bundle is the folder named by `MORFE_THESIS_DATA` if that is set, else `examples/data/` if it exists, else it is downloaded
once (`common/ThesisData.jl`); `examples/data_files.txt` lists the files.

## Scripts of the reduction (Chapter 6)

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `model.jl` | `ball_setup`: the mesh, the ball's density, Rayleigh damping, the loads of the two motions, four readouts | Figure 6.4, Table 6.2 | bundle (meshes) | — |
| `loads.jl` | the synthetic motion GM14 (horizontal) and the GM10 shape as the vertical letter | the set's motions of Section 6.3 | not in the bundle | — |
| `full_model.jl` | the full model by the implicit midpoint rule with Newton on the assembled tangent (`lib/cnm_lib.jl`); resumable | makes the stored references; its default run is GM14 alone | GM14: not in the bundle | tens of minutes to hours per run |
| `reduced_model.jl` | the thesis's build (masters FE 1 and 3, the stored kept slaves, master order 7) at any joint and letter order; checks the mesh's forces to 1e-8 | Table 6.2's build | bundle (meshes) | — |
| `score.jl` | joint orders 1 to 4 at seven sizes of GM14 with its vertical motion; also the reference readers the folder's scripts use | the quantity of Figure 6.6, but on GM14: the printed figure is on Hector Mine with an extrapolated reference, which no script here computes | not in the bundle | — |
| `kinds.jl` | the stored build as load projected, one letter and two letters at seven sizes of GM14 with its vertical motion | its size-1 rows are Table C.2's row "GM14 with the vertical motion"; printed, not gated | not in the bundle | — |
| `same_build.jl` | the stored horizontal builds on the eight horizontal records, and five records rescored against a finer full model | Table C.2 (tip-drift error on the eleven records) | not in the bundle | — |
| `vertical_split.jl` | the stored builds on GM14 with and without the vertical motion; the vertical increment | the quantity of Figure 6.5, but on GM14: the printed figure is on Hector Mine | not in the bundle | — |
| `readouts.jl` | the full model at T_m/400 and T_m/800 against T_m/1600, and the four readouts per model | the full model's own step error of Table C.1; the "dots" table feeds no thesis figure | not in the bundle | — |

## Scripts of the identification (Chapter 8)

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `identification_records.jl` | the records: a pool of ten random motions (six train, four validate per draw), GM15 and GM16 at 1.5 and 3 times always training, the tests | the records of Section 8.2 (Tables C.3, C.4) | bundle | — |
| `identify.jl` | one identification with the masters declared (`p=5 masters=1 draw=1 cap=60`, as the stored ones); `masters=0` is the linear model of all records; writes `out/fits/` | Section 8.2's first identification | bundle | — |
| `identification_tables.jl` | the tables of a folder of identifications (classes, backbone, log, verdict) | the thesis prints no table of these for the tower | `out/fits` of `identify.jl` | — |
| `low_record_linear.jl` | the linear model of the low records, ten draws | a row of Table 8.1 | bundle | — |
| `walkthrough_identification.jl` | the first identification, draw 1, gated against the stored one | none printed by the thesis | bundle | 70 s |

`lib/`: `tw_model.jl` (assembly, mode classes), `cnm_lib.jl` (the full model's Newton midpoint step), `ball_common.jl` (the ball's
set-up), `backbone.jl` (Appendix B's backbone coefficients; no caller).

Commands as the headers give them, from the top folder (`$EX` in the headers means `examples`):

    julia --project=examples examples/tower/reduced_model.jl joint=1 letter=1
    julia --project=examples examples/tower/identify.jl p=5 masters=1 draw=1

`full_model.jl` makes the stored full-model references (the walkthrough's Hector Mine run took 20 minutes; finer steps and longer
records take hours). Run it only to remake a reference, alone on the machine.

## What does not run as it is

- Every reduction script except `model.jl` and `reduced_model.jl` reads GM14, GM10 or stored full-model runs and
  builds that are not in the data bundle.
- `full_model.jl`: the resume file keeps the step, the Newton tolerance and the record, and a run with others into the same folder
  is refused (a resume file written by an earlier version does not hold them and is resumed as it is). Its default tag
  does not match the names `score.jl` looks for, so `kinds.jl` reports this machine's runs as absent.
- `reduced_model.jl`: a stored file is never rebuilt; other masters and a share `kthr` get their own file name (`_m<masters>`,
  `_k<kthr>`), and `score.jl` reads only the default builds of masters {1 3}.
- `identification_tables.jl` copies the draws into a folder of their own; its default
  draws are 11:20, while the stored identifications are draws 1 to 10.
- `low_record_linear.jl` reports why a linear step was not accepted, and stops on a programming error.
- No script makes the printed Figures 6.5 and 6.6 (on Hector Mine), the builds without one of the two loads, or the second
  identification on Hector Mine (Figure 8.10).
