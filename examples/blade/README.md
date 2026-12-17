# blade

The turbine blade of Section 6.4 (Turbine blade under pressure loads): a thin, twisted titanium blade, 1.006 m long, clamped at its
root, 8 910 free displacements on quadratic prisms, Saint Venant-Kirchhoff material, mass damping C = αM, a pressure on one face.
The thesis's items: Table 6.3 and Figure 6.9 (set-up, Section 6.4.1), the choice of masters (Section 6.4.2), the pulses of
decreasing length (Section 6.4.3, Figures 6.10 and 6.11) and the random pressure (Section 6.4.4, Figures 6.12 and 6.13). Units: m,
N, s.

## Run

From the top folder of the repository (the stored data download by themselves at the first run):

    julia --project=examples examples/blade/walkthrough.jl              # build=yes makes the build again instead of loading it

Run time on one thread of a laptop of 2019 (one Julia process): about **65 s**, compilation included, with
the stored build loaded.

It prints the mesh's set-up and its checks (K and M against the exported matrices, the pressure pattern, the gradient forces against
the package's prism terms), 28 modes against the stored frequencies, the first flapwise frequency (11.6 Hz), the pulse (peak 7447.8
Pa, 16 master periods at 400 steps per period), the masters FE 1, 3, 2 and the kept slaves 5, 6, 7, 8, 23, 26, the build (6 master
coordinates, 420 convolutions), the largest tip displacement (full model 41.36 mm, words 41.29 mm), the relative error with the load
projected (0.0103), and one gate: the words' error with three master pairs, 0.0016825 against 0.0017, which the thesis prints
(`\sEBladePFullWThree`, Section 6.4.2). It writes `examples/blade/out/walkthrough/blade.csv` and, with Python, `blade_load.pdf`,
`blade_response.pdf`, `blade_error.pdf`.

**Data.** The walkthrough reads 11 files of the data bundle: the exported K and M, the pressure
pattern and modes, the stored full-model run of the one-period pulse, and the stored build `blade_m1-3-2_60a2b4e.jls`. The
bundle is the folder named by `MORFE_THESIS_DATA` if that is set, else `examples/data/` if it exists, else it is downloaded
once (`common/ThesisData.jl`); `examples/data_files.txt` lists the files. The blade's scripts set `MORFE_DATA` themselves from it: do not set `MORFE_DATA` by hand. The mesh itself
(`setup/blade/blade_2.mphtxt`) is in the repository.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `model.jl` | the full mesh model and one step of its implicit midpoint rule (modified Newton on the assembled tangent) | Table 6.3, Figure 6.9 | none (the mesh is in `setup/`) | — |
| `loads.jl` | `pulse_pressure` (raised-cosine pulse) and `sines_pressure` (a sum of cosines, ramped in over the first period) | the loads of Section 6.4 | a sines file for `sines_pressure`: not in the bundle | — |
| `full_model.jl` | the full model from rest under a pulse or a sines file; writes `out/pulse/<tag>/obs.csv`, state to resume | makes the stored references of Section 6.4 | none for a pulse | hours |
| `joint_orders.jl` | the three-pair model at joint orders 1, 2, 3 on four stored pulses; also the walkthrough's record reader | no number printed by the thesis | three of the four records and the twins: not in the bundle | — |
| `series.jl` | the tip histories and errors on the eight records, masters {1}, {1 3}, {1 3 2}, {1 3 2 5} as words, one letter and load projected, beside static condensation (4, 8 modes) and plain Galerkin (4 modes) | the data of Figure 6.10; Figure 6.11 uses an extrapolated reference that this script does not compute | stored builds and records: not in the bundle | — |
| `fourth_pair.jl` | why a fourth master pair raises the error: the stored errors 1.68254e-3 and 1.61537e-2, then diagnosis checks 2 to 5d | "ninefold", Section 6.4.2 (`\sEBladePFullWThree`, `\sEBladePFullWFour`) | stored builds, linear run: not in the bundle | — |
| `cost_points.jl` | errors and online times of the blade's models (pruned), static condensation and plain Galerkin on 1 to 16 modes | the blade's points of Figure 6.22 (Section 6.6.2), under an earlier figure name | stored builds: not in the bundle | `only=timing` needs a quiet machine |
| `linear_score.jl` | the linear full model (load × 1e-5) on the eight records against the stored nonlinear records | no figure (a remark of Section 6.4 on the linear model) | stored records: not in the bundle | six full-model runs: about 80 min (header) |
| `walkthrough.jl` | the method on the blade, stored build, one run against the stored full model | `\sEBladePFullWThree` | bundle | 65 s |

`lib/`: `blade_case.jl` (the blade as the package's operators; constants `BLADE_ALPHA`, `BLADE_T1`, `BLADE_P0`, `BLADE_KERNEL`),
`blade_common.jl` (the mesh-level blade), and `backbone.jl`, `csvio.jl`, `free_analysis.jl`, of which only `csv_write` is called.
`setup/`: the COMSOL mesh, the FE case `blade/setup/blade.jl`, `SurfaceLoads.jl` (used), `RecordedDrivers.jl`, `logging.jl` and
`word_families.jl` (not called), and a stored run configuration `blade/solve/mode_1_order_7_cnf/config.jl`.

Commands as the headers give them, from the top folder (`$EX` in the headers means `examples`):

    julia --project=examples examples/blade/fourth_pair.jl
    julia --project=examples examples/blade/full_model.jl p0=14913.488661612775 tp=0.25 npt=400 periods=6.25 steps=20

`full_model.jl` makes the stored full-model references on 8 910 unknowns and takes hours per record; `steps=20` stops after twenty
steps, a short check. Run a whole record only to remake a reference, alone on the machine.

## What does not run as it is

- Every script except the walkthrough, `model.jl`, `loads.jl`'s pulse and `full_model.jl` for a pulse reads stored builds, records
  or runs that are not in the data bundle (the other builds of `mc_master_curves`, the seven other records and their twins,
  `day_2026-12-02`).
- `full_model.jl` calls `exit(2)` or `exit(3)` on a failed step: `linear_score.jl`'s `runs()`, which calls it six times, ends at
  the first failure.
- `joint_orders.jl` appends to `blade_joint_errors.csv`: running the same joint order twice scores it twice.
- `cost_points.jl`'s timing waits for other Julia processes with the Windows command `tasklist`; elsewhere the wait is skipped
  silently. It chooses each model's pruning tolerance by the error on the same record it scores.
- `setup/blade/setup/word_families.jl`: its two functions call `MORFETransients.Words.letters`, which does not exist
  (UndefVarError if called; nothing calls them).
- `lib/blade_case.jl` with `PCDEV=1` includes `lib/pcdev.jl`, which is not in the folder.
