# arch

The shallow arch of Section 6.5 (Shallow arch under short pulses): 1 000 mm span, 10 mm thick, rise 30 mm, clamped at both ends,
120 hexahedra of 27 nodes, 4 977 free displacements, Saint Venant-Kirchhoff material, a force pulse at the crown. The model is
assembled with MORFEFerrite and checked against the stored matrices. The thesis's items: Figure 6.14 and Table 6.4 (model and
set-up, Section 6.5.1) and the pulse response under Rayleigh damping (Section 6.5.2). Units: mm, N, ms.

## Run

From the top folder of the repository (the stored data download by themselves at the first run):

    julia --project=examples examples/arch/walkthrough.jl

Run time on one thread of a laptop of 2019 (one Julia process): about **135 s**, compilation included (the
script's header says about five minutes). The build is made in the script: masters FE 3, 4 and 8, the kept slaves 12, 15, 21, 25,
29 and 30, master order 3, joint order 3, at most two load letters (71 s and 1.86 GB peak memory in that run).

It prints the assembly's check against the stored K and M, the 30 modes against the stored frequencies, mode 3 at 283.3 Hz, two
warnings of the package's pre-build screen (mode 2 near three times the master's frequency; shifts near a kept slave's eigenvalue:
expected), the build (6 master coordinates, 420 convolutions), the largest crown displacement (full model 9.973 mm, words 9.985 mm),
the relative error with the load projected (0.0158), and one gate: the words' error with three master pairs, 0.0020063 against
0.002. That 0.002 is the error against the stored full model **at the same step** (T_m/400), stored in the thesis's numbers as
`\sEArchRayhitHighhThree`; the text of Section 6.5.2 prints 1.4e-3 (`\sEvArRayWC`), against the finer T_m/1600 reference.
It writes `examples/arch/out/walkthrough/arch.csv` and, with Python, `arch_load.pdf`, `arch_response.pdf`, `arch_error.pdf`.

**Data.** The walkthrough reads 20 files of the data bundle: the stored matrices, mesh and modes
(`arch/fixtures/investigations/mesh_chart_port_2026-11-13/`) and the full model's Rayleigh run at 0.8 h
(`night_2026-11-22/runs/f3_arch/fom_rayleigh_L0.8.csv`). The
bundle is the folder named by `MORFE_THESIS_DATA` if that is set, else `examples/data/` if it exists, else it is downloaded
once (`common/ThesisData.jl`); `examples/data_files.txt` lists the files.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `model.jl` | `arch_model()`: assembly, check against the stored matrices, 30 modes, the crown load and readout | Figure 6.14, Table 6.4 | bundle | — |
| `loads.jl` | the crown pulse (half sine of 0.1 T_m from 0.5 T_m) and the readers of the stored records | Section 6.5 | the mass-damped records: not in the bundle | — |
| `score.jl` | `window_error` (relative L2 from 0.5 T_m on) and `stored_rayleigh_full`; `main` scores stored joint-order files | the error of Section 6.5 | Rayleigh run at 0.8 h: bundle; others not | — |
| `reduced_model.jl` | `build` (used by the walkthrough); `main`: words and load projected at 0.2, 0.4, 0.8 h, Rayleigh damping, writes `out/arch_words_*_crown.csv` | the runs of Section 6.5.2 | `levels=0.8`: bundle; 0.2 and 0.4: not in the bundle | — |
| `joint_orders.jl` | the three-pair model at joint orders 1, 2, 3 at the three levels, scored against stored finer references | no number printed by the thesis identified here | stored references (`pc_results_2026-12-02/R2`): not in the bundle | — |
| `full_model.jl` | the full model by the implicit midpoint rule (chord Newton on the undeformed matrix), after a one-period gate against a stored record; resumable | makes the stored references of Section 6.5 | `damping=rayleigh level=0.8`: bundle; the default mass damping: not in the bundle | hours |
| `walkthrough.jl` | the method on the arch, one build, one run against the stored full model | 0.002 = `\sEArchRayhitHighhThree` | bundle | 135 s |

Commands as the headers give them, from the top folder (`$EX` in the headers means `examples`):

    julia --project=examples examples/arch/reduced_model.jl masters=3,4,8 joint=3 levels=0.8
    julia --project=examples examples/arch/full_model.jl level=0.8 periods=10 npt=1600 damping=rayleigh gateonly=true

`full_model.jl` makes the stored full-model references: a run of ten master periods at T_m/1600 on 4 977 unknowns takes hours. Run
it only to remake a reference, alone on the machine; `gateonly=true` stops after the one-period gate.

## What does not run as it is

- `full_model.jl`: `npt` must be a multiple of 400 (the crown is written on the T1/400 grid); another value is refused with a
  sentence. A non-converged Newton step is kept without an error. Levels other than 0.2, 0.4 and 0.8 h have no stored record
  and are refused by `level_name` in `loads.jl`.
- `score.jl`'s `main` looks for `arch_joint_*` files; `reduced_model.jl` writes `arch_words_*`.
- `joint_orders.jl` scores 0.2 h and 0.4 h against T_m/800 references, while the thesis's reference is T_m/1600; it assembles the
  whole model again for every joint order.
- No script here makes Sections 6.5.3 (antisymmetric load), 6.5.4 (long record: its `long_record.jl` is missing), 6.5.5 (white-noise
  force) or Figure 6.16 (frequency against amplitude).
