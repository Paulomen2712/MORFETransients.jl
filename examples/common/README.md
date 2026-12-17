# common

What the examples share: where the stored data are, the gates and plots of the walkthroughs, the error measure, the comparison
models of Section 6.1 (Models and error measures), the operators of a mesh, the identification with declared masters of Chapter 7
and its tables, and readers of stored records. **No walkthrough and no thesis number of its own**: the files are included by the
examples' scripts. One file is a script (`time_letter_count.jl`).

## The data bundle (`ThesisData.jl`)

Records, meshes, stored builds and stored full-model runs are too large for the repository; they come as one data bundle
with the examples' names in it (`arch/`, `blade/`, `tower/`, ...).

- `thesis_data(parts...)` is the path `joinpath(root, parts...)`. `root` is the folder named by the environment variable
  `MORFE_THESIS_DATA` if it is set, else `examples/data/` if it exists, else the artifact `morfetransients_data` of
  `examples/Artifacts.toml`, which Julia downloads once, at the first use, and checks against its hash.
- `need_thesis_data(@__FILE__)`, at the top of a walkthrough that reads stored data, reads `examples/data_files.txt` (one line per
  file: `<walkthrough> <file relative to the bundle>`) and turns to the artifact if a file is missing in the chosen folder. It stops
  with one sentence only if the download fails.
- `examples/tools/make_data_artifact.jl` packs the bundle for a release and writes `examples/Artifacts.toml`.

The bundle holds the files the walkthroughs read and no others: most scripts that are not walkthroughs read stored files outside
it (each folder's README says which).

## Files

| file | what it is for | included by | thesis |
|:--|:--|:--|:--|
| `ThesisData.jl` | `thesis_data`, `need_thesis_data` (above) | every example, `Walkthrough.jl` | — |
| `Walkthrough.jl` | `gate` (prints a value beside the stored one and PASS or FAIL: equal after rounding to `digits` significant digits), `write_record` (one CSV of a run), `draw` (the three plots) | the walkthroughs | — |
| `draw_walkthrough.py`, `thesis_style.py`, `thesis.mplstyle` | the three plots of a walkthrough's CSV (`<name>_load`, `_response`, `_error`, PDF and PNG) in the thesis's plot style; need numpy and matplotlib | `Walkthrough.jl` | the plot style of the thesis |
| `Errors.jl` | `relative_l2`, `relative_l2_common`: ‖y − r‖₂ / ‖r‖₂ | `Walkthrough.jl`, car, tower, axial beam | the error of Section 6.1 |
| `ModelVariants.jl` | `load_projected`, `projection_of`, `one_letter_of`: models made from one build without building again | walkthroughs, tower, blade, arch, axial beam | the load projected of Section 6.1 |
| `Galerkin.jl` | plain Galerkin and static condensation on a mesh's eigenmodes | blade, tower, axial beam | the baselines of Section 6.1 and Appendix B |
| `MeshOperators.jl` | the package's operators from a MORFEFerrite model: the SVK forces through a gradient operator | arch, blade, tower, axial beam | Section 2.2 |
| `BaseExcitation.jl` | support excitation in absolute coordinates; only `base_partition` is used | tower | — |
| `IdentifyDeclaredMasters.jl` | one identification of one draw with the masters declared: the draw, the linear start, the masters by share, the refinement, the test errors | hammer beam, tower, electrode beam | Chapter 7's workflow |
| `IdentificationTables.jl` | the tables and the verdict of a folder of identifications | hammer beam, tower, electrode beam | — |
| `DeclaredHistories.jl` | histories of the median draw, laid out as figure files of an earlier draft and compared with them at 1e-6 | hammer beam, tower, electrode beam | an earlier draft's figures |
| `RecordFiles.jl` | readers of stored identification records and manifests, `writecsv` | the identification examples | Chapters 7 and 8 |
| `NumpyRandom.jl` | numpy's `default_rng` (SeedSequence and PCG64) bit for bit, so that Julia draws the Python scripts' numbers | car, chains, hammer beam | the car's roads |
| `FigureMetrics.jl` | figure metrics of an earlier version (1 746 lines) | no example; only the library's tests | none |

## Scripts

| file | what it does | thesis number | data |
|:--|:--|:--|:--|
| `time_letter_count.jl` | how many time letters the unsummed series of Chapter 4 would need on the arch, tower and blade meshes | no thesis number (the documentation's plain-words page quotes its tower numbers) | the example's model (`example=arch\|tower\|blade`) |

Commands as the headers give them, from the top folder (`$EX` in the headers means `examples`):

    julia --project=examples examples/common/time_letter_count.jl example=tower out=examples/common/out

## What does not work as it is

- `ThesisData.jl`: a download that fails calls `exit(1)`; from the REPL this ends the session.
- `Walkthrough.jl`: a FAIL is printed only; the walkthrough still ends normally, so read the GATE lines. Equality after rounding is not
  a tolerance (two values 8 % apart can pass, two 0.2 % apart can fail). The plots use `python3` unless `PYTHON` is set.
- `IdentificationTables.jl` takes the number of draws from the folder and asks nine tenths of them to pass (9 of 10, 27 of 30 as
  Chapter 8 states); `draws` and `passes` are keywords.
- `IdentifyDeclaredMasters.jl` uses neither the damping bound nor the choice of masters on validation records (the package has
  them: `bound_master_damping`, `choose_on_validation`), and the thirty draws' pool of 28 records is not in the bundle: Chapter 8's
  thirty-draw results cannot be remade from the release.
- `FigureMetrics.jl` is called by no example (the library's tests use it); it imports a private helper of
  MORFETransientsWords.
- `Galerkin.jl` uses the constant `SPM`, which the including file must define.
