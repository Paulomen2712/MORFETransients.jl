# axial_beam

A clamped beam on a mesh under a pulsating axial force and a small lateral impact: a load that multiplies the state, on a
structure of 4 998 degrees of freedom, with the reduced model scored against static condensation and plain Galerkin. **The thesis
does not show this example** (it was the limitations paragraph of an earlier draft; the section numbers in the scripts' headers
are that draft's).

| script | what it does | time (one thread) |
|:--|:--|--:|
| `model.jl` | the beam, its stored modes and the buckling load; included by the others | — |
| `loads.jl` | the five records (axial level, frequency, impact time and size) | — |
| `reduced_model.jl` | the kept slaves by the package's rule on 40 to 640 candidate modes, the build (two letters, p = q = 3), the check on record 1 | 2 to 3 min |
| `score.jl` | the five records: words, one letter, the load projected, static condensation and plain Galerkin on 4 and 8 modes | about 1 min |
| `full_model.jl` | the full model on one record (implicit midpoint); `steps=400` stops after one master period (of ten) | about 45 s per period; 7 to 8 min per record |

The stored modes and full-model runs it reads (54 MB) are not in the data bundle. With them under
`$MORFE_THESIS_DATA/axial_beam/fixtures/`, run from this folder:

    julia --project=.. reduced_model.jl
    julia --project=.. score.jl
    julia --project=.. full_model.jl record=1 npt=400 steps=400 out=out/gate_fom

Checked: the three commands above run; their numbers agree with the stored ones to 1.3e-7
relative (each error against the full model), and the full model's first period with the stored run to 5e-10.
