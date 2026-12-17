# clamped_beam

MORFE.jl's clamped beam, struck by a hammer: from a mesh to a reduced model with MORFE.jl's and MORFEFerrite.jl's own calls, plus the load. Not in the
thesis. One master pair, five kept slave pairs, 4 977 unknowns. Nothing in this folder reads the data bundle: the mesh and the full model's run are here.

## Run

From the top folder of the repository:

    julia --project=examples examples/clamped_beam/walkthrough.jl       two minutes
    julia --project=examples examples/clamped_beam/validate.jl          the same with its checks

| what | value |
|:--|--:|
| largest displacement at midspan (the beam is 10 thick) | 5.07 |
| relative error over five periods of the first mode, words | 0.0371 |
| the same with the load projected on the master | 0.0757 |
| in the first period, words and load projected | 0.00359 and 0.0851 |

## Files

| file | what it does | time |
|:--|:--|:--|
| `clamped_clamped_beam.msh` | the mesh, a copy of MORFEExamples/from_a_mesh_to_a_rom | |
| `model.jl` | the beam by MORFEFerrite's `mechanical_model` | |
| `loads.jl` | the hammer's force in time, the step and the length of the run | |
| `walkthrough.jl` | modes, load, build, run, comparison, step by step | 2 min |
| `validate.jl` | the walkthrough's numbers, and the part without loads against MORFE.jl's own build | 4 min |
| `full_model.jl` | the beam's own equations by the package's implicit midpoint rule; writes `full_model.csv` | 10 to 20 min |
| `full_model.csv` | that run: displacement at node 289, step 0.01 | |

The full model's own error: its run at twice the step differs from the stored one by 1.2e-3.
