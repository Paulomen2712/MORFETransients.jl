# electrode_beam

Identification of a micro-beam over an electrode, driven by the voltage, with the masters declared: the linear start, the masters
by their share of the response, the joint refinement, the test errors on held-out records. **The thesis does not show this
example** (it was Section 8.2 of an earlier draft).

| script | what it does | time (one thread) |
|:--|:--|--:|
| `loads.jl` | the stored records with their split (training, validation, test) and class | — |
| `identify.jl` | one fit: `p` pairs in the linear start, `masters` masters, draw `draw`, at most `cap` evaluations per parameter | under a minute |
| `identification_tables.jl` | the tables of a folder of fits (`fits=stored`: the stored ten draws) | seconds |
| `declared_histories.jl` | the histories the earlier draft's figures drew, from the stored fits (each test error recomputed equals the stored one) | under a minute |
| `acquisition_noise.jl` | the 1 % sensor noise of the records, as the Python fits read it | seconds |

The stored records and fits it reads (15 MB) are not in the data bundle. With them under
`$MORFE_THESIS_DATA/electrode_beam/fixtures/`, run from this folder:

    julia --project=.. identify.jl p=1 masters=1 draw=1 cap=240
    julia --project=.. identification_tables.jl fits=stored

A fit made now does not repeat the stored one. The stored fits were made by an earlier script, which ran the
refinement once; `identify.jl` refines a second time from where the first stopped. With this script, draw 1 with `p=1 masters=1
cap=240` gave master [1], 8 parameters, train loss 0.0187 after 152 evaluations (its first refinement 0.0323 after 22), where the
stored fit has train loss 0.0323 after 44. The tables and histories read the stored fits.
