# two_masses

The two masses of the example boxes of Chapters 3 and 4: two unit masses on ground springs, coupled by a spring, a cubic spring on
the first mass, and two loads (a force on mass 1, and a load that multiplies the ground spring of mass 1). One master pair, one
kept slave. The thesis's figure made here is Figure 4.10 (`fig:6-orders`, "The two masses: residual and error against the load
amplitude", Chapter 4). Nothing in this folder reads stored data.

## Run

From the top folder of the repository:

    julia --project=examples examples/two_masses/walkthrough.jl

Run time on one thread of a laptop of 2019 (one Julia process): about **17 s**, compilation included (the
script's header says about a minute).

It prints the matrices, the eigenvalues of the master and the slave, the slave's modal load g₂,₁, the 18 convolutions and their
rates, the relative error of the words and of the load projected, and three gates:

| gate | value of the measured run | compared with |
|:--|--:|:--|
| imaginary part of the slave's modal load | −0.2042093 | −0.2042, printed by the thesis (`\tmbB`, Example 3.4) |
| relative error of the words | 0.002098 | 0.0021, a point of the unnumbered figure of Example 4.11 (not printed as a number) |
| relative error with the load projected | 0.3614 | 0.36, a point of the same figure (not printed as a number) |

It writes `examples/two_masses/out/walkthrough/two_masses.csv` and, with Python (numpy, matplotlib; `PYTHON` names another
python), `two_masses_load.pdf`, `two_masses_response.pdf` and `two_masses_error.pdf` beside it. A FAIL is printed, not raised:
read the GATE lines.

## Scripts

| file | what it does | thesis number | data | time |
|:--|:--|:--|:--|:--|
| `model.jl` | the two masses as the package's operators; the master (in-phase) and slave (out-of-phase) spectral pairs | Examples of Chapters 3 and 4 | none | — |
| `loads.jl` | the two smooth pulses (A1 = 0.2, A2 = 0.4) scaled by the size ε; three master periods at step 0.01 | the loads of Figure 4.10 | none | — |
| `full_model.jl` | the full model by the classical Runge-Kutta rule at h/m | the reference of Figure 4.10 | none | — |
| `reduced_model.jl` | `build(P)`: the words model with master order = joint order = letter order = P, fields kept for the invariance residual | Figure 4.10 | none | — |
| `score.jl` | invariance residual and error against ε for joint orders 1, 2, 3; prints the slopes; writes `out/r1a_two_masses.csv` | the data of Figure 4.10 (slopes 1, 2, 3); printed, not gated | none | — |
| `orders_one_at_a_time.jl` | the two orders of Figure 4.10 varied one at a time (start amplitude, then load size); writes `orders_one_at_a_time.csv`, `orders_slopes.csv` | no thesis number (cited by the site's page "How to choose masters, kept slaves and orders") | none | — |
| `load_missing_master.jl` | a load of shape (1, −1) that does not reach the master, impulse sizes by bisection on the full model; writes `three_letters_*.csv` | no thesis number | none | — |
| `walkthrough.jl` | the method on this structure, step by step | `\tmbB` (Example 3.4) | none | 17 s |

Commands, from the top folder:

    julia --project=examples examples/two_masses/score.jl
    julia --project=examples examples/two_masses/orders_one_at_a_time.jl out=examples/two_masses/out/orders
    julia --project=examples examples/two_masses/load_missing_master.jl out=examples/two_masses/out/missing_master

The headers write these as `julia --project="$EX" ...`; `$EX` is not defined anywhere: use `--project=examples` as above.

## What does not run as it is

- `orders_one_at_a_time.jl` and `load_missing_master.jl` need `out=<folder>`: without it they stop with "Collection is empty",
  which does not name the missing argument.
- Nothing else; `score.jl` gates nothing (it prints the slopes beside no threshold).

Notes: the record length `T` in `loads.jl` holds three master periods, not one. The full model's Runge-Kutta loop is written
three times (`full_model.jl`, `orders_one_at_a_time.jl`, `load_missing_master.jl`).
