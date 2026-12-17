# Examples

The structures of the thesis, one folder each. `walkthrough.jl` is the place to start; the other files are the functions it calls and
the scripts that made the thesis's results. `common/` holds what the examples share.

Set up once, from the top of the repository (`--data` also downloads the stored data now), then run a walkthrough:

    julia examples/setup.jl
    julia --project=examples examples/two_masses/walkthrough.jl

A walkthrough prints each number beside the one the thesis prints (GATE … PASS or FAIL), writes the run to
`examples/<name>/out/walkthrough/` as a CSV, and draws three plots from it: the load, the responses (whole record and a zoom), and each
model's error in time. The plots need Python with numpy and matplotlib; the environment variable `PYTHON` names another python.

| walkthrough | what it shows | gate | time | data |
|:--|:--|:--|--:|:--|
| `two_masses/walkthrough.jl` | the method on the smallest structure: one master, one kept slave, a force and a load on a spring | the slave's modal load; relative error 0.0021 | 20 s | none |
| `clamped_beam/walkthrough.jl` | from a mesh to a reduced model: MORFE.jl's clamped beam struck by a hammer, with MORFE.jl's own calls | relative error 0.0371, over the first period 0.0036 | 2 min | none |
| `car/walkthrough.jl` | a quarter car on random roads: the reduced model keeps the wheel's own band, which the projected load loses | power in that band, 1.004 of the full car's over 50 roads | 2.5 min (one road, `roads=1`: less) | none |
| `arch/walkthrough.jl` | a shallow arch under a short pulse at its crown; three master pairs, built in the script | relative error 0.0020 | 2.5 min | 31 MB |
| `tower/walkthrough.jl` | a model of a television tower under a recorded earthquake, horizontal and vertical motion at once; stored build | relative errors 0.0013 (tip drift) and 0.048 (base shear) | 70 s | 15 MB |
| `blade/walkthrough.jl` | a twisted turbine blade under a pressure pulse; three master pairs, stored build (`build=yes` makes it) | relative error 0.0017 | 70 s | 32 MB |
| `swimmer/walkthrough.jl` | identification: a swimmer of three links seen by two sensors; the joint's rates come out of the records | the two rates, −0.997 and −2.352 per stroke period | 50 s | 2.4 MB |
| `hammer_beam/walkthrough.jl` | identification: a beam struck by a hammer, four master pairs fitted to three velocity records | the stored fit's four test errors | 2 min | 2.3 MB |
| `tower/walkthrough_identification.jl` | identification: the tower from records of random motions, tested on earthquakes | the stored fit's 15 test errors | 1.5 min | 8 MB |
| `chains/walkthrough.jl` | the mean and the variance of a chain of six masses under a random load that multiplies the state, without sampling, against sampled paths | mean shift −0.00031 and variance 0.000326 of the tip at five master periods | 1 min | none |

The setup compiles the package and installs the versions the examples were tested with, from `examples/Manifest.toml`,
in about ten minutes and 0.5 GB of disk.

**Data.** Records, meshes, matrices and stored runs of the full models are too large for the repository. They are one data bundle
(a download of 27 MB, 92 MB unpacked) that Julia downloads by itself the first time a walkthrough asks for it, and keeps. To use a
copy of your own, unpack it into `examples/data`, or set the environment variable `MORFE_THESIS_DATA` to its folder.
`data_files.txt` lists the files each walkthrough reads. Without Python a walkthrough prints one line and goes on without its plots.

**Memory and time.** The times are for one thread of a laptop of 2019 (Intel, 8 GB) and include Julia's compilation. No walkthrough runs a full
model on a mesh: those take from twenty minutes to hours, so the stored runs are loaded. Where a build takes long, the stored one is
loaded too; the script shows the call that makes it.

The other scripts of `chains` run from the release and read no stored data. `axial_beam` and
`electrode_beam` have no walkthrough; their scripts read stored runs of the thesis that are not in the data bundle.

| script | what it made | runs from the release |
|:--|:--|:--|
| `chains/chain_blocks.jl` | the number and size of the coefficients of the six-mass chain, per degree and number of load letters | yes, under a minute |
| `chains/word_form_two_loads.jl` | the product form against the series written word by word, two loads of which one multiplies the state (Appendix D) | yes, under a minute |
| `chains/brownian_step.jl` | the exact covariance of one step of the one-letter convolutions under a Brownian load, against the package's sampler | yes, under a minute |
| `axial_beam/model.jl` | the clamped beam under a pulsating axial force (not in the thesis; a load that multiplies the state) | needs the thesis's stored modes |
| `axial_beam/loads.jl` | the five records of that section | needs the thesis's stored full-model runs |
| `axial_beam/full_model.jl` | the full model's run of each record | needs the thesis's stored modes; hours per record |
| `axial_beam/reduced_model.jl` | the reduced model's build and its check on record 1 | needs the thesis's stored modes and runs |
| `axial_beam/score.jl` | the scores of the five records and the series of the figures | needs the thesis's stored build and runs |
| `electrode_beam/loads.jl` | the records of a beam over an electrode driven by a voltage (an identification example of an earlier draft, not in the thesis) | needs the stored records |
| `electrode_beam/identify.jl` | the fits of that beam with declared masters | needs the stored records |
| `electrode_beam/acquisition_noise.jl` | the 1 % sensor noise of its records | needs the stored records |
| `electrode_beam/identification_tables.jl` | the tables of its fits | needs the stored fits |
| `electrode_beam/declared_histories.jl` | the histories its figures drew | needs the stored fits |

## The exported names

| exported name | in one line | where the thesis defines it |
|:--|:--|:--|
| `SparseModelOperators` | a structure's operators: sparse M, C, K, the quadratic and cubic forces, the loads and the sensors | Sections 3.1, 5.2 |
| `linear_model` | a model without nonlinear terms, with its external variables | Section 3.1 |
| `Load` | the load operator of one letter: where a load acts, and how it multiplies the state | Section 4.1 |
| `SpectralPair`, `spectral_pair` | one eigenpair of the structure, a master or a slave of the build | Section 5.2 |
| `kept_slaves` | the slaves kept with their convolutions, chosen from the operators and the loads alone | Sections 4.4, 4.5 |
| `parametrise`, `ProductParametrisation` | the build: the coefficients of the masters' and slaves' functions of the masters and the loads | Sections 4.3 to 4.5, 5.2, 5.3 |
| `product_parametrisation_count` | the cost of a build, counted before building | Section 5.2 |
| `integrate_product` | the reduced model online: from a load history to the response | Section 5.4 |
| `ImpactTrain` | a train of impacts, each an exact jump of the reduced state | Section 5.4, Appendix D |
| `BrownianSampler`, `integrate_product_noise` | the reduced model under Brownian loads, each step's increments drawn exactly | Sections 4.1, 5.4 |
| `invariance_error_residual`, `invariance_error_cloud` | how well the build satisfies the invariance equation on its own model | Sections 3.5, 4.6 |
| `integrate_full_order` | the full model, integrated by the implicit midpoint rule | Section 2.2 |
| `reference_with_floor` | the full model's run with the error of its own step measured | Appendix C |
| `StochasticFullOrderModel`, `LoadContribution`, `load_contribution`, `evaluate_load_force_terms!` | the full model with its loads as letters, in Stratonovich form | Section 4.1 |
| `StochasticExternalSystem`, `external_sde`, `external_drift`, `external_diffusion`, `LOAD_SCALE_SYSTEM`, `load_scale_channel` | external variables driven by their own equation, such as a filtered load | Sections 3.1, 4.1 |
| `model_order`, `model_dimension`, `external_system_size`, `load_count`, `deterministic_model` | what a model is made of: its order in time, its size, its external variables, its loads | Sections 3.1, 4.1 |
| `brownian_increments`, `stored_increments`, `force_increments`, `harmonic_force_increments`, `step_force_increments`, `gaussian_force_increments`, `rectangular_force_increments` | the increments of a load over each step: Brownian, stored, or a given force | Section 4.1 |
| `read_convolution_fixture` | reads a folder of stored arrays | — |
| `identify_linear_start`, `masters_by_share`, `start_with_masters`, `refine`, `with_master`, `backbone_rows` | the identification with declared masters: the linear start, the masters by their share of the response, the joint refinement, the backbones | Section 7.3 |
| `simulate`, `simulation_loss`, `sensor_weights`, `test_error` | a fitted model run free on a record, its loss and its error | Section 7.2 |
| `predict`, `svd_masters`, `delay_hankel`, `least_squares_start`, `solve_least_squares` | the least-squares helpers of the identification: the master subspace, the delay coordinates, the start state | Section 7.3 |
