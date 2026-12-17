# Which function for which task

Every task a user meets, the function that does it, and a page that shows it. The names are those the package exports unless the
module is given.

## Describe the structure

| task | function | shown in |
|:--|:--|:--|
| start from a MORFE.jl model | `NthOrderModel`, `spectrum`, `SpectralData` of MORFE.jl | [Building a model with loads](../tutorials/model_with_loads.md) |
| start from a mesh | `mechanical_model`, `build_model` of MORFEFerrite.jl | [From a mesh](../tutorials/clamped_beam.md) |
| without a MORFE.jl model: give the matrices, the nonlinear forces, the loads and the sensors | [`SparseModelOperators`](@ref) | [Getting started](../tutorials/getting_started.md) |
| a force with a fixed pattern | [`Load`](@ref)`(g)` | [Getting started](../tutorials/getting_started.md) |
| a force at a node, a surface or a point of a mesh | [`Load`](@ref)`(assembled; at, direction)` | [From a mesh](../tutorials/clamped_beam.md) |
| a sensor there | [`sensors`](@ref)`(assembled; at, direction)` | [From a mesh](../tutorials/clamped_beam.md) |
| a load that multiplies the displacement | `Load(g; G1 = G)` | [Two masses](../tutorials/two_masses.md) |
| a load that multiplies a quadratic term of the state | `Load(g; G2 = (a, b) -> …)` | [Car](../tutorials/car.md) |
| a model without nonlinear terms, with an external system | [`linear_model`](@ref) | reference |

## Build the reduced model

| task | function | shown in |
|:--|:--|:--|
| build from a MORFE.jl model, the kept slaves chosen by the package | [`parametrise`](@ref)`(model, spectral, order, loads; joint_order, max_load_letters, sensors)` | [Building a model with loads](../tutorials/model_with_loads.md) |
| read the part without loads in MORFE.jl's types | [`reduced_dynamics`](@ref), [`parametrisation`](@ref) | [Coming from MORFE.jl](from_morfe.md) |
| read the terms with loads | [`load_terms`](@ref) | [Building a model with loads](../tutorials/model_with_loads.md) |
| a mode pair from a mode shape | [`spectral_pair`](@ref)`(ops, φ)` | [Two masses](../tutorials/two_masses.md) |
| propose the kept slaves | [`kept_slaves`](@ref)`(ops, master, candidates)` | [How to choose](choosing.md) |
| check the condition for bounded convolutions | `decay_condition`, `admissible_sets` (module `StochasticParametrisationMethod`) | [How to choose](choosing.md) |
| check resonances and growing convolutions before the build | `resonance_screen` (module `StochasticParametrisationMethod`) | [What goes wrong](troubles.md) |
| count the cost of a build | [`product_parametrisation_count`](@ref) | [How to choose](choosing.md) |
| build from the package's operators | [`parametrise`](@ref)`(ops, master, kept; master_order, joint_order, max_load_letters)` | every reduction tutorial |
| store and load a build | `serialize` and `deserialize` of Julia's `Serialization` | [Tower](../tutorials/tower.md), [Blade](../tutorials/blade.md) |

## Run it

| task | function | shown in |
|:--|:--|:--|
| run under loads given as a function of time | [`integrate_product`](@ref)`(reduced, f, (t0, t1); dt)` | [Building a model with loads](../tutorials/model_with_loads.md) |
| run under loads sampled at given times | `integrate_product(reduced, t, values)` | reference |
| run under loads sampled at the ends and middles of the steps | `integrate_product(reduced, h, X)` | [Two masses](../tutorials/two_masses.md) |
| run under impacts | [`ImpactTrain`](@ref), `integrate_product(pc, h, X, hits)` | reference |
| run under Brownian loads, increments drawn exactly | [`BrownianSampler`](@ref), [`integrate_product_noise`](@ref) | reference |
| check a build in the full model's equation | [`invariance_error_residual`](@ref), [`invariance_error_cloud`](@ref) | [How to choose](choosing.md) |
| the comparison model with the load on the masters only | `load_projected` of `examples/common/ModelVariants.jl` | every reduction tutorial |

## Compare with the full model

| task | function | shown in |
|:--|:--|:--|
| integrate the full model | [`integrate_full_order`](@ref) | reference, `examples/*/full_model.jl` |
| the same with the error of its own step | [`reference_with_floor`](@ref) | reference |
| the increments of a load over each step | [`force_increments`](@ref), [`brownian_increments`](@ref) and the others of [Model and loads](../reference/model.md) | reference |

## Identify a model from records

| task | function | shown in |
|:--|:--|:--|
| the linear start | [`identify_linear_start`](@ref) | [Hammer beam](../tutorials/hammer_beam.md) |
| the masters by their share of the response | [`masters_by_share`](@ref) | [Hammer beam](../tutorials/hammer_beam.md) |
| the model to refine, with the masters you give | [`start_with_masters`](@ref) | [Hammer beam](../tutorials/hammer_beam.md) |
| refine every parameter on the free run | [`refine`](@ref) | [Hammer beam](../tutorials/hammer_beam.md) |
| run an identified model on a load | [`simulate`](@ref) | [Tower identified](../tutorials/tower_identification.md) |
| its error on a test record | [`test_error`](@ref) | [Hammer beam](../tutorials/hammer_beam.md) |
| a model of words identified by least squares | `identify` (module `MORFETransients.Identification`) | [Swimmer](../tutorials/swimmer.md) |

## Statistics without sampling

| task | function | shown in |
|:--|:--|:--|
| the mean and variance under a Brownian load, without sampling | `word_moments` (module `MORFETransients.ResponseStatistics`) | [Chain moments](../tutorials/chain_moments.md) |
| a spectral density from records, against its exact mean | `welch_density`, `expected_welch` (the same module) | [Statistics](../reference/statistics.md) |

## The series in iterated integrals

| task | function | shown in |
|:--|:--|:--|
| the iterated integrals and the shuffle product | the library `MORFETransientsWords` | [The plain-words library](../tutorials/plain_words.md) |
