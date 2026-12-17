# Model and loads

```@meta
CurrentModule = MORFETransients
```

The structure, its loads and its sensors, and the histories of the loads. Tutorial: [Getting started](../tutorials/getting_started.md).
Thesis: Sections 3.1 and 4.1.

## The structure

```@docs
SparseModelOperators
MORFETransients.StochasticParametrisationMethod.ModelOperators
Load
sensors
linear_model
MORFETransients.StochasticModel.is_noop_term
MORFETransients.StochasticParametrisationMethod.NthOrderModelOperators
```

## What a build reads from the operators

The functions every [`MORFETransients.StochasticParametrisationMethod.ModelOperators`](@ref) provides: the matrices
``\mathbf A_k`` applied to vectors, the factorisations of ``\mathbf L(s)``, the internal force on given vectors, the load vectors and
the sensors (the three operators of the thesis, Section 5.2). A new kind of model implements these. They are exported by the
module `MORFETransients.StochasticParametrisationMethod`, not by the package.

```@docs
MORFETransients.StochasticParametrisationMethod.model_dofs
MORFETransients.StochasticParametrisationMethod.linear_mul
MORFETransients.StochasticParametrisationMethod.linear_tmul
MORFETransients.StochasticParametrisationMethod.partial_sum_mul
MORFETransients.StochasticParametrisationMethod.partial_sum_tmul
MORFETransients.StochasticParametrisationMethod.mass_mul
MORFETransients.StochasticParametrisationMethod.damping_mul
MORFETransients.StochasticParametrisationMethod.stiffness_mul
MORFETransients.StochasticParametrisationMethod.dynamic_stiffness
MORFETransients.StochasticParametrisationMethod.stiffness_shift
MORFETransients.StochasticParametrisationMethod.force2
MORFETransients.StochasticParametrisationMethod.force3
apply_term!
MORFETransients.StochasticParametrisationMethod.model_load
MORFETransients.StochasticParametrisationMethod.model_sensors
MORFETransients.StochasticParametrisationMethod.multiplies_state
MORFETransients.StochasticParametrisationMethod.load_state_part
MORFETransients.StochasticParametrisationMethod.load_force2
MORFETransients.StochasticParametrisationMethod.load_force3
MORFETransients.StochasticParametrisationMethod.threadsafe_operators
```

## The full model with its loads as letters

The model the full-order reference integrates, in Stratonovich form, and the external systems that can drive it (a filtered load).

```@docs
StochasticFullOrderModel
LoadContribution
StochasticExternalSystem
external_sde
external_drift
external_diffusion
LOAD_SCALE_SYSTEM
load_scale_channel
model_order
model_dimension
external_system_size
load_count
deterministic_model
load_contribution
evaluate_load_force_terms!
MORFETransients.StochasticModel.max_degree
MORFETransients.StochasticModel.load_scale_coordinate
MORFETransients.StochasticModel.row_scale_coordinates
MORFETransients.StochasticModel.row_scale_factors
MORFETransients.StochasticModel.external_ou_step!
```

## Load histories as increments

The increments of a load over each step, for the full-order reference.

```@docs
brownian_increments
stored_increments
force_increments
harmonic_force_increments
step_force_increments
gaussian_force_increments
rectangular_force_increments
MORFETransients.Drivers.path_increments
MORFETransients.Drivers.triangular_force_increments
```

## The swimmer's equations

The three-link swimmer of the thesis (Chapter 7, the example box of the identification) in the module
`MORFETransients.ExampleModels`: its model to second order in the joint angles as operators of the package, with the two
torques as two loads, and its full equations for checks. The package does not re-export them: write
`using MORFETransients.ExampleModels`.

```@docs
MORFETransients.ExampleModels.swimmer_model
MORFETransients.ExampleModels.swimmer_resistance
MORFETransients.ExampleModels.swimmer_full_rhs
```
