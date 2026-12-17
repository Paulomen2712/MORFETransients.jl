"""
Module `Identification`: the identified model of Chapter 7 of the thesis, from records of the loads and the sensors.

A model of the same form as the reduced model, identified from records: the identified model is simulated from rest along the
loads of a record, and the readings never correct it. Its identification follows the steps of Section 7.3 of the thesis
(`identify`); the thesis's results declare the masters ([`identify_linear_start`](@ref), [`start_with_masters`](@ref),
[`refine`](@ref)).

| File | Contents |
|:-----|:---------|
| `Kernel/LeastSquares.jl` | `solve_least_squares`: unit-norm columns, pivoted QR, a ridge chosen by GCV |
| `Kernel/Masters.jl` | `svd_masters`, `delay_hankel`, `least_squares_start` |
| `DeclaredMasters/IdentifiedModel.jl` | the identified model: `WordSpec`, `IdentificationBlock`, `IdentifiedModel`, `simulate`, `predict` |
| `DeclaredMasters/IdentificationLoss.jl` | the loss of the simulated output, Levenberg–Marquardt, one stage, `refine`, `with_master` |
| `DeclaredMasters/LinearStage.jl` | the delay rule, `identify_linear_part`, `split_test`, trimming, the linear model |
| `DeclaredMasters/ReadoutStage.jl` | the readout candidates, `TruncationSpec`, the nested specifications, `keep_block` |
| `DeclaredMasters/Identify.jl` | `identify`, `test_error`, `backbone` |
| `DeclaredMasters/DeclaredMasters.jl` | the identification with declared masters: `identify_linear_start`, `masters_by_share`, `start_with_masters` |
| `DeclaredMasters/DampingBound.jl` | the rules of Chapter 8 used by no default route: `master_amplitudes`, `bound_master_damping`, `choose_on_validation` |
"""
module Identification

using LinearAlgebra: ColumnNorm, I, norm, qr, qr!, svd, svdvals, Diagonal, diag
using MORFE.Multiindices: all_multiindices_up_to

export solve_least_squares, svd_masters, least_squares_start, delay_hankel, predict,
       IdentifiedModel, WordSpec, IdentificationBlock, simulate, simulation_loss,
       master_amplitudes, bound_master_damping, choose_on_validation,
       record_losses, sensor_weights, identify_linear_part,
       split_test, trim_samples, trim_fraction, identify, test_error, delay_rule,
       default_candidates, keep_block, backbone,
       linear_part, one_step_residual, TruncationSpec, spec_candidates,
       refine, with_master, identify_linear_start, masters_by_share, start_with_masters,
       backbone_rows

include("Kernel/LeastSquares.jl")
include("Kernel/Masters.jl")
include("DeclaredMasters/IdentifiedModel.jl")
include("DeclaredMasters/IdentificationLoss.jl")
include("DeclaredMasters/LinearStage.jl")
include("DeclaredMasters/ReadoutStage.jl")
include("DeclaredMasters/Identify.jl")
include("DeclaredMasters/DeclaredMasters.jl")
include("DeclaredMasters/DampingBound.jl")


end # module
