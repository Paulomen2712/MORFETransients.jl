@doc raw"""
Module `Validation` — the invariance residual of a build on the full model (MORFE.jl's `Validation/InvarianceError.jl`).

[`invariance_error_residual`](@ref) puts a build kept with its fields (`parametrise(…; fields = true)`) into the full model's
equation, at one state or along a reduced run, and returns what is left; [`invariance_error_cloud`](@ref) reads it over a cloud
of master states (and paths) as MORFE.jl's `invariance_error_convergence` draws them.

| File | Contents |
|:-----|:---------|
| `InvarianceError.jl` | the residual at one state and along a run, the slice gaps, the jump gaps at impacts, the cloud |

The comparison with the full model along a record is the reference of `FullOrderReference`.
"""
module Validation

using ..StochasticParametrisationMethod: ProductParametrisation
# The evaluator's internals the residual runs through: the run itself (`_pc_run!`, with its cache and the impacts), the rows,
# the master's field, the rows of the letters that multiply the state, the factors' forcing.
using ..OnlineIntegration: ProductIntegrationCache, ImpactTrain, _pc_run!, _pc_rows!, _pc_field!, _pc_grows!, _pc_force,
                            _pc_state_letters
# The generic function is declared in `OnlineIntegration`, whose `selection_rules` scores the candidate builds by it (that
# module is included first); its methods are the ones in this module.
import ..OnlineIntegration: invariance_error_residual

export invariance_error_residual, invariance_error_cloud

include("InvarianceError.jl")

end # module Validation
