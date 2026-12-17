"""
Module `ExperimentControls` — the experiments a page runs on a solved chart, as against the measurements of
`WordValidation`.

A control deletes part of a solved object and keeps the rest (a coefficient is zeroed, restricted or kept, never clipped,
rescaled or replaced); a ladder or a sweep runs a chart several times and reads one number off the runs. Both read the
metrics (the residual's norms over a cloud, `ResidualScales`) and change nothing in them, so they live in their own
module, after `WordValidation`.

## File layout

| File | Contents |
|:-----|:---------|
| `ExperimentControls.jl` | this file |
| `Controls.jl` | the ablations of a solved chart (`deterministic_shadow`, `zero_cross_terms`, `restrict_rows`) |
| `CloudLadder.jl` | the cloud of a ladder of charts, its table, and the first unresolved degree |
| `SweepReadings.jl` | `log_slope`, the reading a page takes of its own sweep |
| `ConvergenceRates.jl` | the degree-cut convergence rate and the floor-aware slope fit |
"""
module ExperimentControls

using LinearAlgebra: norm, dot
using Random: AbstractRNG, default_rng
import Random

using MORFE.Multiindices: MultiindexSet

using ..Words: WordSet
import ..Words
using ..Words: Word, words_up_to_degree
using ..StratonovichPolynomials: iterated_stratonovich_integrals, SignaturePlan, ChenCache
import ..StratonovichPolynomials
using ..StratonovichPolynomials: word_set, coefficients, fill_monomials!
using ..StochasticModel: StochasticFullOrderModel, deterministic_model, load_count,
                         max_degree
using ..WordParametrisationMethod: StochasticParametrisation, StochasticReducedDynamics, master_modes
import ..WordParametrisationMethod
import ..StochasticModel
import ..WordIntegration
using ..WordValidation: ResidualScales, nan_median, stochastic_invariance_error_norms,
                            RESIDUAL_PATH_STEPS

export cloud_ladder, format_cloud_ladder, first_unresolved_degree,
       stochastic_invariance_error_convergence, log_slope,
       restrict_rows, zero_cross_terms, deterministic_shadow

include("ConvergenceRates.jl")
include("CloudLadder.jl")
include("SweepReadings.jl")
include("Controls.jl")


end # module
