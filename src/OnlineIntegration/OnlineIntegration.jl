@doc raw"""
Module `OnlineIntegration` — the product chart's online evaluator.

[`integrate_product`](@ref) steps the master coordinates and the chart's factors (the filters driven by the letters)
along the sampled letter rates, exactly per step for the linear part of each factor, with Stratonovich midpoint samples of
the rates; the chart's sensor rows turn them into outputs. Hits are jumps of the letters at step boundaries ([`ImpactTrain`](@ref),
[`impact_jump!`](@ref), the Marcus reading). [`range_indicator`](@ref) flags, on a record, where the expansion
stops holding.

| File | Contents |
|:-----|:---------|
| `ParametrisationSupport.jl` | the factor step weights, the fixture reader, `ImpactTrain` |
| `ProductIntegration.jl` | the evaluator, its cache, the hit jump, the range indicator |
| `TimeRuns.jl` | runs under loads given as a function of time or on a time grid |
| `ProductClosedForm.jl` | closed forms for piecewise-constant rates |
| `BrownianIncrements.jl` | the exact sampler for Brownian letters |
| `SelectionRules.jl` | the two selection rules: the number of letters (R1) and the model by the smallest invariance residual (R2) |
| `RangeRatios.jl` | the letter ratio at any order and the master ratio along a run |
| `ModalExponentialStep.jl` | an integrator with the exact linear part for a modal polynomial model (the Galerkin opponents) |
| `InsideConvolution.jl` | the probe of the master inside the convolution (a flag per factor) |
| `ProductPruning.jl` | bounds of the factors, `prune` per output row, the error-against-cost curve |
| `BlockSizes.jl` | the size of each block of a build (per master degree and number of letters) |
| `SelectionRules.jl` | the two selection rules: letters by the ratio of letter orders, the model by the smallest residual |

The invariance residual of a build along a run is the module `Validation`'s.

The word-axis chart's evaluator (`integrate_reduced`, `reconstruct_trajectory`) is the extension's
`MORFETransientsWords.WordIntegration`.
"""
module OnlineIntegration

using LinearAlgebra: I, mul!, exp, Diagonal, eigen, norm, kron!, dot
using SparseArrays: sparse, nzrange, nonzeros, rowvals, nnz

export convolution_step_weights, read_convolution_fixture,
       ImpactTrain,
       ProductIntegrationCache, integrate_product, impact_jump!,
       range_indicator,
       integrate_product_piecewise, BrownianSampler, integrate_product_noise,
       ProductBounds, product_bounds, prune, pruning_curve, product_range_ratios,
       integrate_modal_exponential, integrate_product_inside, growing_factors,
       master_factors, selection_rules, block_sizes

# `invariance_error_residual` is declared here; its methods are in the module `Validation` (src/Validation/InvarianceError.jl),
# which runs this module's evaluator. `selection_rules` (SelectionRules.jl) scores the candidate builds by it, and this module is
# included before `Validation`. The qualified path `MORFETransients.OnlineIntegration.invariance_error_residual` names the same
# function.
function invariance_error_residual end

include("ParametrisationSupport.jl")
include("ProductIntegration.jl")
include("TimeRuns.jl")
include("ProductClosedForm.jl")
include("BrownianIncrements.jl")
include("ProductPruning.jl")
include("RangeRatios.jl")
include("SelectionRules.jl")
include("BlockSizes.jl")
include("ModalExponentialStep.jl")
include("InsideConvolution.jl")





end # module
