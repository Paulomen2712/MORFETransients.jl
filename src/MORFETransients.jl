"""
Package `MORFETransients` — the parametrisation of structures under loads, in product form, on MORFE.

MORFE parametrises invariant manifolds of deterministic systems. This package extends it to structures driven by letters:
scalar input signals, deterministic or stochastic, whose loads may multiply the state,

```math
M\\ddot x + C\\dot x + K x + f_2(x, x) + f_3(x, x, x) = \\sum_\\ell G^\\ell(x, \\dot x)\\,\\dot X_\\ell .
```

Offline it builds the parametrisation in product form from the structural operators (no modal model, no expansion into words);
online it integrates the master coordinates and the chart's factors, the filters the letters drive, and the chart's rows turn
them into sensor outputs. The headline path is six pieces: the operators, the build, the evaluator, hits, statistics and the
fit; the full-order reference supplies the comparisons.

# Module layout

Every module lives in a directory of exactly its own name, and the lead file of that directory is named after the module.

| Module and directory | What it owns |
|:---------------------|:-------------|
| `Drivers` | increment generators: load histories as increments over each step (the full-order reference takes an increment matrix; the generators feed it and the extension's iterated integrals) |
| `StochasticModel` | `StochasticFullOrderModel` and its diffusion fields: the model the full-order reference integrates |
| `FullOrderReference` | first- and second-order full-system reference integrators and reference floors |
| `StochasticParametrisationMethod` | the chart operators, the product chart's build, the kernel rule and the pre-build screen |
| `OnlineIntegration` | the product chart's evaluator, hits, closed forms, the noise sampler, the range indicator |
| `Validation` | the invariance residual of a build on the full model, along a run or over a cloud of states |
| `Identification` | the chart and its reduced dynamics from records, on kernel features |
| `ResponseStatistics` | the moments under a Brownian load without sampling (Appendix D), and the one spectral estimator |
| `ExampleModels` | small example models as operators of the package (the swimmer) |

The word-axis chart (words, Stratonovich polynomials, the cohomological solve, its evaluator, metrics and controls, the
signature fit) is the extension `MORFETransientsWords` in `lib/MORFETransientsWords`; `using MORFETransientsWords` brings in every name the package exported before the split.

"""
module MORFETransients

using MORFE: MORFE

include("Drivers/Drivers.jl")
include("StochasticModel/StochasticModel.jl")
# After `StochasticModel`: the module's own `using ..StochasticModel` is resolved when this line runs.
include("FullOrderReference/FullOrderReference.jl")
include("StochasticParametrisationMethod/StochasticParametrisationMethod.jl")
include("OnlineIntegration/OnlineIntegration.jl")
# The invariance residual of a build on the full model; after `OnlineIntegration`, whose evaluator it runs.
include("Validation/Validation.jl")
include("Identification/Identification.jl")
# The moments under a Brownian load without sample paths (Appendix D), and the one spectral estimator; reached as
# `MORFETransients.ResponseStatistics`, nothing re-exported.
include("ResponseStatistics/ResponseStatistics.jl")
# Small models of the thesis' examples whose equations lived outside the package (the swimmer); reached as
# `MORFETransients.ExampleModels`, nothing re-exported.
include("ExampleModels/ExampleModels.jl")

using .Drivers: brownian_increments,
                     stored_increments,
                     path_increments,
                     force_increments,
                     harmonic_force_increments,
                     step_force_increments,
                     gaussian_force_increments,
                     rectangular_force_increments,
                     triangular_force_increments
using .StochasticModel: LoadContribution, LOAD_SCALE_SYSTEM, load_scale_channel,
                        linear_model,
                        StochasticExternalSystem, external_sde, external_ou_step!,
                        external_drift, external_diffusion, load_scale_coordinate,
                        row_scale_coordinates, row_scale_factors,
                        StochasticFullOrderModel,
                        model_order, model_dimension, external_system_size,
                        load_count, deterministic_model, load_contribution,
                        max_degree,
                        evaluate_load_force_terms!
using .FullOrderReference: integrate_full_order, reference_with_floor,
                           print_reference_floor,
                           ReferenceWithFloor, NewtonMidpoint, newton_midpoint_step!,
                           tangent_check
using .StochasticParametrisationMethod: ModelOperators,
                                        SparseModelOperators, NthOrderModelOperators,
                                        lift_mode, SpectralPair, spectral_pair,
                                        ProductParametrisation, parametrise,
                                        product_parametrisation_count, master_order_rule,
                                        joint_order_rule,
                                        backbone_coefficients, Load, multiplies_state,
                                        kept_slaves, resonance_screen, ProductOptions,
                                        left_mode, master_rule, decay_condition,
                                        admissible_sets, apply_term!, sensors,
                                        reduced_dynamics, parametrisation, load_terms
using .OnlineIntegration: convolution_step_weights, read_convolution_fixture,
                           ImpactTrain,
                           ProductIntegrationCache, integrate_product,
                           impact_jump!, range_indicator,
                           integrate_product_piecewise, BrownianSampler,
                           integrate_product_noise
using .Validation: invariance_error_residual, invariance_error_cloud
using .Identification: solve_least_squares, svd_masters, predict,
                least_squares_start, identify, test_error, delay_hankel,
                simulate, simulation_loss, sensor_weights, refine, with_master,
                master_amplitudes, bound_master_damping, choose_on_validation,
                identify_linear_start, masters_by_share, start_with_masters, backbone_rows

# Driving-path increment generators: the increments the full-order reference integrates against.
export brownian_increments, stored_increments, force_increments, harmonic_force_increments,
       step_force_increments, gaussian_force_increments, rectangular_force_increments

# The stochastic full-order model, and the external systems that drive one. `LOAD_SCALE_SYSTEM` is the `Q = 0` case of
# `StochasticExternalSystem` and keeps its own name. `linear_model`: the linear base with an external system that MORFE
# `main` cannot build from an empty nonlinear tuple; see its docstring.
export linear_model
export LoadContribution, LOAD_SCALE_SYSTEM, load_scale_channel, StochasticFullOrderModel,
       StochasticExternalSystem,
       external_sde, external_drift, external_diffusion, model_order, model_dimension,
       external_system_size, load_count,
       deterministic_model, load_contribution, evaluate_load_force_terms!

# The reference every reduced-vs-full figure is drawn against, and the same reference with its floor measured (a substeps
# ladder, Richardson-extrapolated).
export integrate_full_order
export reference_with_floor

# The factor step weights and the fixture reader (kept from the retired modal kernel chart).
export read_convolution_fixture
# The modal model the dense chart operators read.
# The word chart in product form from the operators (M, C, K, element forces), and its online evaluator.
export SparseModelOperators, NthOrderModelOperators, SpectralPair, spectral_pair, ProductParametrisation,
       parametrise, product_parametrisation_count,
       Load, kept_slaves, integrate_product, BrownianSampler,
       integrate_product_noise, invariance_error_residual,
       invariance_error_cloud
# The reduced model read in MORFE.jl's types (its part without loads) and as a table (its terms with loads); a sensor at a place of a mesh.
export reduced_dynamics, parametrisation, load_terms, sensors
# One term of a MORFE.jl model on given vectors, one per slot.
export apply_term!
# Dirac hits as an input of the product chart: an exact jump at a step boundary.
export ImpactTrain

# The least-squares helpers of the identification: `src/Identification/`.
export solve_least_squares, svd_masters, predict, least_squares_start, test_error, delay_hankel
# The identification of Chapter 7 with the masters chosen by their share of the response (the thesis's fits).
export simulate, simulation_loss, sensor_weights, refine, with_master, identify_linear_start,
       masters_by_share, start_with_masters, backbone_rows,
       master_amplitudes, bound_master_damping, choose_on_validation   # Chapter 8's damping bound and choice

# A precompile workload for the product chart (code review #20): one small chart with a letter that multiplies the state,
# built, run and hit, so that a session's first build and first run do not pay their compilation. The builder holds its
# operators as the abstract `ModelOperators` (its expensive calls, forces and sparse solves, dwarf a dynamic dispatch), so
# this one compilation serves every user's operators. Top-level code of a precompiled module runs at precompilation only.
import LinearAlgebra as _WLA, SparseArrays as _WSA
let n = 3, K = _WSA.sparse([2.0 -1 0; -1 2 -1; 0 -1 2]),
    M = _WSA.sparse(1.0 * _WLA.I, n, n), C = 0.01 .* K

    f2(u, v) = (y = zeros(ComplexF64, n); y[1] = 0.1 * u[1] * v[1]; y)
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 0.1 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(M, C, K; force2 = f2, force3 = f3,
        load = [Load([0.0, 0.0, 1.0]; G1 = -0.1 .* M)],
        sensors = Matrix(1.0 * _WLA.I, n, n))
    Φ = _WLA.eigen(_WLA.Symmetric(Matrix(K))).vectors
    pc = parametrise(
        ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, j]) for j in 2:n];
        master_order = 3, joint_order = 3,
        max_load_letters = 2)
    integrate_product(pc, 0.1, 0.01 .* ones(21); z0 = ComplexF64[0.01, 0.01])
    integrate_product(pc, 0.1, zeros(21), ImpactTrain([2], [1], [0.01]))
    integrate_product_piecewise(pc, 0.1, [(0.0, [0.01])], 1.0)
end

end # module
