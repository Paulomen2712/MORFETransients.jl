"""
Package `MORFETransientsWords` — the word-axis chart, as an extension of `MORFETransients`.

`MORFETransients` (the core) builds the word chart in product form: the operators, the build, the evaluator with hits, the
kernel-route fit, the full-order reference and statistics. This package holds the older form of the same chart, with an
explicit word axis:
- the words, word sets and shuffle factorisations;
- the Stratonovich polynomials and their signature plans;
- the word-axis solve (`solve_cohomological_problem`, the `MasterSet` chart, the solve cache, the mesh assembly);
- its evaluator (`integrate_reduced`, `reconstruct_trajectory`, `evaluate_trajectory`);
- the invariance metrics and the experiment controls.

It was split from `MORFETransients`. The modules keep their names except two:
- the word-axis part of `StochasticParametrisationMethod` is `WordParametrisationMethod`;
- the word-axis part of `OnlineIntegration` is `WordIntegration`.

`using MORFETransientsWords` brings in every name the package exported before the split: this package's own and the core's,
re-exported. So a page that used the whole package changes one line.

# Module layout

| Module | What it owns |
|:-------|:-------------|
| `Words` | words, word sets, graded generation, shuffle factorisations |
| `StratonovichPolynomials` | bi-graded coefficient storage, Chen evaluation |
| `WordParametrisationMethod` | the `W` and `R` containers, the solve cache, assembly, solve, the cohomological driver, `MasterSet` |
| `WordIntegration` | integrating the reduced state and its signature, and reconstructing the physical state |
| `WordValidation` | residuals and their norms over a cloud |
| `ExperimentControls` | the controls of a chart, cloud ladders, sweep readings and convergence-rate fits |
| `Evaluation` | `evaluate_trajectory`: the windowed and integrated evaluators behind one entry point |

The core modules the moved files read (`StochasticModel`, `FullOrderReference`, `Drivers`) are bound in this module under their own
names, so the files' `using ..StochasticModel` lines resolve to the core's.
"""
module MORFETransientsWords

using MORFE: MORFE
using MORFETransients
import MORFETransients: StochasticModel, FullOrderReference, Drivers

include("Words/Words.jl")
include("StratonovichPolynomials/StratonovichPolynomials.jl")
include("WordParametrisationMethod/WordParametrisationMethod.jl")
include("WordIntegration/WordIntegration.jl")
include("WordValidation/WordValidation.jl")
include("ExperimentControls/ExperimentControls.jl")
# After both propagation modules and after the metrics, which is where a module that composes them has to go: after
# `ExperimentControls`, whose control it applies (`zero_cross_terms`).
include("Evaluation/Evaluation.jl")

using .Words: Word, WordSet, empty_word, time_word,
              level, load_letter_count, time_letter_count, degree,
              word_degree, default_letter_weights,
              bounded_variation_letter_weights,
              letters, prefix, last_letter, differentiate, append_letter,
              child_id, foreach_child, word_ids_at_degree,
              truncation_boundary, truncation_boundary_report,
              words_up_to_level, words_up_to_degree,
              is_time_leading, drop_time_leading_words,
              shuffle_factorisations_asymmetric
using .StratonovichPolynomials: DenseStratonovichPolynomial,
                                coefficients, multiindex_set,
                                word_set, word_polynomial,
                                SignaturePlan, ChenCache, PolynomialCache,
                                iterated_stratonovich_integrals,
                                iterated_stratonovich_integrals!,
                                evaluate_with_signatures, evaluate_with_signatures!,
                                straight_segment_signature!, chen_concatenate!,
                                window_signatures, window_signatures!
using .WordParametrisationMethod: StochasticParametrisation, StochasticReducedDynamics,
                  reduced_word_support, solve_cohomological_problem,
                  joint_truncation, tower_decay_report
# The multi-master chart y = (z, q).
using .WordParametrisationMethod: MasterSet, q_rows, weighted_multiindex_set,
                  master_set_multiindex_set, master_set_gauge,
                  master_set_coordinate_weights
# The `:input` word rule and the regularity grading; the chart band.
using .WordParametrisationMethod: MasterModes, master_modes
using .Words: regularity_letter_weights, is_input_admissible
using .ExperimentControls: cloud_ladder, format_cloud_ladder
using .WordIntegration: IntegrationCache, unit_signature, unit_signature!,
                        linear_drift,
                        integrate_reduced, integrate_reduced!,
                        reconstruct_trajectory, reconstruct_trajectory!,
                        stream_trajectory, stream_trajectory!,
                        integrate_reduced_trajectory,
                        integrate_reduced_trajectory!, level_one_part
using .Evaluation: EvaluationStrategy, Windowed, Integrated,
                   Trajectory, evaluate_trajectory
using .ExperimentControls: stochastic_invariance_error_convergence, first_unresolved_degree,
                           log_slope,
                           restrict_rows, zero_cross_terms,
                           deterministic_shadow
using .WordValidation: ResidualScales,
                          stochastic_invariance_error_residual,
                          stochastic_invariance_error_norms,
                          nan_median

# Words / iterated Stratonovich basis.
export Word, WordSet, empty_word, level, load_letter_count, time_letter_count, degree, word_degree,
       default_letter_weights, bounded_variation_letter_weights, letters, prefix,
       last_letter,
       differentiate, append_letter, child_id, words_up_to_level, words_up_to_degree,
       is_time_leading, drop_time_leading_words, shuffle_factorisations_asymmetric

# Stratonovich polynomials. `coefficients` and `multiindex_set` are MORFE's own generic functions, re-exported here because
# this package adds the methods that make them work on stochastic coefficient containers and MORFE does not export them.
export DenseStratonovichPolynomial, coefficients, multiindex_set, word_set, word_polynomial,
       SignaturePlan, ChenCache, PolynomialCache, iterated_stratonovich_integrals,
       evaluate_with_signatures, evaluate_with_signatures!, chen_concatenate!,
       window_signatures

export StochasticParametrisation, StochasticReducedDynamics
# The stochastic solve's entry point (MORFE's deterministic solve is `solve_parametrisation`).
export solve_cohomological_problem
# The tower-decay diagnostic, printed with every truncation report.
export tower_decay_report
# How much of the word axis `R` occupies.
export reduced_word_support
# The multi-master chart: `MasterSet`, the weighted grading, the gauge table.
export MasterSet, q_rows, weighted_multiindex_set, master_set_multiindex_set,
       master_set_coordinate_weights
# The `:input` word rule and the regularity grading.
export regularity_letter_weights
# The invariance cloud of a ladder of charts, and its slope-vs-target table.
export cloud_ladder, format_cloud_ladder

# Reduced propagation of the word-axis chart: the solved coefficients turned into a trajectory. `(z, J)` advance together,
# so the propagator returns the signature history it used rather than accepting one.
export IntegrationCache, unit_signature, integrate_reduced, reconstruct_trajectory,
       level_one_part

# Metrics: invariance residuals and rates, and the controls of a chart.
export ResidualScales, stochastic_invariance_error_residual, stochastic_invariance_error_norms,
       stochastic_invariance_error_convergence, first_unresolved_degree, log_slope, nan_median,
       deterministic_shadow

# Evaluation: the two evaluators behind one entry point.
export Windowed, Integrated, Trajectory, evaluate_trajectory

# Every name the core exports, re-exported: `using MORFETransientsWords` is the whole of the package as it was before the
# split. (`WordSet`'s field and keyword `noise_count` are the number of load letters of a word set.)
for n in names(MORFETransients)
    n === :MORFETransients && continue
    @eval export $n
end

end # module
