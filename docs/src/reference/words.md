# The plain-words library: reference

```@meta
CurrentModule = MORFETransientsWords
```

The names that `MORFETransientsWords` exports itself, grouped by task. `using MORFETransientsWords` also brings in every name
of the main package, documented on the other reference pages. The page [The plain-words library](../tutorials/plain_words.md) explains words, the
shuffle product and when to use this form. The names written with their module path are not exported by the library: some
only by their own module (they need `using` of that module, or the qualified name), others by none, and the other docstrings
link to them.

## Words and word sets

A word is a list of letters (0 for time, 1, 2, … for the loads). A word set keeps every prefix of the words it holds.

```@docs
Word
WordSet
empty_word
level
load_letter_count
time_letter_count
degree
word_degree
letters
prefix
last_letter
differentiate
append_letter
child_id
default_letter_weights
bounded_variation_letter_weights
regularity_letter_weights
words_up_to_level
words_up_to_degree
is_time_leading
drop_time_leading_words
shuffle_factorisations_asymmetric
MORFETransientsWords.Words.is_input_admissible
MORFETransientsWords.Words.truncation_boundary
MORFETransientsWords.Words.truncation_boundary_report
MORFETransientsWords.Words.time_word
MORFETransientsWords.Words.foreach_child
MORFETransientsWords.Words.word_ids_at_degree
```

## Coefficients and iterated integrals

The coefficients ``W_{\gamma, I}`` of the series, and the iterated integrals ``J_I`` of a path.

```@docs
DenseStratonovichPolynomial
word_set
word_polynomial
SignaturePlan
ChenCache
PolynomialCache
iterated_stratonovich_integrals
window_signatures
chen_concatenate!
evaluate_with_signatures
evaluate_with_signatures!
MORFETransientsWords.StratonovichPolynomials.iterated_stratonovich_integrals!
MORFETransientsWords.StratonovichPolynomials.window_signatures!
MORFETransientsWords.StratonovichPolynomials.straight_segment_signature!
MORFETransientsWords.StratonovichPolynomials.n_words
MORFETransientsWords.StratonovichPolynomials.fill_monomials!
MORFETransientsWords.StratonovichPolynomials.contract_words!
MORFETransientsWords.StratonovichPolynomials.word_fields!
```

`coefficients` and `multiindex_set` are MORFE.jl's own functions. This library adds their methods for the containers above
and exports them; the methods are documented here.

```@docs
coefficients(::DenseStratonovichPolynomial)
multiindex_set(::DenseStratonovichPolynomial)
```

## Building the chart

```@docs
StochasticParametrisation
StochasticReducedDynamics
solve_cohomological_problem
reduced_word_support
tower_decay_report
MasterSet
q_rows
weighted_multiindex_set
master_set_multiindex_set
master_set_coordinate_weights
MORFETransientsWords.WordParametrisationMethod.joint_truncation
MORFETransientsWords.WordParametrisationMethod.master_set_gauge
MORFETransientsWords.WordParametrisationMethod.MasterModes
MORFETransientsWords.WordParametrisationMethod.master_modes
```

## Running the chart

```@docs
evaluate_trajectory
Windowed
Integrated
Trajectory
IntegrationCache
unit_signature
integrate_reduced
reconstruct_trajectory
level_one_part
MORFETransientsWords.WordIntegration.unit_signature!
MORFETransientsWords.WordIntegration.integrate_reduced!
MORFETransientsWords.WordIntegration.integrate_reduced_trajectory
MORFETransientsWords.WordIntegration.reconstruct_trajectory!
MORFETransientsWords.WordIntegration.linear_drift
MORFETransientsWords.WordIntegration.integrate_reduced_trajectory!
MORFETransientsWords.WordIntegration.stream_trajectory
MORFETransientsWords.WordIntegration.stream_trajectory!
MORFETransientsWords.Evaluation.EvaluationStrategy
```

## Invariance error and controls

```@docs
ResidualScales
stochastic_invariance_error_residual
stochastic_invariance_error_norms
stochastic_invariance_error_convergence
first_unresolved_degree
cloud_ladder
format_cloud_ladder
log_slope
nan_median
deterministic_shadow
MORFETransientsWords.ExperimentControls.zero_cross_terms
MORFETransientsWords.ExperimentControls.restrict_rows
```

