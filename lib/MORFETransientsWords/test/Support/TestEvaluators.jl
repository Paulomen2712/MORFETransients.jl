# The test-only evaluators.
#
# `src/` keeps two strategies, `Windowed` and `Integrated`, and one closure,
# `ModalCoefficientClosure`. What the suite still measures them against moved here, unchanged
# in arithmetic:
#
#   - `Continuous` and the resummed coefficient engine under it (`Continuous/`, dense
#     `MultilinearMap` models only — the FEM path was deleted): the chain oracle;
#   - `propagate_modal` (`ModalControl.jl`): rows A (`nonlinear_feedback = false`) and A⁺
#     (`true`) of the three-row ablations, the controls `Integrated` is measured against;
#   - `LinearModalClosure` (`LinearModalClosure.jl`): the state-projected closure, and with
#     every mode of a linear pencil the exact filter of the full-order-reference tests.
#
# `TestPreamble.jl` loads this module once into `Main` and brings its exports into every
# test file.
module TestEvaluators

using LinearAlgebra: axpy!, eigvals, ldiv!, lu, mul!, transpose, Diagonal, diag, I, dot,
                     norm

using StaticArrays: SVector

import MORFE.Multiindices
using MORFE.Multiindices: MultiindexSet
using MORFE.FullOrderModel: NthOrderModel
using MORFE.MultilinearMaps: AbstractMultilinearMap, MultilinearMap
using MORFE.MultilinearTerms: _derivative_orders, symmetry_type, FullyAsymmetric

import MORFETransientsWords.Words
using MORFETransientsWords.Words: WordSet, EMPTY_WORD_ID
using MORFETransientsWords.StratonovichPolynomials: PolynomialCache, coeff_shape,
                                                    fill_monomials!,
                                                    evaluate_with_signatures!, word_set
using MORFETransients.StochasticModel: StochasticFullOrderModel, LoadContribution,
                                       model_order, model_dimension, load_count,
                                       deterministic_model, load_contribution,
                                       stochastic_A!, stochastic_B!,
                                       add_force_to_deterministic_rhs!,
                                       evaluate_nonlinear_terms!,
                                       evaluate_load_force_terms!,
                                       _stochastic_mass_matrix, _has_nonzero, is_noop_term
import MORFETransientsWords           # the module name, for the qualified names below
using MORFETransientsWords.WordParametrisationMethod: StochasticParametrisation, StochasticReducedDynamics,
                                      _lower_order_coupling_terms,
                                      _nonlinear_candidate_indices,
                                      _nonlinear_multiindex_factorisations
using MORFETransientsWords.WordIntegration: IntegrationCache, integrate_reduced,
                                            integrate_reduced_trajectory!, unit_signature,
                                            level_one_part
using MORFETransients.StochasticModel: _phi1
import MORFETransientsWords.Evaluation
using MORFETransientsWords.Evaluation: _trajectory

export ModalSubspace, through_slave_coefficient,
       CoefficientOperators, CoefficientPropagationCache,
       initial_coefficients, initial_coefficients!,
       propagate_coefficients, propagate_coefficients!,
       reconstruct_from_coefficients, horizon_budget,
       Continuous,
       ModalPropagationCache, propagate_modal, propagate_modal!,
       graph_state!, graph_derivative!,
       LinearModalClosure, propagate_modal_closure, propagate_modal_closure!,
       apply_modal_closure, apply_modal_closure!

include("ModalSubspace.jl")
include(joinpath("Continuous", "Operators.jl"))
include(joinpath("Continuous", "Forcing.jl"))
include(joinpath("Continuous", "Step.jl"))
include(joinpath("Continuous", "Propagate.jl"))
include("ContinuousStrategy.jl")
include("ModalControl.jl")
include("LinearModalClosure.jl")

end # module
