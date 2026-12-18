"""
Module `StochasticParametrisationMethod` — the parametrisation in product form, built from the structural operators.

The model ``M\\ddot x + C\\dot x + Kx + f_2(x, x) + f_3(x, x, x) = \\sum_\\ell G^\\ell(x, \\dot x)\\,\\dot X_\\ell`` is given as
operators ([`ModelOperators`](@ref): dense modal, sparse mesh, or a MORFE.jl `NthOrderModel` of any order).
[`parametrise`](@ref) solves the blocks ``(r, \\gamma)`` of the chart in graph style, one LU per distinct shift, the top joint
order through an adjoint basis grown to the residual `adjoint_tol` (approximate; `0` solves every top shift exactly), with the kernel chosen by the default rule ([`kept_slaves`](@ref)) and the shifts screened before the build
([`resonance_screen`](@ref)). The result is a [`ProductParametrisation`](@ref), which `OnlineIntegration` evaluates online.

The module name is the package's old one for its solve; the word-axis solve that shared it (`solve_cohomological_problem`,
the `MasterSet` chart and the solve cache) is the extension's `MORFETransientsWords.WordParametrisationMethod`.

# File layout

| File | Contents |
|:-----|:---------|
| `Operators/ModelOperators.jl` | `ModelOperators` and its three forms, `SpectralPair`, `Load` |
| `Operators/DirectPart.jl` | a singular leading matrix: the load's direct part in the highest stored derivative |
| `Operators/ItemStore.jl` | the memory-mapped store of the build's vectors |
| `Build/BuildSolvers.jl` | the build's factorisation cache and the adjoint basis |
| `Build/BuildState.jl` | element keys, the builder's state, counting, monomials and items |
| `Build/ElementTerms.jl` | the source terms and forces of an element, resonance tests |
| `Build/ElementBuild.jl` | the solve of one element at order p, factors and channels, the top blocks |
| `Build/ProductPlan.jl` | `ProductParametrisation`, the plan of the result, `product_parametrisation_count` |
| `Build/ProductRules.jl` | `resonance_screen`, the orders' rules, `ProductOptions`, `parametrise` |
| `Build/FrontDoor.jl` | `parametrise(model, spectral, order, loads)`, MORFE.jl's call with the loads |
| `Build/ReadModel.jl` | `reduced_dynamics`, `parametrisation`, `load_terms`, and how a reduced model prints |
| `SpectralDecomposition/KeptSlaves.jl` | the kernel rule and the per-letter share check |
| `SpectralDecomposition/MasterRule.jl` | `master_rule`: the masters and kept slaves proposed from the operators |
"""
module StochasticParametrisationMethod

import MORFE: parametrise
using LinearAlgebra
using SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, sparse, spzeros, nnz, nzrange,
                    rowvals, nonzeros, dropzeros
import SparseArrays
using StaticArrays: SVector
import Serialization

import MORFE.Multiindices
using MORFE.FullOrderModel: NthOrderModel
using MORFE: SpectralData, create_parametrisation_method_objects
using MORFE.MultilinearMaps: AbstractMultilinearMap, FEMMultilinearMap, MultilinearMap
# MORFE.jl's interface for finite element terms (exported by it), which apply_term! runs
using MORFE: fem_elements, fem_n_qp, fem_ndofs_per_cell, fem_reinit!, fem_qp_buffer, fem_getdetJdV, scatter_qp!,
             accumulate_qp!, assemble_element!
# the model's order: the one function of StochasticModel (methods for NthOrderModel there, for the operators here)
import ..StochasticModel: model_order

export ModelOperators, SparseModelOperators, NthOrderModelOperators,
       lift_mode, SpectralPair, spectral_pair, model_dofs, mass_mul, damping_mul,
       stiffness_mul, dynamic_stiffness, force2, force3, model_load, model_sensors,
       ProductParametrisation, parametrise,
       product_parametrisation_count, master_order_rule, joint_order_rule, stiffness_shift,
       backbone_coefficients,
       threadsafe_operators, Load, multiplies_state, load_state_part, load_force2,
       load_force3,
       kept_slaves, resonance_screen, ProductOptions, master_rule, decay_condition,
       admissible_sets,
       left_mode, linear_mul, linear_tmul,
       partial_sum_mul, partial_sum_tmul, apply_term!, sensors, reduced_dynamics, parametrisation, load_terms

# The parametrisation in product form from the operators (M, C, K, element forces): atoms, monomials, one solve per monomial.
include("Operators/ModelOperators.jl")
include("Operators/ItemStore.jl")
# a singular leading matrix: the part of the load that enters the highest stored derivative directly
include("Operators/DirectPart.jl")
include("Build/BuildSolvers.jl")
include("Build/BuildState.jl")
include("Build/ElementTerms.jl")
include("Build/ElementBuild.jl")
include("Build/ProductPlan.jl")
include("Build/ProductRules.jl")
include("SpectralDecomposition/KeptSlaves.jl")
# MORFE.jl's call with the loads, and the reading of the result in MORFE.jl's types
include("Build/FrontDoor.jl")
include("Build/ReadModel.jl")
# The master rule: resonance, decay and the readout ranking of every candidate pair; no build.
include("SpectralDecomposition/MasterRule.jl")



end # module
