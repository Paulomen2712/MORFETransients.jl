@doc raw"""
Module `Evaluation` — one entry point for every evaluator in the package.

A solved pair `(W, R)`, a driving path and an initial reduced state can be turned into a
physical trajectory in two ways — the signature chart read over the whole path ([`Windowed`](@ref)) and
the `(z, q)` chart stepped as one coupled system ([`Integrated`](@ref)) — and until this module existed
every evaluator was hand-composed at the call site, and multiple compositions of the same primitives
meant multiple places for a signature history and a reconstruction to disagree.

[`evaluate_trajectory`](@ref) is that composition, once, returning a [`Trajectory`](@ref)
carrying everything the metrics and the figures read. **It wraps the existing propagators and
changes no numeric path**: `Windowed` is `integrate_reduced` followed by
`reconstruct_trajectory`, and `Integrated` is `integrate_reduced_trajectory` followed by the
reconstruction from the chart's empty word. Every arithmetic operation is
one of the package's propagators; what is new is that there is one place composing them.

`Integrated` is the `(z, q)` chart's own coupled step: the chart's coefficients are the coupling
tensor.

# Files

| File | Contents |
|:-- |:-- |
| `Evaluation.jl` | this module: the imports and the exports |
| `Evaluate.jl` | [`Windowed`](@ref), [`Integrated`](@ref), [`Trajectory`](@ref) and [`evaluate_trajectory`](@ref) |

# Where it sits

`Evaluation` is a submodule of the plain-words library `MORFETransientsWords`. It composes reduced propagation with chart
reconstruction, and is included after the propagation and metrics modules it uses. It also comes after
`ExperimentControls`, whose control it applies (`zero_cross_terms`).

# The name is `evaluate_trajectory` and not `evaluate`

`MORFE.Polynomials` exports `evaluate` — polynomial evaluation at a point — so a package
exporting a second `evaluate` makes the bare name ambiguous in every file that does
`using MORFE; using MORFETransients`, which is every page and every test:

```
UndefVarError: `evaluate` not defined in `Main`
Hint: It looks like two or more modules export different bindings with this name.
```

Adding methods to MORFE's generic instead would put a trajectory evaluator on a function
whose subject is a polynomial, which is the mistake the package docstring's paragraph
about `Parametrisation`, `InvarianceError` and `noise_count` already argues against. So
the name takes the suffix `OnlineIntegration` uses for the same distinction —
`reconstruct_trajectory`, `integrate_reduced_trajectory` — and there is one name for one
thing.

# What this module deliberately does not know

**A driver type.** [`evaluate_trajectory`](@ref)'s driver method reads `increments`, `dt`, `name` and `seed` off whatever
it is handed, through the four `_driver_*` accessors below, and the matrix method is the one with no such assumption.
"""
module Evaluation

using LinearAlgebra: mul!, norm

using ..Words: EMPTY_WORD_ID
using ..StratonovichPolynomials: DenseStratonovichPolynomial, PolynomialCache, coeff_shape,
                                 evaluate_with_signatures!, fill_monomials!, word_set
using ..StochasticModel: StochasticFullOrderModel,
                         evaluate_load_force_terms!, external_system_size,
                         max_degree, model_dimension, model_order, load_count
using ..WordParametrisationMethod: StochasticParametrisation,
                   StochasticReducedDynamics, master_modes
using ..FullOrderReference: _time_matrix
using ..WordIntegration: IntegrationCache, _restrict_rows,
                         integrate_reduced, integrate_reduced_trajectory,
                         reconstruct_trajectory,
                         unit_signature
using ..ExperimentControls: zero_cross_terms

export EvaluationStrategy, Windowed, Integrated,
       Trajectory, evaluate_trajectory

include("Evaluate.jl")

end # module
