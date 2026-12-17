# ---------------------------------------------------------------------------
# One Brownian channel's diffusion field
# ---------------------------------------------------------------------------
#
# What one force-level Stratonovich field is and how to evaluate it, as against
# `StochasticModel.jl`'s the model that carries a tuple of them. A field knows nothing
# about the model it hangs off beyond the dimension and order it was validated against.
#
# The field is graded by polynomial degree -- linear blocks, then nonlinear terms -- and
# `evaluate_load_force_terms!` evaluates exactly one degree per
# call, because the callers sum over degrees and over letters into a shared buffer.

@doc raw"""
    LoadContribution(model; linear_terms, nonlinear_terms)

The load vector of one load letter ``\ell`` (Chapter 4 of the thesis: ``G_\ell``, here without its constant part ``g_\ell``,
which enters through the load-scale coordinate), the force-level field that multiplies the letter's increment ``\circ dX_\ell``
(a Brownian driver, a bounded-variation path or an impulse):

```math
g_\ell(U,r) = \sum_{j=1}^{p} L_{\ell,j} U_j + N_\ell(U,r).
```

`linear_terms[j]` acts on the `j`-th model derivative slice. Nonlinear
terms reuse MORFE's existing multilinear-map interface.
"""
struct LoadContribution{ORD, LT <: Tuple, NLT <: Tuple}
    dimension::Int
    linear_terms::LT
    nonlinear_terms::NLT
    max_degree::Int
end

_has_nonzero(A::SparseMatrixCSC) = any(!iszero, nonzeros(A))
_has_nonzero(A::AbstractArray) = any(!iszero, A)

# This is total coordinate degree, including prescribed external factors. For example,
# `load_scale_channel` has total degree one and internal-state degree zero. Consumers use
# the value to bound calls to `evaluate_load_force_terms!`, whose degree argument is the
# same total degree.
function _noise_max_degree(linear_terms::Tuple, nonlinear_terms::Tuple)
    degree = any(_has_nonzero, linear_terms) ? 1 : 0
    return maximum((term.deg for term in nonlinear_terms); init = degree)
end

function _noise_contribution(
        base,
        ::Val{ORD},
        linear_terms,
        nonlinear_terms
) where {ORD}
    n = model_dimension(base)
    linear_tuple = Tuple(linear_terms)
    nonlinear_tuple = Tuple(nonlinear_terms)
    length(linear_tuple) == ORD || throw(DimensionMismatch(
        "Noise field has $(length(linear_tuple)) linear blocks; expected $ORD."))
    for (derivative_order, matrix) in enumerate(linear_tuple)
        size(matrix) == (n, n) || throw(DimensionMismatch(
            "Noise linear block $derivative_order has size $(size(matrix)); " *
            "expected ($n, $n)."))
    end
    all(term -> term isa AbstractMultilinearMap{ORD}, nonlinear_tuple) ||
        throw(ArgumentError(
            "Every nonlinear noise term must have model order $ORD."))
    # A degree-zero term is a constant force wearing a nonlinear term's clothes. It has no
    # monomial to attach to -- `solve_cohomological_problem` rejects the zero multiindex --
    # so the assembly would build an empty factorisation plan, contribute nothing, and
    # leave the residual agreeing with itself. Reject it here, where the caller can still
    # see what it wrote.
    for term in nonlinear_tuple
        term.deg >= 1 || throw(ArgumentError(
            "A noise term has total degree $(term.deg). A degree-zero term would be " *
            "silently dropped: it has no monomial to carry it. Constant (additive) " *
            "forcing is the noise-scale coordinate -- give the base model " *
            "`LOAD_SCALE_SYSTEM` and use `load_scale_channel`, which builds a " *
            "degree-one term in the external coordinate."))
    end
    external_size = external_system_size(base)
    external_size > 0 ||
        all(
            iszero(term.multiplicity_external) for term in nonlinear_tuple) ||
        throw(ArgumentError(
            "A noise term uses external factors, but the deterministic base has " *
            "no external system. Use an `NthOrderModel` with an `ExternalSystem` " *
            "(for an additive load, `LOAD_SCALE_SYSTEM`)."))
    return LoadContribution{ORD, typeof(linear_tuple), typeof(nonlinear_tuple)}(
        n,
        linear_tuple,
        nonlinear_tuple,
        _noise_max_degree(linear_tuple, nonlinear_tuple)
    )
end

function LoadContribution(
        base::NthOrderModel{ORD};
        linear_terms = ntuple(j -> zero(base.linear_terms[j]), ORD),
        nonlinear_terms = ()
) where {ORD}
    return _noise_contribution(base, Val(ORD), linear_terms, nonlinear_terms)
end

"""
    evaluate_load_force_terms!(result, noise, polynomial_order, state_vectors,
                                 external_state = nothing) -> result
    evaluate_load_force_terms!(result, model, letter, polynomial_order,
                                 state_vectors, external_state = nothing) -> result

**Accumulate** into `result` the degree-`polynomial_order` part of one diffusion
field, evaluated at `state_vectors` — one vector per derivative order.

`result` is added to, never zeroed: the caller sums over degrees and over letters into
the same buffer, so a `fill!` here would silently discard the previous term.

Only one degree contributes per call: `1` contains the linear blocks, and nonlinear
terms contribute when their `deg` matches. A non-positive order
returns immediately, so a caller may loop from a lower bound it did not have to check.
The second form selects the field by Brownian `letter` via [`load_contribution`](@ref).

```julia
evaluate_load_force_terms!(f, model, 1, 1, (x, v))      # adds letter 1's linear part at (x, v) to f
```
"""
function evaluate_load_force_terms!(
        result::AbstractVector,
        noise::LoadContribution{ORD},
        polynomial_order::Int,
        state_vectors::NTuple{ORD, <:AbstractVector},
        external_state = nothing
) where {ORD}
    polynomial_order <= 0 && return result
    if polynomial_order == 1
        for derivative_order in 1:ORD
            mul!(result, noise.linear_terms[derivative_order],
                state_vectors[derivative_order], one(eltype(result)),
                one(eltype(result)))
        end
    end
    for term in noise.nonlinear_terms
        term.deg == polynomial_order || continue
        evaluate_term!(result, term, state_vectors, external_state)
    end
    return result
end

function evaluate_load_force_terms!(
        result::AbstractVector,
        model::StochasticFullOrderModel,
        letter::Integer,
        polynomial_order::Int,
        state_vectors::Tuple,
        external_state = nothing
)
    return evaluate_load_force_terms!(
        result, load_contribution(model, letter), polynomial_order,
        state_vectors, external_state)
end
