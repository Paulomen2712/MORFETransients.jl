"""
Module `FullOrderReference` — the full-order integrators every reduced-vs-full figure is
drawn against.

**Why a reference integrator is in the package at all.** It is not part of the method: the
method is the cohomological solve and the reduced propagator. This is the thing the method
is *checked against*, and it is here for the reason the check exists — every page, the FEM
examples and the reference tests must run the **same** reference. While it lived in
`examples/common/Runs.jl` the FEM examples in the sibling `MORFEFerrite` repository could
not reach it at all, and the reference tests carried two further private
re-implementations of the same Stratonovich–Heun step. A reference that exists in three
copies is three references, and the figure that disagrees with one of them looks like a
defect in the method. In this release its users are the test suites (23 files); the walkthroughs
read stored full-model runs.

## File layout

| File | Contents |
|:-----|:---------|
| `FullOrderReference.jl` | this file: the first-order Stratonovich–Heun reference |
| `SecondOrder.jl` | the sparse implicit second-order integrator |
| `Floor.jl` | refinement ladders, Richardson extrapolation and the measured reference floor |
| `NewtonMidpoint.jl` | the implicit-midpoint step by Newton's method on an assembled tangent, and the tangent's check |

The split is by differential order rather than by size. `integrate_full_order` refuses a
model of order two outright — it stores its state in derivative blocks, and stepping it
needs the native second-order method. `SecondOrder.jl` adds that method as its own file,
so the two never share a code path by accident.
"""
module FullOrderReference

using LinearAlgebra: dot, ldiv!, lu, mul!, norm, normalize!, cholesky, cholesky!, Symmetric,
                     Factorization, PosDefException
using SparseArrays: SparseMatrixCSC, nonzeros

using MORFE.FullOrderModel: NthOrderModel, evaluate_nonlinear_terms!

using ..StochasticModel: StochasticFullOrderModel, is_noop_term,
                         deterministic_model, load_contribution,
                         evaluate_load_force_terms!,
                         external_diffusion, external_ou_step!,
                         external_system_size, max_degree, model_dimension,
                         model_order, load_count, load_scale_coordinate,
                         row_scale_coordinates

export integrate_full_order, reference_with_floor, print_reference_floor,
       ReferenceWithFloor,
       NewtonMidpoint, newton_midpoint_step!, tangent_check

@doc raw"""
    integrate_full_order(model, y0, increments; substeps = 1) -> Matrix

Integrate the **full-order** Stratonovich system

```math
B_1\,dU = \bigl(-B_0 U + F_{\mathrm{nl}}(U)\bigr)dt
        + \sum_\ell g_\ell(U)\circ dB^\ell
```

along stored `increments`, by a Stratonovich–Heun step. The reduced propagator uses its
exponential variant (an exponential Heun step with `φ₁` weights) for the linear drift, so the two share endpoint averaging
but not the linear update.
Returns `(n, n_steps + 1)`.

It is the reference every reduced-vs-full figure is drawn against; it lives in the package
so that every page and the FEM examples run the same one: an integrator written into an example is a numerical method
that example then owns, and several examples would own subtly different ones. In this release the tests call it.

`substeps` refines the integration without changing the realisation, by splitting each
stored increment into equal pieces. That is the same construction `Restart` uses, and it
is what makes a claim about reference accuracy checkable: run at `substeps = 1` and `4`
and compare, rather than asserting the reference is converged.

Models of differential order one are handled: a `StochasticFullOrderModel` of order one, with or
without an external system. A bare `NthOrderModel{1}` is not accepted (`deterministic_model`,
`load_count` and `max_degree` have methods only for the stochastic model; wrap it first). Higher-order
models store derivative blocks and require a companion-form integrator, so they are rejected here.
"""
function integrate_full_order(
        model,
        y0::AbstractVector,
        increments::AbstractMatrix{<:Number};
        substeps::Integer = 1,
        external_state = nothing
)
    base = deterministic_model(model)
    model_order(model) == 1 || throw(ArgumentError(
        "`integrate_full_order` handles first-order models; this one is order " *
        "$(model_order(model)) and stores its state in derivative blocks. Lifting " *
        "it to companion form is a real extension, not a default."))
    B0 = base.linear_terms[1]
    B1 = base.linear_terms[2]
    external_size = external_system_size(base)
    if external_size > 0
        external_state === nothing && throw(ArgumentError(
            "This model has $external_size external coordinate(s); pass " *
            "`external_state` to `integrate_full_order`."))
        length(external_state) == external_size || throw(DimensionMismatch(
            "`external_state` has length $(length(external_state)); expected " *
            "$external_size."))
    end
    substeps >= 1 || throw(ArgumentError(
        "`substeps` must be at least 1; got $substeps."))

    dimension = model_dimension(model)
    length(y0) == dimension || throw(DimensionMismatch(
        "`y0` has length $(length(y0)); the model has dimension $dimension."))
    channels = load_count(model) + 1
    size(increments, 1) >= channels || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) channels; the model needs $channels."))

    steps = size(increments, 2)
    factorisation = lu(Matrix{ComplexF64}(B1))
    state = Vector{ComplexF64}(y0)
    trajectory = Matrix{ComplexF64}(undef, dimension, steps + 1)
    @views trajectory[:, 1] .= state

    stage = similar(state)
    slope = similar(state)
    corrector = similar(state)
    work = similar(state)
    increment = zeros(ComplexF64, channels)

    for step in 1:steps
        @inbounds for channel in 1:channels
            increment[channel] = increments[channel, step] / substeps
        end
        isreal(increments[1, step]) || throw(ArgumentError(                 # as the second-order reference
            "The drift increment must be real; got $(increments[1, step]) at step $step."))
        real(increments[1, step]) >= 0 || throw(ArgumentError(
            "The drift increment must be non-negative; got $(real(increments[1, step])) at step $step."))
        for _ in 1:Int(substeps)
            _full_order_slope!(slope, work, model, base, factorisation,
                state, increment, B0, external_state)
            @. stage = state + slope
            _full_order_slope!(corrector, work, model, base, factorisation,
                stage, increment, B0, external_state)
            @. state = state + (slope + corrector) / 2
        end
        @views trajectory[:, step + 1] .= state
    end
    return trajectory
end

# One Stratonovich-Heun stage: contract the model's drift and every diffusion field
# against the increment column, then solve the mass system once. `B₁` is factorised by the
# caller because it does not change between steps.
function _full_order_slope!(
        slope, scratch, model, base, factorisation, state, increment, B0,
        external_state)
    fill!(slope, zero(eltype(slope)))
    # Drift: `-B₀y + F_nl(y)`, scaled by the drift increment (which is `dt`).
    fill!(scratch, zero(eltype(scratch)))
    scratch .= -B0 * state
    # **From degree 1, not 2.** A degree-one drift term is one whose every argument is an
    # external factor -- a prescribed forcing through the external system -- so it is a
    # load, not a nonlinearity, and starting at 2 drops it silently: the model integrates
    # unforced and the reference it produces is a different system from the one the ROM
    # was solved for. `NthOrderModel` returns early only below degree 1, which is where
    # the gap was. This is the bound `stochastic_invariance_error_residual` and `SecondOrder.jl`'s
    # `_force_impulse!` already use.
    for order in 1:max_degree(model)
        evaluate_nonlinear_terms!(
            scratch, base, order, (state,), external_state)
    end
    @. slope += scratch * increment[1]
    # Each noise channel, scaled by its own increment.
    for letter in 1:(length(increment) - 1)
        fill!(scratch, zero(eltype(scratch)))
        for order in 0:max_degree(model)
            evaluate_load_force_terms!(
                scratch, model, letter, order, (state,), external_state)
        end
        @. slope += scratch * increment[letter + 1]
    end
    ldiv!(factorisation, slope)
    return slope
end

# The second-order reference: `NthOrderModel{2}` on sparse `(K, C, M)`, implicit
# midpoint, adding methods to `integrate_full_order` above rather than
# shadowing it. Included at the end of the module so the first-order method — the one
# every page runs — is defined first and reads as the module's subject.
include("SecondOrder.jl")

# The reference with its floor measured — Heun refined by `substeps` until its own halving
# change is a number, then Richardson-extrapolated one order up. Every analytic page
# scores against this and prints the floor.
include("Floor.jl")

# The implicit-midpoint step by Newton's method on an assembled tangent (mesh models whose tangent is assembled).
include("NewtonMidpoint.jl")

end # module FullOrderReference
