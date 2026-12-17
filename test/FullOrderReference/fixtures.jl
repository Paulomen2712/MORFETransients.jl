# Fixtures for the second-order full-order reference.
#
# Three models, all `NthOrderModel{2}` with `linear_terms = (K, C, M)`, all two degrees of
# freedom so that a companion lift is a 4×4 matrix a test can hold in its head:
#
#   * `two_dof_cubic`          — a cubic on mass 1, driven through one bounded-variation
#                                channel; the model tests (i) and the benchmark use;
#   * `two_dof_additive`       — the same pencil, linear, one additive channel; test (ii);
#   * `two_dof_multiplicative` — the same pencil, linear, stiffness noise `K(1 + f Ḃ)`;
#                                test (iii).
#
# The pencil is shared on purpose. Every one of the three tests reads a different property
# of the *step*, and holding the physics fixed across them means a failure names the
# property rather than the model.

using LinearAlgebra: I
using SparseArrays: sparse

# ω₁ ≈ 1, ω₂ ≈ 5 with `M = I`: the pair is well separated, so a mode-by-mode comparison in
# test (ii) is not two nearly-equal numbers agreeing by accident.
const REFERENCE_MASS = ComplexF64[1.0 0.0; 0.0 1.0]
const REFERENCE_STIFFNESS = ComplexF64[1.05 -0.05; -0.05 25.0]
const RAYLEIGH_ALPHA, RAYLEIGH_BETA = 0.02, 0.001
const REFERENCE_DAMPING = RAYLEIGH_ALPHA * REFERENCE_MASS +
                          RAYLEIGH_BETA * REFERENCE_STIFFNESS

# The load direction, and the cubic's coefficient. `LOAD_DIRECTION` is not a mode: a force
# that excited one mode alone would make the two-mode comparison of test (ii) vacuous.
const LOAD_DIRECTION = ComplexF64[1.0, 0.6]
const CUBIC_STIFFNESS = 0.8

reference_pencil() = (REFERENCE_STIFFNESS, REFERENCE_DAMPING, REFERENCE_MASS)

# `result[1] -= κ x₁³`: a restoring cubic on the first mass. A nonlinear term is a
# right-hand-side *force*, so a hardening spring carries the minus sign — the same
# convention `test/Validation/test_multichannel_and_order.jl`'s Duffing fixture states.
# `(3, 0)`: three factors from the displacement slice, none from the velocity slice, which
# is what makes it an `ORD = 2` map.
function reference_cubic(stiffness = CUBIC_STIFFNESS)
    return MLM.MultilinearMap(
        (result, a, b, c) -> (result[1] -= stiffness * a[1] * b[1] * c[1]),
        (3, 0); fully_asymmetric = false)
end

"""
    two_dof_cubic(; cubic = CUBIC_STIFFNESS) -> StochasticFullOrderModel{2}

Two masses, a cubic on the first, one channel carrying a prescribed force through the
noise-scale coordinate. Driven by a bounded-variation path the channel is deterministic
forcing, which is the point: it separates the integrator's order from any question about
the Stratonovich reading.
"""
function two_dof_cubic(; cubic = CUBIC_STIFFNESS, load = LOAD_DIRECTION)
    base = NthOrderModel(
        reference_pencil(), (reference_cubic(cubic),), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        nonlinear_terms = (load_scale_channel(collect(load); order = 2),))
    return StochasticFullOrderModel(base, (noise,))
end

"""
    two_dof_additive(; load = LOAD_DIRECTION) -> StochasticFullOrderModel{2}

The same pencil with no nonlinearity and one additive channel `G σ`. Exactly the model
`ModalClosure`'s filter is exact for, which is what test (ii) compares against.
"""
function two_dof_additive(; load = LOAD_DIRECTION)
    base = linear_model(reference_pencil(), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        nonlinear_terms = (load_scale_channel(collect(load); order = 2),))
    return StochasticFullOrderModel(base, (noise,))
end

"""
    two_dof_multiplicative(fraction) -> StochasticFullOrderModel{2}

`M ẍ + C ẋ + K(1 + f Ḃ) x = 0`, i.e. the single channel `F₁(x) = −f K x`. The field is
linear in the state and reads the displacement block only, so the Itô–Stratonovich
conversion term `½ ∂F₁ M⁻¹ F₁` is quadratic in `f` — which is the growth test (iii)
asserts on the left-endpoint variant.
"""
function two_dof_multiplicative(fraction::Real)
    stiffness, damping, mass = reference_pencil()
    # `LOAD_SCALE_SYSTEM` although nothing reads it: with an empty nonlinear tuple there
    # is no `AbstractMultilinearMap{ORD}` for Julia to infer `ORD` from, and the
    # constructor that infers it from the number of linear blocks is the one that takes an
    # `ExternalSystem`. The frozen `σ` is unused by every term here, so the model is the
    # one the docstring says it is; callers pass `external_state = [0]`.
    base = linear_model((stiffness, damping, mass), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        linear_terms = (-ComplexF64(fraction) * stiffness, zero(stiffness)))
    return StochasticFullOrderModel(base, (noise,))
end

# ---------------------------------------------------------------------------
# Increment matrices
# ---------------------------------------------------------------------------

"""
    increment_matrix(generator, steps; channels = 2) -> Matrix{Float64}

The `(channels, steps)` matrix a `Drivers` generator produces, materialised.

Every entry point in the package consumes the matrix, not the generator; the examples
layer has a `driver_matrix` that does this, and this directory is not allowed to reach
into that layer.
"""
function increment_matrix(generator, steps::Integer; channels::Integer = 2)
    increments = zeros(Float64, channels, steps)
    column = zeros(Float64, channels)
    for step in 1:steps
        generator(column, step)
        @views increments[:, step] .= column
    end
    return increments
end

"""
    refine_increments(increments, factor) -> Matrix

Split every stored increment into `factor` equal pieces — the same realisation on a finer
grid, and exactly what `substeps` does inside the propagator. Used to build the converged
reference a convergence rate is measured against, so that the rate is not measured against
the scheme's own coarse answer.
"""
function refine_increments(increments::AbstractMatrix, factor::Integer)
    factor >= 1 || throw(ArgumentError("`factor` must be at least 1; got $factor."))
    channels, steps = size(increments)
    refined = Matrix{eltype(increments)}(undef, channels, steps * factor)
    for step in 1:steps, piece in 1:factor

        @views refined[:, (step - 1) * factor + piece] .= increments[:, step] ./ factor
    end
    return refined
end

# ---------------------------------------------------------------------------
# The companion-form modal filter
# ---------------------------------------------------------------------------

"""
    companion_modal_closure(model, load, scale) -> (closure, A, B)

The `LinearModalClosure` of **every** mode of the companion pencil of a second-order
model, with the additive input `[0; G σ]`.

`left = inv(B * right)'` biorthonormalises against `B`, which is what
`LinearModalClosure` checks (`X^H B Y = I`) and the same construction
`examples/common/Runs.jl`'s `master_spectrum` uses.
"""
function companion_modal_closure(model, load::AbstractVector, scale::Number)
    base = deterministic_model(model)
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(base)
    dense_A, dense_B = Matrix{ComplexF64}(A), Matrix{ComplexF64}(B)
    values, right = eigen(dense_A, dense_B)
    left = inv(dense_B * right)'
    dimension = model_dimension(base)
    input = zeros(ComplexF64, 2 * dimension)
    @views input[(dimension + 1):end] .= scale .* load
    closure = LinearModalClosure(values, right, left, dense_B, input)
    return closure, dense_A, dense_B
end

"""
    companion_state(trajectory) -> Matrix

Flatten an `(N, 2, steps+1)` block trajectory into the `(2N, steps+1)` stacked companion
state the closure's projector reads.
"""
function companion_state(trajectory::AbstractArray{<:Number, 3})
    dimension, orders, samples = size(trajectory)
    orders == 2 || throw(DimensionMismatch("expected two derivative blocks."))
    stacked = Matrix{eltype(trajectory)}(undef, 2 * dimension, samples)
    @views stacked[1:dimension, :] .= trajectory[:, 1, :]
    @views stacked[(dimension + 1):end, :] .= trajectory[:, 2, :]
    return stacked
end

relative_deviation(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())
