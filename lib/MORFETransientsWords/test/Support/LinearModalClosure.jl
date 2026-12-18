# =============================================================================
# The state-projected linear modal closure — a test oracle
# =============================================================================
#
# The coefficient closure (`ModalCoefficientClosure`, which reads the word-carried content off the
# chart's coefficients) is example 25's own code (`examples/25_transients_validation/modal_closure.jl`);
# this one projects the reconstructed state, and with every mode of a linear pencil it is the
# exact filter the full-order-reference tests compare against.

# =============================================================================
# Persistent linear modal closure
# =============================================================================

@doc raw"""
    LinearModalClosure(eigenvalues, modes, left_modes, mass_matrix, input_fields)

A continuously propagated linear closure for modes omitted from a nonlinear reduced
model. If

```math
A Y_s = B Y_s \Lambda_s, \qquad X_s^H B Y_s = I,
```

then the omitted modal coordinates obey

```math
dq_s = \Lambda_s q_s\,dt + X_s^H G\,dZ.
```

`input_fields` is `G`, with one column per non-drift row of the increment matrix. The
closure stores `X_sᴴB` and `X_sᴴG`, so advancing it never needs the full-order model.

This is a closure, not another parametrisation solve. It is appropriate when the omitted
modes are linear, or when their nonlinear forcing is known to be negligible. Its purpose
is to preserve their physical memory across signature restarts. A restart of the word
expansion must not reset this state.

[`apply_modal_closure`](@ref) replaces the selected modal coordinates of an existing
reconstruction; it does not add them blindly. That replacement is what prevents the
within-window response already present in `W(z,J)` from being counted twice.
"""
struct LinearModalClosure{T <: Number}
    eigenvalues::Vector{T}
    modes::Matrix{T}
    projector::Matrix{T}
    input_projection::Matrix{T}
end

function LinearModalClosure(
        eigenvalues::AbstractVector,
        modes::AbstractMatrix,
        left_modes::AbstractMatrix,
        mass_matrix::AbstractMatrix,
        input_fields::Union{AbstractVector, AbstractMatrix}
)
    n_state, n_modes = size(modes)
    length(eigenvalues) == n_modes || throw(DimensionMismatch(
        "`eigenvalues` has length $(length(eigenvalues)); `modes` has $n_modes columns."))
    size(left_modes) == (n_state, n_modes) || throw(DimensionMismatch(
        "`left_modes` is $(size(left_modes)); expected $((n_state, n_modes))."))
    size(mass_matrix) == (n_state, n_state) || throw(DimensionMismatch(
        "`mass_matrix` is $(size(mass_matrix)); expected $((n_state, n_state))."))
    fields = input_fields isa AbstractVector ? reshape(input_fields, :, 1) : input_fields
    size(fields, 1) == n_state || throw(DimensionMismatch(
        "`input_fields` has $(size(fields, 1)) rows; expected $n_state."))

    T = promote_type(
        eltype(eigenvalues), eltype(modes), eltype(left_modes),
        eltype(mass_matrix), eltype(fields), ComplexF64)
    values = collect(T, eigenvalues)
    right = Matrix{T}(modes)
    left = Matrix{T}(left_modes)
    mass = Matrix{T}(mass_matrix)
    forcing = Matrix{T}(fields)
    projector = left' * mass
    gram = projector * right
    isapprox(gram, Matrix{T}(I, n_modes, n_modes); rtol = 1e-8, atol = 1e-10) ||
        throw(ArgumentError(
            "`left_modes' * mass_matrix * modes` must be the identity; got maximum " *
            "deviation $(maximum(abs, gram - I))."))
    return LinearModalClosure{T}(
        values, right, projector, left' * forcing)
end

@doc raw"""
    propagate_modal_closure!(history, closure, initial_state, increments) -> history

Advance the omitted modal coordinates continuously over `increments`. Row one of
`increments` is `dt`; subsequent rows correspond to the columns of `input_fields` passed
to [`LinearModalClosure`](@ref).

Each stored segment is treated as a straight path. For mode `j`, the exact segment map is

```math
q_{j,n+1} = e^{\lambda_j\Delta t} q_{j,n}
 + \varphi_1(\lambda_j\Delta t)\,b_j\Delta Z,
\qquad \varphi_1(x) = (e^x-1)/x.
```

This is exact for additive linear modes under the same piecewise-linear path convention
used by the signature evaluator. No restart option is provided deliberately: preserving
the closure state across those boundaries is the reason this type exists.
"""
function propagate_modal_closure!(
        history::AbstractMatrix,
        closure::LinearModalClosure,
        initial_state::AbstractVector,
        increments::AbstractMatrix{<:Number}
)
    n_modes = length(closure.eigenvalues)
    n_steps = size(increments, 2)
    n_inputs = size(closure.input_projection, 2)
    size(history) == (n_modes, n_steps + 1) || throw(DimensionMismatch(
        "`history` is $(size(history)); expected $((n_modes, n_steps + 1))."))
    length(initial_state) == size(closure.projector, 2) || throw(DimensionMismatch(
        "`initial_state` has length $(length(initial_state)); expected " *
        "$(size(closure.projector, 2))."))
    size(increments, 1) >= n_inputs + 1 || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) rows; the closure needs drift plus " *
        "$n_inputs input row(s)."))

    T = eltype(closure.eigenvalues)
    @views mul!(history[:, 1], closure.projector, initial_state)
    for step in 1:n_steps
        dt = increments[1, step]
        isreal(dt) || throw(ArgumentError(
            "The drift increment must be real; got $dt at step $step."))
        real(dt) >= 0 || throw(ArgumentError(
            "The drift increment must be non-negative; got $dt at step $step."))
        for mode in 1:n_modes
            input = zero(T)
            @inbounds for channel in 1:n_inputs
                input += closure.input_projection[mode, channel] *
                         increments[channel + 1, step]
            end
            x = closure.eigenvalues[mode] * dt
            @inbounds history[mode, step + 1] = exp(x) * history[mode, step] +
                                                _phi1(x) * input
        end
    end
    return history
end

function propagate_modal_closure(
        closure::LinearModalClosure,
        initial_state::AbstractVector,
        increments::AbstractMatrix{<:Number}
)
    T = promote_type(
        eltype(closure.eigenvalues), eltype(initial_state), eltype(increments))
    history = Matrix{T}(
        undef, length(closure.eigenvalues), size(increments, 2) + 1)
    return propagate_modal_closure!(history, closure, initial_state, increments)
end

@doc raw"""
    apply_modal_closure!(output, states, closure, modal_history; baseline = nothing) -> output

Replace the word-carried part of the selected coordinates of `states` by `modal_history`:

```math
U_{closed} = U + Y_s\left(q_s - X_s^H B\,(U - U_0)\right),
```

where `U_0` is `baseline` — the deterministic reconstruction `W(z(t), 1)` — and
`U - U_0` is what the stochastic words carried inside the current window.

Both terms of the subtraction matter. `U` already contains the local, within-window slave
response through its word coefficients; adding `Y_s q_s` would count that response twice.
And `U_0` contains the deterministic manifold's own nonlinear slaving `X_s^H B W_∅(z)`,
which is not memory the linear closure state carries: projecting it out too — the
`baseline = nothing` form, `U_{closed} = U + Y_s(q_s - X_s^H B U)` — replaces the
manifold's slave curvature by a linear mode with no master→slave forcing, which is exact
only when the model is linear. Components outside the closure subspace are unchanged.
"""
function apply_modal_closure!(
        output::AbstractMatrix,
        states::AbstractMatrix,
        closure::LinearModalClosure,
        modal_history::AbstractMatrix;
        baseline::Union{Nothing, AbstractMatrix} = nothing
)
    size(output) == size(states) || throw(DimensionMismatch(
        "`output` is $(size(output)); `states` is $(size(states))."))
    size(states, 1) == size(closure.modes, 1) || throw(DimensionMismatch(
        "`states` has $(size(states, 1)) rows; the closure has physical dimension " *
        "$(size(closure.modes, 1))."))
    size(modal_history) == (size(closure.modes, 2), size(states, 2)) ||
        throw(DimensionMismatch(
            "`modal_history` is $(size(modal_history)); expected " *
            "$((size(closure.modes, 2), size(states, 2)))."))

    baseline === nothing || size(baseline) == size(states) ||
        throw(DimensionMismatch(
            "`baseline` is $(size(baseline)); `states` is $(size(states))."))

    output .= states
    current = Vector{eltype(output)}(undef, size(closure.modes, 2))
    correction = Vector{eltype(output)}(undef, size(closure.modes, 1))
    carried = Vector{eltype(output)}(undef, size(states, 1))
    for sample in axes(states, 2)
        if baseline === nothing
            mul!(current, closure.projector, view(states, :, sample))
        else
            @views carried .= states[:, sample] .- baseline[:, sample]
            mul!(current, closure.projector, carried)
        end
        @views current .= modal_history[:, sample] .- current
        mul!(correction, closure.modes, current)
        @views output[:, sample] .+= correction
    end
    return output
end

function apply_modal_closure(
        states::AbstractMatrix,
        closure::LinearModalClosure,
        modal_history::AbstractMatrix;
        baseline::Union{Nothing, AbstractMatrix} = nothing
)
    T = promote_type(eltype(states), eltype(closure.modes), eltype(modal_history))
    return apply_modal_closure!(
        Matrix{T}(undef, size(states)), states, closure, modal_history; baseline)
end
