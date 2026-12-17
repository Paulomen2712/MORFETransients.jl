# =============================================================================
# Second-order full-order reference: sparse implicit midpoint
# =============================================================================
#
# The first-order reference is explicit (Stratonovich–Heun) and that is the right choice
# at `n = 4`. It is the wrong one on a mesh: an explicit step on a FEM pencil is bounded
# by `2/ω_max`, and the blade's `ω_max` is set by the smallest element, not by the physics
# anyone is looking at. This file is the implicit alternative, and the whole of its cost
# argument is that the effective operator `M + γΔt C + βΔt² K` does not depend on the
# state, so it is factorised once and reused for every step of the run.
#
# Everything else in the file follows from two conventions that are already fixed
# elsewhere in the package and are *not* re-decided here:
#
#   * the increment matrix is `(m + 1, steps)`, row 1 is `dt` and row `ℓ + 1` is `ΔZ^ℓ`
#     (`Drivers`, `OnlineIntegration`, the first-order reference);
#   * the `(N, ORD)` block layout, with the pencil `(B_0, …, B_ORD) = (K, C, M)` at
#     `ORD = 2` and every force landing in the highest-derivative equation
#     (`StochasticModel.stochastic_A!`, `add_force_to_deterministic_rhs!`).

# `Union` rather than two methods: every line of the body is shared, and the two entry
# types differ only in whether `noise_count` is zero. A bare `NthOrderModel{2}` is
# accepted because a deterministic reference run should not have to build an empty
# `StochasticFullOrderModel` around itself.
const SecondOrderReference = Union{
    NthOrderModel{2}, StochasticFullOrderModel{2, <:NthOrderModel{2}}}

_reference_base(model::NthOrderModel{2}) = model
_reference_base(model::StochasticFullOrderModel{2}) = deterministic_model(model)

_reference_noise_count(::NthOrderModel{2}) = 0
_reference_noise_count(model::StochasticFullOrderModel{2}) = load_count(model)

# The external system, when it is one this file can integrate. `external_system` on a bare
# `NthOrderModel` is MORFE's deterministic `ExternalSystem` — a drift with no diffusion, and
# so no SDE — and `StochasticFullOrderModel` carries the stochastic wrapper only when it was
# built with one. Returning `nothing` in every other case is what lets `evolve_external`
# refuse with a sentence rather than a `MethodError`.
_reference_external_system(::NthOrderModel{2}) = nothing
function _reference_external_system(model::StochasticFullOrderModel{2})
    diffusion = external_diffusion(model)
    diffusion === nothing && return nothing
    drift = deterministic_model(model).external_system
    drift === nothing && return nothing
    # `external_diffusion` of the model is the external system; of the system, the matrix `Q`.
    Q = diffusion isa AbstractMatrix ? diffusion : external_diffusion(diffusion)
    # The diffusion is scaled by the frozen scale coordinate, as the reduced side integrates it (its external row reads
    # `Q σ dB`, written by `_seed_external_diffusion!` at the monomial `e_σ`): `scale` names that coordinate, row by row
    # (`row_scales[r]` is the coordinate row `r` is seeded at), and the caller multiplies `Q` by its frozen value.
    scale = diffusion isa AbstractMatrix ? nothing : row_scale_coordinates(diffusion)
    return (; eigenvalues = drift.eigenvalues, Q, scale)
end

# What `external_ou_step!` cannot integrate in a drift (S05-01): a change of basis, a coupling between rows, a term not of degree 1.
function _external_drift_problem(drift)
    drift.basis === nothing || return "was given in another basis (r = Q r′)"
    A = drift.linear_matrix
    all(iszero(A[i, j]) for i in axes(A, 1), j in axes(A, 2) if i != j) ||
        return "couples its rows (its linear matrix is not diagonal)"
    p = drift.first_order_dynamics
    for (k, e) in enumerate(p.multiindex_set.exponents)
        sum(e) == 1 && continue
        any(!iszero, selectdim(p.coefficients, ndims(p.coefficients), k)) &&
            return "has a term of degree $(sum(e)) (exponent $(Tuple(e)))"
    end
    return nothing
end

# The highest total coordinate degree the force loops must reach. The stochastic wrapper
# caches it over drift *and* every diffusion field; a bare model has only its drift.
_reference_max_degree(model::StochasticFullOrderModel{2}) = max_degree(model)
function _reference_max_degree(model::NthOrderModel{2})
    return maximum((term.deg for term in model.nonlinear_terms if !is_noop_term(term)); init = 1)
end

_promoted(A, ::Type{T}) where {T} = eltype(A) === T ? A : T.(A)

_any_nonzero(A::SparseMatrixCSC) = any(!iszero, nonzeros(A))
_any_nonzero(A::AbstractArray) = any(!iszero, A)

# A term whose every argument is an external factor evaluates to the same vector whatever
# the state is. That is the whole content of `_state_dependent_forces`, which decides
# whether the midpoint fixed point has anything to iterate on.
_term_reads_state(term) = !is_noop_term(term) && term.deg > term.multiplicity_external

function _state_dependent_forces(model::SecondOrderReference)
    base = _reference_base(model)
    any(_term_reads_state, base.nonlinear_terms) && return true
    model isa StochasticFullOrderModel || return false
    for letter in 1:_reference_noise_count(model)
        noise = load_contribution(model, letter)
        any(_any_nonzero, noise.linear_terms) && return true
        any(_term_reads_state, noise.nonlinear_terms) && return true
    end
    return false
end

@doc raw"""
    integrate_full_order(model::NthOrderModel{2}, y0, increments; kwargs...) -> Array{T,3}
    integrate_full_order(model::StochasticFullOrderModel{2}, y0, increments; kwargs...)

Integrate the **second-order** Stratonovich system

```math
M\,\ddot{x} + C\,\dot{x} + K x
  = F_{\mathrm{nl}}(x, \dot x)\,\mathrm{d}t
  + \sum_{\ell=1}^{m} F_\ell(x, \dot x) \circ \mathrm{d}B^\ell
```

along stored `increments`, without ever forming the `2N × 2N` companion pencil. The
model's linear blocks are `linear_terms = (K, C, M)`; `F_{\mathrm{nl}}` is its
`nonlinear_terms`, and `F_ℓ` is diffusion channel `ℓ` — that channel's `linear_terms`
blocks applied to `(x, \dot x)` plus its `nonlinear_terms`, so a `load_scale_channel(G)`
term contributes `G σ` with `σ` read from `external_state`.

Returns the trajectory in the package's block layout, `(N, 2, steps + 1)`: slice
`[:, 1, :]` is the displacement history and `[:, 2, :]` the velocity history.

# Arguments

- `y0` — either an `(N, 2)` matrix `[x₀ ẋ₀]` or a length-`2N` vector `[x₀; ẋ₀]`.
- `increments` — `(m + 1, steps)`. Row 1 is `Δt`; row `ℓ + 1` is `ΔZ^ℓ`. Exactly the
  matrix `Drivers` produces and the reduced propagator and the first-order reference
  consume.

# Keywords

- `scheme = :implicit_midpoint`, the one scheme (any other value is refused).
- `substeps = 1` refines the integration **without changing the realisation**, by
  splitting each stored increment into `substeps` equal pieces — the same construction
  `Restart` and the first-order reference use, and what makes a claim about reference
  accuracy checkable: run at 1 and at 4 and compare, rather than asserting convergence.
- `external_state = nothing` — the physical external coordinates, required (and length
  checked) whenever the base model carries an `ExternalSystem`. For the usual additive
  channel this is the one-entry noise scale `σ`.
- `fixed_point_tol = 1e-10`, `max_iterations = 8` — the midpoint fixed point.
- `evolve_external = false` — whether the external coordinates are stepped (`r ← e^{λΔt} r + φ₁(λΔt) Q σ ΔB` on each
  coordinate; needs a model whose external system carries a diffusion). Left false, `external_state` is read once and
  held, as every stored reference was made.
- `runaway_factor = 1000`, `krylov_products = 10`, `gmres_restart = 30`, `gmres_rtol = 1e-3` — the Newton–Krylov fallback: the
  runaway bound as a multiple of the step's state, its product budget as a multiple of `max_iterations`, GMRES's restart length
  and relative residual.

# The step

Per step, with increment column `(Δt, ΔZ¹, …, ΔZ^m)` and the midpoint state
`x_mid = (x + x⁺)/2`, `v_mid = (v + v⁺)/2`, the force **impulse** is

```math
\Delta F = F_{\mathrm{nl}}(x_{\mathrm{mid}}, v_{\mathrm{mid}})\,\Delta t
         + \sum_\ell F_\ell(x_{\mathrm{mid}}, v_{\mathrm{mid}})\,\Delta Z^\ell ,
```

and `:implicit_midpoint` solves `x⁺ - x = v_mid Δt` together with

```math
M (v^+ - v) = \bigl(-K x_{\mathrm{mid}} - C v_{\mathrm{mid}}\bigr)\Delta t + \Delta F .
```

Eliminating the midpoint state from the linear part leaves one system in `Δv = v⁺ - v`,

```math
\Bigl(M + \tfrac12 \Delta t\, C + \tfrac14 \Delta t^2 K\Bigr)\,\Delta v
  = -\Delta t\,(K x + C v) - \tfrac12 \Delta t^2 K v + \Delta F ,
```

whose matrix is state-independent: it is factorised once (`lu`, sparse in, sparse out)
and reused while `Δt` is unchanged, and re-factorised if `Δt` changes between steps.
Both uniform and deliberately non-uniform example grids are supported. The
nonlinearity and the state-dependent noise fields enter only through `ΔF`, and are
resolved by fixed-point iteration on `(x_mid, v_mid)`, at most `max_iterations` sweeps to
a relative `fixed_point_tol`. When no force reads the state — an additive
`load_scale_channel` model, a linear pencil — `ΔF` is constant over the iteration and
one solve is exact, which is detected and taken.

# Why the midpoint reading is Stratonovich

This is the same one-line Taylor computation that justifies Heun in the reduced
propagator. For a scalar channel `dz = g(z) ∘ dB`, evaluating
the field at the midpoint gives

```math
z^+ = z + g\bigl(\tfrac{z + z^+}{2}\bigr)\Delta B
    = z + g(z)\,\Delta B + \tfrac12 g'(z) g(z)\,(\Delta B)^2 + O(\Delta B^3),
```

and `(ΔB)² = dt + O(dt^{3/2})` in mean square, so the step *automatically* generates the
drift `½ g' g dt` — exactly the Itô–Stratonovich conversion term. Heun reaches the same
place by averaging the two endpoints; the midpoint reaches it in one evaluation, which is
what makes it compatible with an implicit solve. A **left-endpoint** evaluation,
`F_ℓ(x)` instead of `F_ℓ(x_mid)`, produces `z + g(z)ΔB` alone and therefore converges to
the Itô solution of the same symbols: a spurious drift of size `½ g'g`, invisible on
additive channels and growing as the square of the multiplicative amplitude. That failure
is silent, so it is pinned by an assertion rather than by this paragraph: the package's
own test suite runs both readings on a channel whose `g'g` is not zero and requires their
discrepancy to grow as the square of the multiplicative amplitude.

# `substeps` and the path

`substeps` splits each stored increment into equal pieces **of the same straight segment**,
so the driving path — the Wong–Zakai piecewise-linear interpolant the whole package
integrates against — is unchanged, and refining converges to that path's own solution.
This is worth stating because of what it implies for a Brownian channel: the
Itô-versus-Stratonovich distinction lives at the resolution of the *stored* increments,
which is where the quadratic variation is, and which is the resolution every
reduced-versus-full figure is drawn at. Refine far enough and a left-endpoint step and a
midpoint step agree, because a piecewise-linear path has no quadratic variation to
disagree about. That is not a licence to read the field wherever is convenient at
`substeps = 1`.

# When the fixed point does not converge

A `:implicit_midpoint` step whose fixed point has not converged after `max_iterations` sweeps
is resolved by **Newton–Krylov** on the residual of the same map: restarted GMRES with
Jacobian–vector products by finite differences, each one force impulse and one solve with
the factorised operator (no Jacobian is assembled), at most `10 max_iterations` products, the
loop's acceptance test. A stall is a map whose Jacobian has an eigenvalue near or beyond the
unit circle — on the blade, a stiff mode under a large increment of a white parametric-stiffness
letter, which `substeps` cannot cure because the increment's ratio to the step grows as the step
shrinks. A sweep that runs away (an iterate beyond 10³ times the step's state, or not finite) is
stopped before the force is read at it and Newton starts from the guess. The fallback is reached
only after the sweeps fail, so a run whose fixed point converges is unchanged to the last bit.
If it fails too the step **throws**, naming the step and the tolerance reached. A reference
integrator that quietly returns a state it did not resolve is worse than one that stops: every
figure downstream would be drawn against it.
"""
function integrate_full_order(
        model::SecondOrderReference,
        y0::AbstractMatrix,
        increments::AbstractMatrix{<:Number};
        scheme::Symbol = :implicit_midpoint,
        substeps::Integer = 1,
        external_state = nothing,
        fixed_point_tol::Real = 1.0e-10,
        max_iterations::Integer = 8,
        evolve_external::Bool = false,
        runaway_factor::Real = 1000,
        krylov_products::Integer = 10,
        gmres_restart::Integer = 30,
        gmres_rtol::Real = 1.0e-3
)
    scheme === :implicit_midpoint || throw(ArgumentError(
        "`scheme` is $scheme; the reference has one scheme, `:implicit_midpoint`."))
    substeps >= 1 || throw(ArgumentError(
        "`substeps` must be at least 1; got $substeps."))
    max_iterations >= 1 || throw(ArgumentError(
        "`max_iterations` must be at least 1; got $max_iterations."))
    fixed_point_tol > 0 || throw(ArgumentError(
        "`fixed_point_tol` must be positive; got $fixed_point_tol."))

    base = _reference_base(model)
    stiffness, damping, mass = base.linear_terms
    dimension = model_dimension(base)

    external_size = external_system_size(base)
    if external_size > 0
        external_state === nothing && throw(ArgumentError(
            "This model has $external_size external coordinate(s); pass " *
            "`external_state` to `integrate_full_order`."))
        length(external_state) == external_size || throw(DimensionMismatch(
            "`external_state` has length $(length(external_state)); expected " *
            "$external_size."))
    end

    # `evolve_external` is the ONLY way the external coordinates move. Left false — the
    # default — this function reads `external_state` once and hands the same vector to every
    # force evaluation, which is what it did before the external SDE could be integrated at
    # all, and every cached reference in the repository was produced that way.
    external_system = _reference_external_system(model)
    if evolve_external
        external_system === nothing && throw(ArgumentError(
            "`evolve_external = true` needs a model whose external system carries a " *
            "diffusion: build it with `external_sde` / `StochasticExternalSystem`. This " *
            "model's external system has none, so there is no SDE to integrate."))
        external_size > 0 || throw(ArgumentError(
            "`evolve_external = true` on a model with no external coordinates."))
        # the step below integrates each row on its own with its eigenvalue
        problem = _external_drift_problem(deterministic_model(model).external_system)
        problem === nothing || throw(ArgumentError(
            "`evolve_external = true` steps every external coordinate on its own, r ← e^{λΔt} r + φ₁(λΔt) Q σ ΔB, with the " *
            "drift's eigenvalues λ only; this drift $problem, which that step would drop. Integrate the external state " *
            "yourself and pass it through the increments, or give a diagonal linear drift in its own coordinates."))
    end

    channels = _reference_noise_count(model) + 1
    size(increments, 1) >= channels || throw(DimensionMismatch(
        "`increments` has $(size(increments, 1)) channels; the model needs $channels."))

    T = promote_type(
        eltype(stiffness), eltype(damping), eltype(mass),
        eltype(y0), eltype(increments), Float64)
    position, velocity = _second_order_initial_state(y0, dimension, T)
    # Three buffers, allocated once: the state carried across steps, the midpoint the force
    # is read at, and the destination of the step. When `evolve_external` is false the first
    # is the caller's own vector and the other two are never touched.
    external_current = evolve_external ? collect(T, external_state) : external_state
    external_next = evolve_external ? similar(external_current) : nothing
    external_mid = evolve_external ? similar(external_current) : nothing
    # `Q σ`, the diffusion the reduced model integrates — see `_reference_external_system`.
    # `σ` is read once: the scale coordinate is frozen by construction.
    external_Q = if evolve_external
        scale = external_system.scale
        scale === nothing ? external_system.Q :
        external_system.Q .* [s == 0 ? one(T) : T(external_current[s]) for s in scale]
    else
        nothing
    end

    steps = size(increments, 2)
    trajectory = Array{T, 3}(undef, dimension, 2, steps + 1)
    @views trajectory[:, 1, 1] .= position
    @views trajectory[:, 2, 1] .= velocity

    degrees = _reference_max_degree(model)
    iterations = _state_dependent_forces(model) ? Int(max_iterations) : 1
    tolerance = real(T)(fixed_point_tol)
    weight_beta, weight_gamma = real(T)(1 // 4), real(T)(1 // 2)   # the midpoint operator M + ½Δt C + ¼Δt² K

    # Scratch. Every vector here is written by `mul!`/broadcast and never reallocated;
    # the step body allocates nothing but the `lu` on the (at most one) refactorisation.
    increment = zeros(T, channels)
    # The midpoint state the forces are read at. One pair of buffers, because
    # `state_views` is built once and handed to the evaluator.
    evaluation_position = similar(position)
    evaluation_velocity = similar(velocity)
    previous_position = similar(position)
    previous_velocity = similar(velocity)
    force = zeros(T, dimension)
    linear_right_hand_side = zeros(T, dimension)
    update = zeros(T, dimension)
    work = zeros(T, dimension)
    state_views = (evaluation_position, evaluation_velocity)

    factorisation = nothing
    factorised_step = zero(real(T))

    for step in 1:steps
        @inbounds for channel in 1:channels
            increment[channel] = increments[channel, step] / substeps
        end
        step_size = increment[1]
        isreal(step_size) || throw(ArgumentError(
            "The drift increment must be real; got $(increments[1, step]) at step $step."))
        time_step = real(step_size)
        time_step >= 0 || throw(ArgumentError(
            "The drift increment must be non-negative; got $time_step at step $step."))

        if factorisation === nothing || time_step != factorised_step
            # `_promoted` and not the bare sum: a real `(K, C, M)` driven from a complex
            # initial state gives `T = ComplexF64` with real blocks, and factorising the
            # real matrix would leave `ldiv!` to promote per solve — or, for some sparse
            # backends, to refuse.
            factorisation = lu(_promoted(
                mass .+ (weight_gamma * time_step) .* damping .+
                (weight_beta * time_step^2) .* stiffness, T))
            factorised_step = time_step
        end

        for _ in 1:Int(substeps)
            copyto!(previous_position, position)
            copyto!(previous_velocity, velocity)
            # The external SDE advances on the SAME increment column the structure is
            # driven by, so the reference and any ROM replaying these increments see one
            # path. `external_step` is the state the force is read at — the midpoint —
            # and `external_current` is carried to the next substep.
            external_step = external_state
            if evolve_external
                external_ou_step!(external_next, external_mid, external_current,
                    external_system.eigenvalues, external_Q, increment, time_step)
                external_step = external_mid
            end
            _implicit_midpoint_step!(
                position, velocity, evaluation_position, evaluation_velocity,
                state_views, previous_position, previous_velocity,
                force, linear_right_hand_side, update, work,
                model, base, factorisation, stiffness, damping,
                increment, time_step, external_step, degrees,
                iterations, tolerance, step;
                runaway_factor, krylov_products, gmres_restart, gmres_rtol)
            evolve_external && copyto!(external_current, external_next)
        end
        @views trajectory[:, 1, step + 1] .= position
        @views trajectory[:, 2, step + 1] .= velocity
    end
    return trajectory
end

# `(N, 2)` or `[x; ẋ]`. A length-`N` vector is rejected rather than read as "displacement,
# at rest": a reference whose initial velocity was guessed is the kind of defect that
# shows up as a factor in a convergence slope and nowhere else.
function _second_order_initial_state(y0::AbstractMatrix, dimension, ::Type{T}) where {T}
    size(y0) == (dimension, 2) || throw(DimensionMismatch(
        "`y0` is $(size(y0)); expected $((dimension, 2)) for a second-order model."))
    return Vector{T}(@view y0[:, 1]), Vector{T}(@view y0[:, 2])
end

"""
    integrate_full_order(model::NthOrderModel{2}, y0::AbstractVector, increments; kwargs...)

The stacked initial state `[x₀; ẋ₀]`, of length `2N`, reshaped onto the `(N, 2)` block
layout and forwarded. Everything else is the method above.

Two methods and not one with a `Union`: the first-order method of this same function takes
an untyped model and an `AbstractVector`, so a `Union{AbstractVector, AbstractMatrix}` here
would be more specific in the model argument and less specific in the state argument — an
ambiguity, and one that would only surface the first time somebody passed a stacked state
to a second-order model.
"""
function integrate_full_order(
        model::SecondOrderReference,
        y0::AbstractVector,
        increments::AbstractMatrix{<:Number};
        kwargs...
)
    dimension = model_dimension(_reference_base(model))
    length(y0) == 2 * dimension || throw(DimensionMismatch(
        "`y0` has length $(length(y0)); a second-order model of dimension $dimension " *
        "takes an $((dimension, 2)) matrix or a stacked `[x; ẋ]` of length " *
        "$(2 * dimension)."))
    # Column-major: `reshape` puts `y0[1:N]` in the displacement column and the rest in
    # the velocity column, which is exactly the stacking the docstring names.
    return integrate_full_order(
        model, reshape(y0, dimension, 2), increments; kwargs...)
end

# The force impulse `F_nl(x, v) Δt + Σ_ℓ F_ℓ(x, v) ΔZ^ℓ`, accumulated into `force`.
#
# Both loops start at degree 1, not 2: a degree-one term is one whose arguments are all
# external factors — a prescribed forcing through the external system, or the
# `load_scale_channel` that carries additive noise — and dropping it would silently
# integrate an unforced model. That is the bound `stochastic_invariance_error_residual` uses.
# The first-order reference started its drift loop at 2, which was harmless for MORFE's
# retired `FirstOrderModel` (whose `evaluate_nonlinear_terms!` returned early below degree
# 2 anyway) and a gap for an `NthOrderModel` carrying an external system; it was fixed at
# both files bound the loop the same way.
function _force_impulse!(
        force, work, model, base, state_vectors, increment, time_step,
        external_state, degrees)
    fill!(force, zero(eltype(force)))
    if !iszero(time_step)
        fill!(work, zero(eltype(work)))
        for degree in 1:degrees
            evaluate_nonlinear_terms!(work, model, degree, state_vectors, external_state)
        end
        @. force += work * increment[1]
    end
    for letter in 1:(length(increment) - 1)
        iszero(increment[letter + 1]) && continue
        fill!(work, zero(eltype(work)))
        for degree in 1:degrees
            evaluate_load_force_terms!(
                work, model, letter, degree, state_vectors, external_state)
        end
        @. force += work * increment[letter + 1]
    end
    return force
end

# `evaluate_nonlinear_terms!` has one method for the stochastic wrapper and one for a bare
# `NthOrderModel`; both take `(result, model, degree, state_vectors, external)`.

# One implicit-midpoint step, in place. `position`/`velocity` are advanced; everything
# else is scratch owned by the caller.
function _implicit_midpoint_step!(
        position, velocity, midpoint_position, midpoint_velocity, state_views,
        previous_position, previous_velocity,
        force, linear_right_hand_side, update, work,
        model, base, factorisation, stiffness, damping,
        increment, time_step, external_state, degrees,
        iterations, tolerance, step; runaway_factor = 1000, krylov_products = 10,
        gmres_restart = 30, gmres_rtol = 1.0e-3)
    T = eltype(position)
    half = time_step / 2

    # The state-independent part of the right-hand side, `-Δt(Kx + Cv) - ½Δt² K v`.
    mul!(work, stiffness, previous_position)
    @. linear_right_hand_side = -time_step * work
    mul!(work, damping, previous_velocity)
    @. linear_right_hand_side -= time_step * work
    mul!(work, stiffness, previous_velocity)
    @. linear_right_hand_side -= (time_step^2 / 2) * work

    # Explicit half step as the first guess.
    @. midpoint_position = previous_position + half * previous_velocity
    copyto!(midpoint_velocity, previous_velocity)

    converged = iterations == 1
    deviation = zero(real(T))
    # A sweep that runs away (a deviation beyond 10³ times the step's state, or not finite) is
    # stopped before the force is read at it — a finite-element force read at an overflowing
    # state raises rather than returns — and the fallback below starts from the guess.
    runaway = runaway_factor * max(maximum(abs, previous_position), maximum(abs, previous_velocity),
        one(real(T)))
    for _ in 1:iterations
        _force_impulse!(force, work, model, base, state_views, increment,
            time_step, external_state, degrees)
        @. update = linear_right_hand_side + force
        ldiv!(factorisation, update)
        # `v_mid = v + Δv/2`, `x_mid = x + ½Δt v_mid`.
        deviation = zero(real(T))
        scale = zero(real(T))
        @inbounds for index in eachindex(update)
            new_velocity = previous_velocity[index] + update[index] / 2
            new_position = previous_position[index] + half * new_velocity
            deviation = max(deviation,
                abs(new_velocity - midpoint_velocity[index]),
                abs(new_position - midpoint_position[index]))
            scale = max(scale, abs(new_velocity), abs(new_position))
            midpoint_velocity[index] = new_velocity
            midpoint_position[index] = new_position
        end
        if deviation <= tolerance * max(scale, one(real(T)))
            converged = true
            break
        end
        if iterations > 1 && !(deviation <= runaway)   # one sweep is exact, never a runaway
            @. midpoint_position = previous_position + half * previous_velocity
            copyto!(midpoint_velocity, previous_velocity)
            break
        end
    end
    if !converged
        deviation, converged = _newton_krylov_midpoint!(
            midpoint_position, midpoint_velocity, state_views,
            previous_position, previous_velocity,
            force, linear_right_hand_side, update, work,
            model, base, factorisation, increment, time_step, external_state, degrees,
            krylov_products * iterations, tolerance, runaway;
            restart = gmres_restart, rtol = gmres_rtol)
    end
    converged || _fixed_point_failure(step, deviation, iterations, tolerance)

    @. velocity = previous_velocity + update
    @. position = previous_position + time_step * midpoint_velocity
    return nothing
end

# A stalled midpoint fixed point, resolved by Newton–Krylov on the residual `u − Φ(u)` of the
# same map on `u = (x_mid, v_mid)`: restarted GMRES with Jacobian–vector products by finite
# differences of `Φ`, so each product is one force impulse and one solve with the factorised
# operator — the system is left-preconditioned by that operator and no Jacobian is assembled.
# A stall is a map whose Jacobian has an eigenvalue near or beyond the unit circle: on the
# blade, a stiff mode under a large increment of a white parametric-stiffness letter, where
# the sweeps' spectral radius reached 20 and Anderson acceleration (tried first) stalled
# too; Newton converges in a few dozen products. It starts from the
# sweeps' last iterate, or from the guess when they ran away, accepts by the loop's test, and
# is only ever reached after the loop fails, so a run whose fixed point converges is unchanged
# to the last bit. Returns the deviation reached and whether it met the tolerance; on success
# the midpoint buffers and `update` hold the converged step, as the loop leaves them.
function _newton_krylov_midpoint!(
        midpoint_position, midpoint_velocity, state_views,
        previous_position, previous_velocity,
        force, linear_right_hand_side, update, work,
        model, base, factorisation, increment, time_step, external_state, degrees,
        evaluations, tolerance, runaway; restart::Integer = 30, rtol = 1.0e-3)
    T = eltype(midpoint_position)
    R = real(T)
    n = length(midpoint_position)
    half = time_step / 2
    used = Ref(0)
    # `out = Φ(v)`; leaves the midpoint buffers at `v` and the step's `Δv` in `update`
    function map!(out, v)
        @views copyto!(midpoint_position, v[1:n])
        @views copyto!(midpoint_velocity, v[(n + 1):(2n)])
        _force_impulse!(force, work, model, base, state_views, increment,
            time_step, external_state, degrees)
        @. update = linear_right_hand_side + force
        ldiv!(factorisation, update)
        @inbounds for index in 1:n
            new_velocity = previous_velocity[index] + update[index] / 2
            out[n + index] = new_velocity
            out[index] = previous_position[index] + half * new_velocity
        end
        used[] += 1
        return out
    end
    admissible(v) = all(isfinite, v) && maximum(abs, v) <= runaway
    u = vcat(midpoint_position, midpoint_velocity)
    image = similar(u)
    probe = similar(u)
    deviation = R(Inf)
    while used[] < evaluations
        admissible(u) || return deviation, false
        map!(image, u)
        deviation = zero(R)
        scale = zero(R)
        @inbounds for index in eachindex(u)
            deviation = max(deviation, abs(image[index] - u[index]))
            scale = max(scale, abs(image[index]))
        end
        if deviation <= tolerance * max(scale, one(R))
            @views copyto!(midpoint_position, image[1:n])
            @views copyto!(midpoint_velocity, image[(n + 1):(2n)])
            return deviation, true
        end
        step_scale = sqrt(eps(R)) * (1 + norm(u))
        jacobian_product(w) = (magnitude = norm(w);
            magnitude == 0 ? zero(w) :
            (h = step_scale / magnitude; map!(probe, u .+ h .* w);
                w .- (probe .- image) ./ h))
        u = u .+
            _gmres(jacobian_product, image .- u, restart, evaluations - used[], R(rtol))
    end
    return deviation, false
end

# Windowed GMRES on `A(w) = b`, at most `budget` products, to a relative residual `rtol`;
# the small least-squares problem of each Arnoldi step solved directly (it is at most
# `restart` columns), which serves real and complex systems alike.
function _gmres(A, b, restart, budget, rtol)
    w = zero(b)
    target = rtol * norm(b)
    target == 0 && return w
    r = copy(b)
    applied = 0
    while applied < budget
        beta = norm(r)
        beta <= target && break
        basis = [r ./ beta]
        hessenberg = zeros(eltype(b), restart + 1, restart)
        y = zeros(eltype(b), 0)
        for j in 1:restart
            q = A(basis[j])
            applied += 1
            for i in 1:j
                hessenberg[i, j] = dot(basis[i], q)
                q .-= hessenberg[i, j] .* basis[i]
            end
            hessenberg[j + 1, j] = norm(q)
            rhs = zeros(eltype(b), j + 1)
            rhs[1] = beta
            y = hessenberg[1:(j + 1), 1:j] \ rhs
            residual = norm(rhs .- hessenberg[1:(j + 1), 1:j] * y)
            (residual <= target || applied >= budget || iszero(hessenberg[j + 1, j])) &&
                break
            push!(basis, q ./ hessenberg[j + 1, j])
        end
        for (i, coefficient) in enumerate(y)
            w .+= coefficient .* basis[i]
        end
        applied >= budget && break
        r = b .- A(w)              # the true residual the next cycle restarts from
        applied += 1
    end
    return w
end

function _fixed_point_failure(step, deviation, iterations, tolerance)
    throw(ErrorException(
        "The midpoint fixed point did not converge at step $step: $iterations " *
        "iteration(s) (and Newton–Krylov after them) left " *
        "a relative deviation of $deviation against a tolerance of " *
        "$tolerance. Raise `substeps` (which refines without changing the realisation), " *
        "or `max_iterations`. It is not made to return the unresolved state: every " *
        "figure downstream would be drawn against it."))
end
