# =============================================================================
# (iii) The Stratonovich reading, pinned
# =============================================================================
#
# The midpoint evaluation of a multiplicative field is what makes the reference
# Stratonovich. A left-endpoint evaluation, `F_ℓ(x)` in place of `F_ℓ(x_mid)`, converges
# to the Itô solution of the same symbols instead, and the difference is the conversion
# drift `½ Σ_ℓ ∂F_ℓ · M⁻¹ F_ℓ`. That failure has no symptom: both trajectories are smooth,
# both are stable, and both have the right variance to two digits.
#
# **The brief asks for one model here and it is not enough, which this file records rather
# than works around.** For stiffness noise `K(1 + f Ḃ)` the conversion drift is
# *structurally zero*: in companion coordinates the field is `g(U) = [0; −f M⁻¹ K x]`, so
# `∂g/∂U` reads the displacement block while `g` itself lives entirely in the velocity
# block, and `∂g · g = 0` identically. The left-endpoint variant of that model therefore
# disagrees only at `O(f Δt)` — linear in `f`, and a discretisation difference rather than
# a drift defect. Asserting `f²` on it would be asserting something false.
#
# So both channels are run. The stiffness channel is the brief's, and what it pins is the
# structural zero. A **velocity** channel `(C + f M Ḃ) ẋ` has `g(U) = [0; −f v]` and
# `∂g · g = [0; f² v] ≠ 0`; its left-endpoint variant carries the drift, growing like
# `f²`, and it is that one that pins the convention.

# The left-endpoint variant: the same implicit solve, the same factorisation, the same
# realisation, with the field read at the interval's start. It lives here rather than
# behind a keyword because it is a scheme the package must never offer.
function left_endpoint_variant(model, initial, increments; substeps::Integer = 1)
    base = deterministic_model(model)
    stiffness, damping, mass = base.linear_terms
    field = load_contribution(model, 1)
    displacement_block, velocity_block = field.linear_terms
    step_size = real(increments[1, 1]) / substeps
    effective = lu(mass + (step_size / 2) * damping + (step_size^2 / 4) * stiffness)
    dimension = size(stiffness, 1)
    steps = size(increments, 2)
    position = Vector{ComplexF64}(initial[:, 1])
    velocity = Vector{ComplexF64}(initial[:, 2])
    trajectory = Array{ComplexF64, 3}(undef, dimension, 2, steps + 1)
    trajectory[:, 1, 1] .= position
    trajectory[:, 2, 1] .= velocity
    for step in 1:steps
        driving = increments[2, step] / substeps
        for _ in 1:substeps
            force = (displacement_block * position + velocity_block * velocity) * driving
            update = effective \ (-step_size * (stiffness * position + damping * velocity)
                      -
                      (step_size^2 / 2) * (stiffness * velocity) + force)
            position = position + step_size * (velocity + update / 2)
            velocity = velocity + update
        end
        trajectory[:, 1, step + 1] .= position
        trajectory[:, 2, step + 1] .= velocity
    end
    return trajectory
end

# `(C + f M Ḃ) ẋ`: multiplicative damping. The one channel on this pencil whose
# Itô–Stratonovich correction is not structurally zero.
function two_dof_velocity_noise(fraction::Real)
    stiffness, damping, mass = reference_pencil()
    base = linear_model((stiffness, damping, mass), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        linear_terms = (zero(stiffness), -ComplexF64(fraction) * mass))
    return StochasticFullOrderModel(base, (noise,))
end

function log_log_slope(abscissa, ordinate)
    x = log.(abscissa)
    y = log.(ordinate)
    centred_x = x .- sum(x) / length(x)
    centred_y = y .- sum(y) / length(y)
    return sum(centred_x .* centred_y) / sum(centred_x .^ 2)
end

@testset "(iii) the Stratonovich reading" begin
    step_size = 1.0e-3
    steps = 4000
    increments = zeros(Float64, 2, steps)
    increments[1, :] .= step_size
    increments[2, :] .= sqrt(step_size) .* randn(MersenneTwister(3), steps)
    initial = ComplexF64[0.1 0.0; 0.0 0.0]
    rest = ComplexF64[0.0]
    fractions = [0.05, 0.1, 0.2, 0.4]

    @testset "agreement with the Heun on the companion form" begin
        for fraction in (0.1, 0.3)
            model = two_dof_multiplicative(fraction)
            lift = companion_lift(model)
            errors = map((1, 4, 16)) do refinement
                block = integrate_full_order(model, initial, increments;
                    external_state = rest, substeps = refinement)
                companion = heun_first_order(lift, ComplexF64[0.1, 0.0, 0.0, 0.0],
                    increments; external_state = rest, substeps = refinement)
                relative_deviation(block[:, 1, :], companion[1:2, :])
            end
            # Both schemes read the field at a Stratonovich point, so they converge to the
            # same trajectory; the single commutative channel makes that convergence
            # second order rather than the strong order 1 a general channel would give.
            @test errors[1] < 1.0e-3
            ratios = errors[1:(end - 1)] ./ errors[2:end]
            @test all(>(8.0), ratios)
        end
    end

    @testset "stiffness noise: the conversion drift is structurally zero" begin
        # `∂g · g = 0`, checked numerically on the companion field rather than asserted
        # from the algebra above: `g(U) = [0; −f M⁻¹ K x]` has no displacement component,
        # and `∂g/∂U` reads only the displacement block.
        fraction = 0.3
        model = two_dof_multiplicative(fraction)
        base = deterministic_model(model)
        stiffness, _, mass = base.linear_terms
        field(state) = vcat(zeros(ComplexF64, 2),
            -ComplexF64(fraction) * (mass \ (stiffness * state[1:2])))
        jacobian = zeros(ComplexF64, 4, 4)
        for column in 1:4
            direction = zeros(ComplexF64, 4)
            direction[column] = 1
            jacobian[:, column] .= field(direction)
        end
        sample = ComplexF64[0.3, -0.2, 0.7, 0.1]
        @test maximum(abs, jacobian * field(sample)) < 1.0e-14

        # So the left-endpoint gap is linear in `f`, not quadratic, and it is a
        # discretisation difference: it vanishes as the stored segments are resolved.
        gaps = map(fractions) do value
            model = two_dof_multiplicative(value)
            midpoint = integrate_full_order(model, initial, increments;
                external_state = rest)
            variant = left_endpoint_variant(model, initial, increments)
            maximum(abs, midpoint[:, 1, :] .- variant[:, 1, :])
        end
        @test 0.7 < log_log_slope(fractions, gaps) < 1.4

        refined = map((1, 4, 16)) do refinement
            midpoint = integrate_full_order(model, initial, increments;
                external_state = rest, substeps = refinement)
            variant = left_endpoint_variant(model, initial, increments;
                substeps = refinement)
            maximum(abs, midpoint[:, 1, :] .- variant[:, 1, :])
        end
        # `O(Δt)`: a sixteen-fold refinement of the segments takes it down by sixteen.
        @test refined[1] / refined[end] > 10
    end

    @testset "velocity noise: the left endpoint carries an f² drift" begin
        gaps = map(fractions) do value
            model = two_dof_velocity_noise(value)
            midpoint = integrate_full_order(model, initial, increments;
                external_state = rest)
            variant = left_endpoint_variant(model, initial, increments)
            maximum(abs, midpoint[:, 1, :] .- variant[:, 1, :])
        end
        # The conversion drift is `½ f² v`; the measured exponent is the falsifier of the
        # whole convention, and the window is wide enough to survive the `O(f)`
        # discretisation difference riding along beneath it.
        @test 1.6 < log_log_slope(fractions, gaps) < 2.4
        # And it is not a small effect at the resolution every figure is drawn at: at
        # `f = 0.4` the two readings part company by more than half a percent of the
        # initial displacement.
        @test gaps[end] > 5.0e-3 * 0.1

        # The midpoint reading is the one the Heun agrees with. If the roles were
        # reversed — if Heun matched the left endpoint — the package would be integrating
        # Itô while calling itself Stratonovich, and nothing else here would say so.
        model = two_dof_velocity_noise(0.3)
        lift = companion_lift(model)
        midpoint = integrate_full_order(model, initial, increments; external_state = rest)
        variant = left_endpoint_variant(model, initial, increments)
        companion = heun_first_order(lift, ComplexF64[0.1, 0.0, 0.0, 0.0], increments;
            external_state = rest)
        to_midpoint = relative_deviation(midpoint[:, 1, :], companion[1:2, :])
        to_variant = relative_deviation(variant[:, 1, :], companion[1:2, :])
        @test to_midpoint < to_variant / 10
    end
end
