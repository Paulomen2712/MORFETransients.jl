# =============================================================================
# (i) The second-order reference against the first-order Heun on the lift
# =============================================================================
#
# The claim is that `integrate_full_order` on `NthOrderModel{2}` integrates the same
# system the moved Heun integrates on the companion form, and does so at second order.
# The driver is a Gaussian pulse through the noise-scale channel — a path of *bounded
# variation*, deliberately: with a BV driver there is no Itô/Stratonovich question at all,
# so a failure here is a failure of the step and not of the reading. The reading is
# `test_multiplicative_stratonovich.jl`'s subject.

@testset "(i) second order against the first-order Heun on the lift" begin
    model = two_dof_cubic()
    scale = ComplexF64[1.0]
    step_size = 1.0e-3
    steps = 2000
    increments = increment_matrix(
        gaussian_force_increments(step_size, 4.0, 1.0, 0.15), steps)
    initial = zeros(ComplexF64, 2, 2)

    # The companion lift. `(3, 0)` on two blocks becomes `(3,)` on the stacked vector, and
    # the force lands in row 3 — the first velocity equation — because `n_fom = 2`.
    lifted_cubic = MLM.MultilinearMap(
        (result, a, b, c) -> (result[3] -= CUBIC_STIFFNESS * a[1] * b[1] * c[1]),
        (3,); fully_asymmetric = false)
    lifted_load = load_scale_channel(
        ComplexF64[0.0, 0.0, LOAD_DIRECTION[1], LOAD_DIRECTION[2]]; order = 1)
    lift = companion_lift(model;
        nonlinear_terms = (lifted_cubic,),
        noise_nonlinear_terms = ((lifted_load,),))

    trajectory = integrate_full_order(
        model, initial, increments; external_state = scale)
    heun = heun_first_order(
        lift, zeros(ComplexF64, 4), increments; external_state = scale)

    @testset "shape and layout" begin
        @test size(trajectory) == (2, 2, steps + 1)
        # The pulse is genuinely felt: a reference that returned the initial state would
        # agree with everything below to machine precision.
        @test maximum(abs, trajectory[:, 1, :]) > 1.0
        @test all(iszero, trajectory[:, :, 1])
        # `[x; ẋ]` and `(N, 2)` are the same initial state.
        @test integrate_full_order(model, zeros(ComplexF64, 4), increments;
            external_state = scale) ≈ trajectory
    end

    @testset "agreement with the lifted Heun" begin
        # Two second-order schemes on the same system differ at `O(Δt²)`; at `Δt = 1e-3`
        # on this pencil that is a few parts in `1e6`, and the bound is set an order of
        # magnitude above the measured value rather than at it.
        @test relative_deviation(trajectory[:, 1, :], heun[1:2, :]) < 1.0e-4
        @test relative_deviation(trajectory[:, 2, :], heun[3:4, :]) < 1.0e-4
    end

    @testset "second order under substeps 1, 2, 4" begin
        # The rate is measured against the scheme refined 64-fold on the *same* stored
        # path, not against the Heun: comparing two schemes measures their difference,
        # which is second order for a different reason and would pass a first-order step.
        converged = integrate_full_order(
            model, initial, increments; external_state = scale, substeps = 64)
        errors = map((1, 2, 4)) do refinement
            coarse = integrate_full_order(model, initial, increments;
                external_state = scale, substeps = refinement)
            relative_deviation(coarse[:, 1, :], converged[:, 1, :])
        end
        ratios = errors[1:(end - 1)] ./ errors[2:end]
        @test all(>(3.6), ratios)
        @test all(<(4.4), ratios)
    end

    @testset "substeps do not change the realisation" begin
        # `substeps` splits each stored increment into equal pieces of the *same* straight
        # segment, so the driving path is bit-for-bit the one the stored increments
        # describe. Splitting the matrix by hand and running at `substeps = 1` must
        # therefore reproduce the refined run exactly at the stored sample times.
        refined = refine_increments(increments, 4)
        by_hand = integrate_full_order(
            model, initial, refined; external_state = scale)
        by_keyword = integrate_full_order(
            model, initial, increments; external_state = scale, substeps = 4)
        @test by_hand[:, :, 1:4:end] ≈ by_keyword rtol=1e-12
    end

    @testset "rejected inputs" begin
        @test_throws ArgumentError integrate_full_order(
            model, initial, increments; external_state = scale, scheme = :verlet)
        @test_throws ArgumentError integrate_full_order(
            model, initial, increments; external_state = scale, substeps = 0)
        # An `NthOrderModel` with an external system and no `external_state` is the
        # failure that would otherwise surface as "Term expects external arguments".
        @test_throws ArgumentError integrate_full_order(model, initial, increments)
        # A length-`N` initial state is rejected rather than read as "at rest".
        @test_throws DimensionMismatch integrate_full_order(
            model, zeros(ComplexF64, 2), increments; external_state = scale)
        @test_throws DimensionMismatch integrate_full_order(
            model, zeros(ComplexF64, 2, 3), increments; external_state = scale)
        @test_throws DimensionMismatch integrate_full_order(
            model, initial, increments[1:1, :]; external_state = scale)
        @test_throws DimensionMismatch integrate_full_order(
            model, initial, increments; external_state = ComplexF64[1.0, 2.0])
    end
end
