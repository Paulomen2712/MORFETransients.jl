# =============================================================================
# (ii) Additive noise against `ModalClosure`'s exact φ₁ filter
# =============================================================================
#
# For a linear pencil with an additive channel, every companion mode obeys
# `dq = λ q dt + b dZ`, and under the package's piecewise-linear path convention the input
# rate is constant over a stored segment, so `ModalClosure`'s
# `q⁺ = e^{λΔt} q + φ₁(λΔt) b ΔZ` is the *exact* map of that segment. There is no
# integrator error in it at all. Comparing the reference against it therefore measures the
# reference alone, on every mode, and that is the whole content of this file.
#
# **One correction to the brief, recorded here because it changes what is asserted.** The
# brief says the two agree "to 1e-10 at any `dt` (the piecewise-linear path makes both
# exact)". The path convention makes the *forcing* exactly representable; it does not make
# the implicit midpoint step exact for the pencil, which is the Padé(1,1) approximation of
# both `e^{λΔt}` and `φ₁(λΔt)` and carries the trapezoidal rule's own `O(Δt²)`. So the
# 1e-10 is asserted at a stated resolution — `substeps = 256` on a 1 ms grid, an effective
# `3.9 µs` — and the second-order approach to the filter is asserted across a ladder,
# which is the statement that actually has content.

@testset "(ii) additive noise against the exact φ₁ filter" begin
    model = two_dof_additive()
    noise_scale = 0.7
    closure, _, _ = companion_modal_closure(model, LOAD_DIRECTION, noise_scale)

    step_size = 1.0e-3
    steps = 1000
    increments = zeros(Float64, 2, steps)
    increments[1, :] .= step_size
    increments[2, :] .= sqrt(step_size) .* randn(MersenneTwister(11), steps)
    initial = zeros(ComplexF64, 2, 2)
    rest = zeros(ComplexF64, 4)

    exact = propagate_modal_closure(closure, rest, increments)
    magnitude = maximum(abs, exact)

    modal(trajectory) = closure.projector * companion_state(trajectory)
    mode_errors(trajectory) = [maximum(abs, view(modal(trajectory), mode, :) .-
                                            view(exact, mode, :)) / magnitude
                               for mode in 1:length(closure.eigenvalues)]

    @testset "the filter is a real comparison" begin
        # Four distinct modes, two well-separated frequencies, and a response that is not
        # numerically zero: without these the agreement below would be agreement about
        # nothing.
        @test length(closure.eigenvalues) == 4
        @test magnitude > 1.0e-3
        frequencies = sort(unique(round.(abs.(imag.(closure.eigenvalues)); digits = 3)))
        @test length(frequencies) == 2
        @test frequencies[2] / frequencies[1] > 4
    end

    @testset "every mode, to 1e-10, at an effective 3.9 µs step" begin
        fine = integrate_full_order(model, initial, increments;
            external_state = ComplexF64[noise_scale], substeps = 256)
        errors = mode_errors(fine)
        @test length(errors) == 4
        @test maximum(errors) < 1.0e-10
    end

    @testset "second order in the step, mode by mode" begin
        ladder = map((1, 4, 16, 64)) do refinement
            mode_errors(integrate_full_order(model, initial, increments;
                external_state = ComplexF64[noise_scale], substeps = refinement))
        end
        for mode in 1:4
            ratios = [ladder[k][mode] / ladder[k + 1][mode] for k in 1:(length(ladder) - 1)]
            # Four-fold refinement, second order: a factor 16 per rung.
            @test all(>(13.0), ratios)
            @test all(<(19.0), ratios)
        end
    end

    @testset "the additive channel costs one solve per step" begin
        # No force here reads the state — the channel is `G σ` through a frozen external
        # coordinate — so the midpoint fixed point has nothing to iterate on and the
        # propagator takes exactly one solve. Asserted on the predicate itself rather than
        # only on the trajectory: an over-cautious predicate would still give the right
        # answer, at up to eight times the cost, and nothing else here would notice.
        reads_state = MORFETransients.FullOrderReference._state_dependent_forces
        @test !reads_state(model)
        @test reads_state(two_dof_cubic())
        @test reads_state(two_dof_multiplicative(0.3))
        capped = integrate_full_order(model, initial, increments;
            external_state = ComplexF64[noise_scale], max_iterations = 1)
        uncapped = integrate_full_order(model, initial, increments;
            external_state = ComplexF64[noise_scale])
        @test capped == uncapped
    end
end
