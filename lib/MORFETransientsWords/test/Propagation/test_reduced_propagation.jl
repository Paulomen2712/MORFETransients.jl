module ReducedPropagationTests

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using MORFETransientsWords: multiindex_set
import MORFETransientsWords           # the module name, for the qualified names below
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# The scalar Ornstein-Uhlenbeck system `dz = lambda*z*dt + sigma*(dB or z dB)`, solved so
# that the propagator has real coefficients to run on. `multiplicative = true` together
# with the resonance flag puts the noise in the reduced dynamics; without the flag, or on
# an unflagged noise-scale channel, it stays in the parametrisation. The three gauge testsets below vary
# one of (model, flags, initial state) at a time, because varying more than one at once is
# how the earlier version of them measured a real ratio and attributed it to the wrong
# cause.
@testset "unit_signature" begin
    words = words_up_to_degree(1, 4)
    signature = unit_signature(ComplexF64, words)
    @test length(signature) == length(words)
    @test signature[WD.EMPTY_WORD_ID] == 1
    @test all(iszero, signature[2:end])
    @test sum(signature) == 1

    # It is the multiplicative identity of the signature algebra: concatenating it on
    # either side must leave the other factor untouched, term by term. That is the
    # property a restart relies on, so it is asserted rather than assumed.
    plan = SignaturePlan(words)
    other = straight_segment_signature!(
        Vector{ComplexF64}(undef, length(words)), ComplexF64[0.01, 0.2], plan)
    product = chen_concatenate!(
        Vector{ComplexF64}(undef, length(words)), signature, other, plan)
    @test product ≈ other
    product_right = chen_concatenate!(
        Vector{ComplexF64}(undef, length(words)), other, signature, plan)
    @test product_right ≈ other

    @test unit_signature(words) isa Vector{ComplexF64}
    @test_throws DimensionMismatch unit_signature!(zeros(ComplexF64, 2), words)
end

@testset "IntegrationCache" begin
    fixture = ou_solution(; multiplicative = true)
    cache = IntegrationCache(fixture.W, fixture.R)
    words = word_set(fixture.R.poly)
    @test eltype(cache) == ComplexF64
    @test length(cache.signature) == length(words)
    @test length(cache.local_signature) == length(words)
    # The double buffer is required, not an optimisation: `chen_concatenate!` refuses a
    # result that aliases either input.
    @test cache.signature !== cache.next_signature
    @test size(cache.fields) == (1, words.noise_count + 1)
    @test IntegrationCache(ComplexF64, fixture.W, fixture.R) isa IntegrationCache
end

@testset "integrate_reduced! reproduces window_signatures" begin
    fixture = ou_solution(; multiplicative = true)
    cache = IntegrationCache(fixture.W, fixture.R)
    words = word_set(fixture.R.poly)
    plan = SignaturePlan(words)
    increments = brownian_matrix(600, 0.001)

    # The signature history the propagator carries alongside the state must be the same
    # array `window_signatures` would produce over the same increments (one window).
    trajectory, signatures = integrate_reduced(
        fixture.R, ComplexF64[0], increments, cache)
    @test signatures ≈ window_signatures(increments, plan; restart_steps = 600)
    @test size(trajectory) == (1, 601)
    @test signatures[WD.EMPTY_WORD_ID, 1] == 1
end

@testset "integrate_reduced! integrates the reduced dynamics" begin
    # With the noise in the reduced dynamics, `dz = lambda z dt + sigma z dB`, whose
    # Stratonovich solution is `z_t = z_0 exp(lambda t + sigma B_t)` exactly. That closed
    # form is an oracle the integrator knows nothing about.
    fixture = ou_solution(; multiplicative = true, flag_resonance = true)
    cache = IntegrationCache(fixture.W, fixture.R)
    dt, n_steps = 0.0002, 5000
    increments = brownian_matrix(n_steps, dt; seed = 11)
    trajectory, _ = integrate_reduced(
        fixture.R, ComplexF64[1], increments, cache)

    brownian = cumsum(@view increments[2, :])
    times = dt .* (1:n_steps)
    exact = exp.(fixture.lambda .* times .+ fixture.sigma .* brownian)
    relative = maximum(abs, vec(trajectory)[2:end] .- exact) / maximum(abs, exact)
    @test relative < 5e-3

    # Halving the step must reduce that error: a scheme that had converged to the Ito
    # solution instead would sit at a fixed offset no refinement removes.
    fine = brownian_matrix(2 * n_steps, dt / 2; seed = 11)
    fine_trajectory, _ = integrate_reduced(
        fixture.R, ComplexF64[1], fine, cache)
    fine_brownian = cumsum(@view fine[2, :])
    fine_exact = exp.(
        fixture.lambda .* (dt / 2) .* (1:(2 * n_steps)) .+
        fixture.sigma .* fine_brownian)
    fine_relative = maximum(abs, vec(fine_trajectory)[2:end] .- fine_exact) /
                    maximum(abs, fine_exact)
    @test fine_relative < relative
end

@testset "the exponential step is ModalClosure's segment map on a linear additive R" begin
    # `dz = λ z dt + σ dB` with σ in the reduced dynamics (the additive gauge on the
    # noise-scale channel). The exponential Heun step then has NO nonlinear remainder — the
    # drift's linear part is `λ` exactly and the noise column is the constant `σ` — so the
    # corrector's average of two identical kicks is `φ₁(λΔt) σ ΔB` and the step must equal
    # `LinearModalClosure`'s `e^{λΔt} z + φ₁(λΔt) σ ΔB` to round-off, step by step. This is
    # the "one convention": the reduced integrator,
    # the modal closure and the OU reference step all take the same segment map.
    fixture = ou_solution(; multiplicative = false, flag_resonance = true)
    cache = IntegrationCache(fixture.W, fixture.R)
    L = linear_drift(fixture.R)
    @test size(L) == (2, 2)
    @test L[1, 1] ≈ fixture.lambda
    @test L[2, 2] == 0            # the frozen scale coordinate has no drift
    @test L[1, 2] == 0 && L[2, 1] == 0

    dt, n_steps = 0.01, 400
    increments = brownian_matrix(n_steps, dt; seed = 5)
    sigma0 = 1.0
    trajectory, _ = integrate_reduced(
        fixture.R, ComplexF64[0.7, sigma0], increments, cache)
    closure = LinearModalClosure(
        [ComplexF64(fixture.lambda)], reshape(ComplexF64[1], 1, 1),
        reshape(ComplexF64[1], 1, 1), reshape(ComplexF64[1], 1, 1),
        reshape(ComplexF64[fixture.sigma * sigma0], 1, 1))
    history = propagate_modal_closure(closure, ComplexF64[0.7], increments)
    @test maximum(abs, trajectory[1, :] .- history[1, :]) < 1e-13
    # And the reduced-only propagator takes the same step.
    lean = integrate_reduced_trajectory(
        fixture.R, ComplexF64[0.7, sigma0], increments, cache)
    @test maximum(abs, lean[1, :] .- history[1, :]) < 1e-13
    # The scale coordinate is frozen exactly, not to round-off.
    @test all(==(sigma0), trajectory[2, :])

    # `φ₁` is computed once per distinct `Δt` and cached: one entry for a uniform path.
    @test length(cache.exponentials) == 1
    E, Φ = MORFETransientsWords.WordIntegration._step_operators!(cache, dt)
    @test E[1, 1] ≈ exp(fixture.lambda * dt)
    @test Φ[1, 1] ≈ expm1(fixture.lambda * dt) / (fixture.lambda * dt)
    @test E[2, 2] == 1 && Φ[2, 2] == 1
end

@testset "integrate_reduced! validates its arguments" begin
    fixture = ou_solution(; multiplicative = true)
    cache = IntegrationCache(fixture.W, fixture.R)
    words = word_set(fixture.R.poly)
    increments = brownian_matrix(10, 0.01)
    trajectory = Matrix{ComplexF64}(undef, 1, 11)
    signatures = Matrix{ComplexF64}(undef, length(words), 11)

    @test_throws DimensionMismatch integrate_reduced!(
        Matrix{ComplexF64}(undef, 1, 5), signatures, fixture.R,
        ComplexF64[0], increments, cache)
    @test_throws DimensionMismatch integrate_reduced!(
        trajectory, Matrix{ComplexF64}(undef, 2, 11), fixture.R,
        ComplexF64[0], increments, cache)
    @test_throws DimensionMismatch integrate_reduced!(
        trajectory, signatures, fixture.R, ComplexF64[0, 0], increments, cache)
    # One driving channel is not enough for a one-noise word set: it needs drift plus one.
    @test_throws DimensionMismatch integrate_reduced!(
        trajectory, signatures, fixture.R, ComplexF64[0],
        reshape(fill(0.01, 10), 1, 10), cache)
end

@testset "reconstruct_trajectory!" begin
    fixture = ou_solution()
    cache = IntegrationCache(fixture.W, fixture.R)
    increments = brownian_matrix(400, 0.001)
    trajectory, signatures = integrate_reduced(
        fixture.R, ComplexF64[0, 1], increments, cache)
    states = reconstruct_trajectory(fixture.W, trajectory, signatures, cache)
    @test size(states) == (1, 1, 401)
    @test all(isfinite, states)

    # The additive anchor makes `U` the exact Ornstein-Uhlenbeck path even though the
    # reduced state stays at the origin: with no resonance flags, `R` carries no noise at
    # all and the whole response lives in the parametrisation.
    @test all(iszero, @view trajectory[1, :])
    @test all(==(1), @view trajectory[2, :])
    dt = increments[1, 1]
    exact = zeros(ComplexF64, 401)
    for step in 1:400
        exact[step + 1] = exp(fixture.lambda * dt) * exact[step] +
                          fixture.sigma * exp(fixture.lambda * dt / 2) *
                          increments[2, step]
    end
    @test maximum(abs, vec(states) .- exact) / maximum(abs, exact) < 1e-3

    @test_throws DimensionMismatch reconstruct_trajectory!(
        Array{ComplexF64, 3}(undef, 1, 1, 5), fixture.W,
        trajectory, signatures, cache)
end

function reduced_coefficient(fixture)
    nvar = length(first(multiindex_set(fixture.R).exponents))
    exponent = nvar == 1 ? SVector(1) : SVector(0, 1)
    abs(
        coefficients(fixture.R)[1,
        monomial_id(multiindex_set(fixture.R), exponent),
        word_id(word_set(fixture.R.poly), Word(1))])
end

@testset "the resonance flags decide the gauge, with the model held fixed" begin
    # One model, one initial state, one realisation. The only thing that changes is
    # whether the linear monomial is flagged.
    flagged = ou_solution(; multiplicative = true, flag_resonance = true)
    bare = ou_solution(; multiplicative = true, flag_resonance = false)

    @test reduced_coefficient(flagged) ≈ 0.3
    @test reduced_coefficient(bare) ≈ 0 atol = 1e-14
end

@testset "the noise-scale resonance flag selects the additive gauge" begin
    flagged = ou_solution(; multiplicative = false, flag_resonance = true)
    bare = ou_solution(; multiplicative = false, flag_resonance = false)

    @test reduced_coefficient(flagged) ≈ 0.3
    @test reduced_coefficient(bare) ≈ 0 atol = 1e-14
    @test coefficients(flagged.R) != coefficients(bare.R)
    @test coefficients(flagged.W) != coefficients(bare.W)
end

@testset "linear modal closure preserves omitted-state memory" begin
    lambda = -0.5
    forcing = 0.3
    modes = reshape(ComplexF64[0, 1], 2, 1)
    left_modes = copy(modes)
    mass = Matrix{ComplexF64}(I, 2, 2)
    input = ComplexF64[0, forcing]
    closure = LinearModalClosure(
        ComplexF64[lambda], modes, left_modes, mass, input)

    dt = 0.01
    steps = 100
    input_rate = 0.7
    increments = zeros(Float64, 2, steps)
    increments[1, :] .= dt
    increments[2, :] .= input_rate * dt
    initial = ComplexF64[2, 1.2]
    history = propagate_modal_closure(closure, initial, increments)

    # Closed form of qdot = lambda*q + forcing*input_rate. This checks the exact
    # exponential segment map rather than another implementation of the recurrence.
    t = steps * dt
    expected = exp(lambda * t) * initial[2] +
               forcing * input_rate * expm1(lambda * t) / lambda
    @test history[1, end] ≈ expected atol=1e-13
    @test history[1, 1] == initial[2]

    # The reconstructed state deliberately already contains a local slave response.
    # Applying the closure must replace that coordinate, not add the persistent one on
    # top of it. The master row is outside the closure subspace and stays bit-identical.
    states = Matrix{ComplexF64}(undef, 2, steps + 1)
    states[1, :] .= range(2.0, 3.0; length = steps + 1)
    states[2, :] .= 0.25
    closed = apply_modal_closure(states, closure, history)
    @test closed[1, :] == states[1, :]
    @test closed[2, :] ≈ vec(history)
    @test closure.projector * closed ≈ history

    in_place = copy(states)
    apply_modal_closure!(in_place, in_place, closure, history)
    @test in_place ≈ closed

    @test_throws DimensionMismatch LinearModalClosure(
        ComplexF64[lambda, lambda], modes, left_modes, mass, input)
    @test_throws ArgumentError LinearModalClosure(
        ComplexF64[lambda], modes, 2left_modes, mass, input)
    @test_throws DimensionMismatch propagate_modal_closure(
        closure, ComplexF64[1], increments)
    bad_increments = copy(increments)
    bad_increments[1, 2] = -dt
    @test_throws ArgumentError propagate_modal_closure(
        closure, initial, bad_increments)
    @test_throws DimensionMismatch apply_modal_closure(
        states, closure, history[:, 1:(end - 1)])
end

@testset "integrate_reduced_trajectory is exact, and flat in the word count" begin
    # `R` is zero above word level one, so the reduced field reads only the empty word and
    # the one-letter ones. `integrate_reduced_trajectory` carries exactly those and skips
    # the Chen recurrence and the signature history entirely.
    #
    # **The claim is exactness, not approximation**, so the assertion is bit-equality and
    # not a tolerance. A tolerance here would let a genuine drift hide.
    increments = brownian_matrix(1000, 0.001; seed = 21)
    for multiplicative in (false, true)
        fixture = ou_solution(; multiplicative,
            flag_resonance = multiplicative)
        cache = IntegrationCache(fixture.W, fixture.R)
        # The multiplicative fixture has no external system, so `NVAR` is 1 there and 2 on
        # the additive one. Read it off the solution rather than assuming.
        nvar = size(coefficients(fixture.R), 1)
        z0 = nvar == 1 ? ComplexF64[1] : ComplexF64[0, 1]
        full, _ = integrate_reduced(
            fixture.R, z0, increments, cache)
        fast = integrate_reduced_trajectory(
            fixture.R, z0, increments, cache)
        @test fast == full
    end

    # And the saving is real: the full form allocates an `n_words x n_steps` history, the
    # fast one allocates one trajectory. This is the README's cost claim -- `N_A * pn` per
    # sample **whatever the truncation degree** -- and it was true of nothing until now.
    fixture = ou_solution()
    cache = IntegrationCache(fixture.W, fixture.R)
    z0 = ComplexF64[0, 1]
    integrate_reduced(fixture.R, z0, increments, cache)
    integrate_reduced_trajectory(fixture.R, z0, increments, cache)
    full_bytes = @allocated integrate_reduced(fixture.R, z0, increments, cache)
    fast_bytes = @allocated integrate_reduced_trajectory(
        fixture.R, z0, increments, cache)
    @test fast_bytes < full_bytes
    # The trajectory is `nvar x (n_steps + 1)` complex, and the fast form should be within
    # a small factor of exactly that -- not of the word count.
    trajectory_bytes = 16 * length(z0) * (size(increments, 2) + 1)
    @test fast_bytes < 4 * trajectory_bytes

    # A hand-built `R` with content above word level one is carried through the prefix closure
    # of its support (test A2: a deep `R` never throws), not silently truncated: the
    # trajectory equals the full-signature propagator's.
    poisoned = ou_solution()
    words = word_set(poisoned.R.poly)
    deep = findfirst(id -> words.levels[id] > 1, eachindex(words))
    @test deep !== nothing                                     # the fixture has a word above level one: the check below runs
    coefficients(poisoned.R)[1, 1, deep] = 1.0
    cache = IntegrationCache(poisoned.W, poisoned.R)
    @test integrate_reduced_trajectory(poisoned.R, z0, increments, cache) ==
          first(integrate_reduced(poisoned.R, z0, increments, cache))
end

end # module
