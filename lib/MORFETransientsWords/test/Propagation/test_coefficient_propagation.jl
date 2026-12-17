module CoefficientPropagationTests

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
#
# Two, and the second one exists because the first is too kind. The additive scalar
# Ornstein-Uhlenbeck system has no degree coupling at all: every monomial's forcing is
# either a constant or identically zero, so the step's hardest term is never exercised and
# the agreement it reports is not evidence about the resummed hierarchy.
#
# `coupled_solution` puts a quadratic and a cubic term in the drift and a quadratic one in
# the diffusion, so the forcing at monomial degree 2 genuinely reads the resummed process
# at degree 1 and the one at degree 3 reads degrees 1 and 2. That is the configuration the
# hierarchy is unproven on, and it is the one the agreement test below has to run on for
# its result to mean anything.

# Example 21's model, reproduced here because its resummed coefficient at the quadratic
# monomial has a closed form that owes nothing to this module.
#
# State `y = (z, u1, u2)`: a scalar master with multiplicative noise, and a damped
# rotating slave pair forced quadratically by it. Writing `u = z^2 h` and applying the
# Stratonovich chain rule to `d(z^2)` leaves an equation for `h` alone,
#
#     dh = (M h + beta e_1) dt + (N h + alpha e_2) o dB,
#     M = -gamma I + omega J,   N = theta J,
#
# and `h` is exactly this module's `W-hat` at the monomial `z^2`, restricted to the slave
# block. So the two tests below have an oracle: `M`'s spectrum is `-gamma +- i omega` by
# construction, and the affine step map for that `h` can be written out by hand.
#
# The system is affine *and* its forcing is constant in time, because the only nonlinear
# factorisation reaching `z^2` is `(e_1, e_1)` and `W-hat_{e_1}` is the master mode, which
# the drift operator annihilates. That is what makes the L = 2 identity exact rather than
# approximate here.
function oscillatory_solution(;
        lambda = -0.3, sigma = 0.15, damping = 0.8, omega = 1.4, theta = 0.25,
        beta = 1.0, alpha = 0.6, max_word_degree = 8)
    rotation = ComplexF64[0 -1; 1 0]
    drift = ComplexF64[lambda 0 0
                       0 2lambda-damping -omega
                       0 omega 2lambda-damping]
    quadratic_drift = MLM.MultilinearMap(
        (result, a, b) -> (result[2] += beta * a[1] * b[1]);
        multiindex = (2,), order = 1, multiplicity_external = 0,
        fully_asymmetric = false)
    base = NthOrderModel(
        (-drift, Matrix{ComplexF64}(I, 3, 3)), (quadratic_drift,))
    diffusion = ComplexF64[sigma 0 0
                           0 2sigma -theta
                           0 theta 2sigma]
    quadratic_noise = MLM.MultilinearMap(
        (result, a, b) -> (result[3] += alpha * a[1] * b[1]);
        multiindex = (2,), order = 1, multiplicity_external = 0,
        fully_asymmetric = false)
    noise = LoadContribution(
        base; linear_terms = (diffusion,), nonlinear_terms = (quadratic_noise,))
    model = StochasticFullOrderModel(base, (noise,))

    mset = all_multiindices_up_to(1, 2; min_degree = 1)
    resonance_set = empty_resonance_set(mset, 1)
    # Mandatory, not decorative: without it the solver writes sigma into the
    # parametrisation and the closed form below stops describing what is solved.
    RES.set_resonance!(
        resonance_set, 1, monomial_id(mset, SVector(1)), true)
    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(lambda),
        reshape(ComplexF64[1, 0, 0], 3, 1), reshape(ComplexF64[1, 0, 0], 3, 1),
        resonance_set; max_word_degree, show_progress = false)
    return (; model, W, R, mset, lambda, sigma, damping, omega, theta, beta, alpha,
        M = -damping * Matrix{ComplexF64}(I, 2, 2) + omega * rotation,
        N = theta * rotation,
        quadratic_id = monomial_id(mset, SVector(2)))
end

# One finest Brownian path, coarsened by *summing* increments. Every step size in a
# refinement sweep must see the same realisation: regenerating the path at each step size
# makes consecutive errors independent samples, and the ratio between two of those is a
# measurement of the seed rather than of the scheme.
function nested_noise(finest_steps, finest_dt; seed = 4)
    return sqrt(finest_dt) .* randn(MersenneTwister(seed), finest_steps)
end

function coarsen(noise, finest_dt, block)
    n_steps = length(noise) ÷ block
    increments = zeros(Float64, 2, n_steps)
    increments[1, :] .= finest_dt * block
    for step in 1:n_steps
        increments[2, step] = sum(
            @view noise[((step - 1) * block + 1):(step * block)])
    end
    return increments
end

# The contraction evaluator's own answer for the same quantity: `W`'s word axis contracted
# against the signature history, monomial by monomial. This is the *definition* of the
# resummed process, and it is what the propagated array is checked against.
function contracted_coefficients(W, signatures)
    coefficients = W.poly.coefficients
    result = Array{ComplexF64, 4}(
        undef, size(coefficients, 1), size(coefficients, 2),
        size(coefficients, 3), size(signatures, 2))
    for sample in axes(signatures, 2), monomial_id in axes(coefficients, 3)

        block = @view result[:, :, monomial_id, sample]
        fill!(block, 0)
        for word_id in axes(coefficients, 4)
            block .+= signatures[word_id, sample] .*
                      @view coefficients[:, :, monomial_id, word_id]
        end
    end
    return result
end

function evaluators(fixture, increments; level = 14, z0 = nothing)
    W, R = fixture.W, fixture.R
    if z0 === nothing
        z0 = zeros(ComplexF64, size(R.poly.coefficients, 1))
        z0[1] = 0.35
        length(z0) > 1 && (z0[end] = 1.0)
    end
    reduced_cache = IntegrationCache(W, R)
    trajectory, signatures = integrate_reduced(R, z0, increments, reduced_cache)
    ops = CoefficientOperators(fixture.model, W, R)
    cache = CoefficientPropagationCache(ops, W)
    history = propagate_coefficients(
        ops, initial_coefficients(W), increments, cache; level)
    return (; ops, cache, reduced_cache, trajectory, signatures, history,
        contracted = contracted_coefficients(W, signatures))
end

relative_error(a, b) = maximum(abs, a .- b) / maximum(abs, b)

# --------------------------------------------------------------------------

@testset "CoefficientOperators" begin
    fixture = ou_solution()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    @test eltype(ops) == ComplexF64
    @test ops.n_fom == 1
    @test ops.model_order == 1
    @test ops.channels == 2
    @test ops.n_monomials == length(fixture.mset)
    @test ops.monomial_degrees == [sum(exponent) for exponent in fixture.mset]

    # The transport is the `s_gamma` diagonal and nothing else on this fixture: `R` has no
    # noise coefficient at all in the bare gauge, and no monomial of degree two or more
    # contributes because the reduced dynamics is linear.
    drift = 1
    @test all(isempty, ops.deferred_transport)
    for monomial_id in 1:(ops.n_monomials)
        internal_degree = fixture.mset[monomial_id][1]
        entries = ops.same_degree_transport[monomial_id, drift]
        if iszero(internal_degree)
            @test isempty(entries)
            continue
        end
        @test length(entries) == 1
        @test entries[1].source_monomial_id == monomial_id
        @test entries[1].factor ≈ internal_degree * fixture.lambda
    end
end

@testset "the transport reads the level-1 words of R" begin
    # The resummed transport collapses `sum_M R[i, beta, M*ell] J_M` to its `M = empty`
    # term: a reduced coefficient at a level-2 word is not part of the operators it builds.
    fixture = ou_solution()
    R = fixture.R
    words = R.poly.word_set
    level_two = findfirst(==(2), words.levels)
    @test level_two !== nothing

    poked = deepcopy(R)
    poked.poly.coefficients[1, 2, level_two] = 1.0e-9
    @test level_one_part(poked).poly.coefficients == level_one_part(R).poly.coefficients
    ops_poked = CoefficientOperators(fixture.model, fixture.W, poked)
    ops_plain = CoefficientOperators(fixture.model, fixture.W, R)
    @test ops_poked.same_degree_transport == ops_plain.same_degree_transport &&
          ops_poked.deferred_transport == ops_plain.deferred_transport
end

@testset "T5: zero noise leaves the coefficients exactly where they started" begin
    # Sharper than "collapses to the deterministic flow", and the same statement.
    # `W[:, :, gamma, empty]` is a *fixed point* of the drift channel — that is precisely
    # what the deterministic cohomological equation says — so with only `dt` increments
    # the resummed processes must not move at all. Any error in the drift operator, in
    # `s_gamma`, or in the nonlinear forcing shows up as drift away from the seed, and
    # nothing in the step is arranged to make this come out.
    for fixture in (ou_solution(), coupled_solution())
        ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
        cache = CoefficientPropagationCache(ops, fixture.W)
        initial = initial_coefficients(fixture.W)
        increments = zeros(Float64, 2, 400)
        increments[1, :] .= 1.0e-3
        history = propagate_coefficients(ops, initial, increments, cache; level = 8)
        drift = maximum(
            maximum(abs, @view(history[:, :, :, sample]) .- initial)
        for sample in axes(history, 4))
        @test drift < 1e-12
    end
end

@testset "T1: contraction and propagation agree, and converge" begin
    # The gate. The contraction evaluator is the definition of the resummed process; this
    # one solves a closed equation for it that was derived structurally. If the two
    # disagree, the derivation or the forcing assembly is wrong and no figure drawn from
    # the propagated coefficients means anything.
    #
    # Run on `coupled_solution`, not on the additive fixture: the additive one has no
    # degree coupling and would agree even if the coupling terms were dropped entirely.
    fixture = coupled_solution()
    finest_dt = 5.0e-5
    coarse = Float64[]
    fine = Float64[]
    for seed in 1:4
        noise = nested_noise(4096, finest_dt; seed)
        push!(coarse,
            relative_error(
                evaluators(fixture, coarsen(noise, finest_dt, 16)).history,
                evaluators(fixture, coarsen(noise, finest_dt, 16)).contracted))
        push!(fine,
            relative_error(
                evaluators(fixture, coarsen(noise, finest_dt, 1)).history,
                evaluators(fixture, coarsen(noise, finest_dt, 1)).contracted))
    end
    # Both thresholds sit two to three orders below the 3e-2 the Ito-reading step scored
    # on this same fixture, so they separate "agrees" from "does not" by a wide margin
    # while leaving room for the seed-to-seed spread of a single-path error.
    @test maximum(coarse) < 3e-4
    @test maximum(fine) < 3e-5

    # And it is a *discretisation* error, which is the part that has to be proved rather
    # than observed. Refining `dt` sixteenfold must reduce it; the failure this guards
    # against is the one that was actually there, a forcing read at the interval's start
    # instead of on the trapezoid, which converges cleanly to the Ito solution and so sits
    # at a ratio of 1.00 under any refinement whatever.
    #
    # Asserted on the mean over four realisations, and loosely. Measured strong order is
    # about 0.7 with a per-seed spread from 0.23 to 1.0 — a single-path rate here is a
    # measurement of the seed. The order is below one because the scheme carries no
    # Levy-area information; that is the lift order, and it is what the space-time Levy
    # area question in the plan is about.
    ratio = sum(coarse) / sum(fine)
    @test 3.5 < ratio < 60

    # And the additive fixture, where the only disagreement left is the word truncation of
    # the contraction evaluator — the propagated equation carries no word set to truncate.
    # Deepening the truncation must therefore drive the two together.
    increments = brownian_matrix(800, 5.0e-4)
    truncation_errors = [relative_error(
                             evaluators(ou_solution(; max_word_degree = degree),
                                 increments; z0 = ComplexF64[0.4, 1.0]).history,
                             evaluators(ou_solution(; max_word_degree = degree),
                                 increments; z0 = ComplexF64[0.4, 1.0]).contracted)
                         for degree in (4, 6, 8, 10)]
    @test issorted(truncation_errors; rev = true)
    @test truncation_errors[1] / truncation_errors[end] > 1e3
end

@testset "T2: the level sweep converges to the exact affine step map" begin
    # One step, against a closed form the scheme knows nothing about.
    #
    # On the additive fixture the forcing is state-independent, so the predictor and the
    # corrector assemble the same `q` and the step is exactly the truncated exponential of
    # the affine system. Its untruncated value at the noise-scale monomial is
    #
    #     W0+ = e^k W0 + (e^k - 1)/k * q,     k = lambda*dt,  q = sigma*dB,
    #
    # which is `exp` of a 2x2 augmented matrix written out, and is independent of every
    # choice this module makes.
    #
    # `dt` is deliberately large. The point here is the exponential series, not accuracy:
    # at a step small enough to be realistic `k` is tiny and `L = 2` already reaches
    # machine precision, so the sweep would measure nothing.
    fixture = ou_solution()
    dt, dB = 4.0, 0.35
    k = fixture.lambda * dt
    exact = (exp(k) - 1) / k * fixture.sigma * dB

    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    cache = CoefficientPropagationCache(ops, fixture.W)
    increments = reshape(Float64[dt, dB], 2, 1)
    external_id = monomial_id(fixture.mset, SVector(0, 1))

    errors = map(1:20) do level
        history = propagate_coefficients(
            ops, initial_coefficients(fixture.W), increments, cache; level)
        abs(history[1, 1, external_id, 2] - exact)
    end

    # Factorial in `L`: each extra level divides the error by roughly |k| / (L + 1).
    @test issorted(errors; rev = true)
    for level in 1:8
        @test errors[level + 1] / errors[level] ≈ abs(k) / (level + 1) rtol=0.35
    end
    # `|k| = 2` here, so the series needs about twenty levels to reach machine precision.
    # That is the *point* of the large step and not a weakness of it: the floor a level
    # sweep converges to is set by `|K|`, so a sweep run at a realistic step size reaches
    # it in two or three levels and measures nothing about the series.
    @test errors[20] < 1e-13

    # At a step size a figure would actually use, level 8 is already exact to machine
    # precision — the threshold the plan states, in the regime it states it for.
    small_increments = reshape(Float64[0.05, 0.05], 2, 1)
    small_k = fixture.lambda * 0.05
    small_exact = (exp(small_k) - 1) / small_k * fixture.sigma * 0.05
    small = propagate_coefficients(
        ops, initial_coefficients(fixture.W), small_increments, cache; level = 8)
    @test abs(small[1, 1, external_id, 2] - small_exact) < 1e-13
end

@testset "T12: the drift operator's spectrum, against the closed form" begin
    # `M_gamma = B^-1 A - s_gamma I`, so its spectrum is the pencil's shifted by
    # `s_gamma = |gamma| * lambda`. At the *quadratic* monomial the shift is `2 lambda`,
    # which is exactly what the `u = z^2 h` substitution removes, and the slave block comes
    # back as `-gamma +- i omega` — the `M = -gamma I + omega J` of example 21's
    # derivation, with no reference to how it was computed.
    fixture = oscillatory_solution()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    budget = horizon_budget(ops)

    pencil = [fixture.lambda,
        2fixture.lambda - fixture.damping + im * fixture.omega,
        2fixture.lambda - fixture.damping - im * fixture.omega]
    for monomial_id in 1:(ops.n_monomials)
        shift = ops.monomial_degrees[monomial_id] * fixture.lambda
        @test sort(budget.eigenvalues[monomial_id]; by = x -> (real(x), imag(x))) ≈
              sort(pencil .- shift; by = x -> (real(x), imag(x))) atol=1e-14
    end

    quadratic = sort(budget.eigenvalues[fixture.quadratic_id];
        by = x -> (real(x), imag(x)))
    expected = sort(vcat(eigvals(fixture.M), -fixture.lambda);
        by = x -> (real(x), imag(x)))
    @test quadratic ≈ expected atol=1e-14
    # And the slave block really is `-damping +- i omega`.
    @test sort(eigvals(fixture.M); by = imag) ≈
          [-fixture.damping - im * fixture.omega,
        -fixture.damping + im * fixture.omega] atol=1e-14
end

@testset "T3: the level-2 step is Stratonovich–Heun" begin
    # Stated because it explains a level sweep that does not move. On an affine system with
    # a time-constant forcing, `x + (Kx + q) + K(Kx + q)/2` is exactly the Heun predictor
    # and corrector written out, so `L = 2` reproduces the integrator the reduced
    # propagator uses and no amount of refining `L` past 2 will look like an improvement
    # until `|K|` is large enough for the third term to matter.
    #
    # Checked on example 21's slave block against a Heun step written from the closed-form
    # `dh = (Mh + beta e_1) dt + (Nh + alpha e_2) o dB` — three lines that share no code
    # with this module.
    fixture = oscillatory_solution()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    cache = CoefficientPropagationCache(ops, fixture.W)
    increments = brownian_matrix(200, 2.0e-3; seed = 17)
    history = propagate_coefficients(
        ops, initial_coefficients(fixture.W), increments, cache; level = 2)

    M, N = fixture.M, fixture.N
    forcing_drift = ComplexF64[fixture.beta, 0]
    forcing_noise = ComplexF64[0, fixture.alpha]
    h = ComplexF64[
        history[2, 1, fixture.quadratic_id, 1], history[3, 1, fixture.quadratic_id, 1]]
    heun = Matrix{ComplexF64}(undef, 2, size(increments, 2) + 1)
    heun[:, 1] .= h
    for step in axes(increments, 2)
        dt, dB = increments[1, step], increments[2, step]
        slope = (M * h + forcing_drift) * dt + (N * h + forcing_noise) * dB
        predictor = h + slope
        slope += (M * predictor + forcing_drift) * dt +
                 (N * predictor + forcing_noise) * dB
        h = h + slope / 2
        heun[:, step + 1] .= h
    end

    propagated = vcat(
        reshape(history[2, 1, fixture.quadratic_id, :], 1, :),
        reshape(history[3, 1, fixture.quadratic_id, :], 1, :))
    @test maximum(abs, propagated .- heun) < 1e-14
end

@testset "reconstruction agrees with the contraction evaluator" begin
    fixture = coupled_solution()
    increments = brownian_matrix(400, 5.0e-4)
    run = evaluators(fixture, increments)
    states = reconstruct_from_coefficients(
        run.ops, run.history, run.trajectory, run.cache)
    reference = reconstruct_trajectory(
        fixture.W, run.trajectory, run.signatures, run.reduced_cache)
    @test size(states) == size(reference)
    @test relative_error(states, reference) < 1e-4
end

@testset "horizon budget" begin
    # The scalar drift operator is `B^-1 A - s_gamma = (1 - gamma_z) * lambda`.
    # The external noise-scale exponent contributes eigenvalue zero, so only the master
    # exponent `gamma_z` enters the spectral shift.
    #
    # That is not a horizon. `y^gamma` decays at exactly `s_gamma`, so every product
    # `W-hat_gamma * y^gamma` entering `U` grows at `Re lambda` regardless of `gamma`: the
    # divergence cancels term by term and the reconstructed state decays at the physical
    # rate. What the budget bounds is where the two factors stop being representable while
    # their product is still perfectly ordinary — a property of this representation, not
    # of the model. The identity is asserted below rather than described.
    fixture = ou_solution()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    budget = horizon_budget(ops)
    for monomial_id in 1:(ops.n_monomials)
        internal_degree = fixture.mset[monomial_id][1]
        @test only(budget.eigenvalues[monomial_id]) ≈
              (1 - internal_degree) * fixture.lambda
        # Growth rate of the coefficient plus decay rate of the monomial it multiplies is
        # the full-order rate, for every monomial. This is the cancellation, stated as an
        # equation: `(1 - d) * lambda + d * lambda = lambda`.
        @test real(only(budget.eigenvalues[monomial_id])) +
              internal_degree * fixture.lambda ≈ fixture.lambda
    end
    external_id = monomial_id(fixture.mset, SVector(0, 1))
    linear_id = monomial_id(fixture.mset, SVector(1, 0))
    @test budget.max_real[external_id] ≈ fixture.lambda
    @test budget.max_real[linear_id] ≈ 0 atol=1e-14
    @test maximum(budget.max_real) > 0
    internal_degrees = [exponent[1] for exponent in fixture.mset]
    @test budget.worst_monomial == argmax(internal_degrees)
    # Reported so a page can say where the arithmetic gives out rather than guessing.
    @test isfinite(budget.t_representable)
    @test budget.t_representable ≈ log(floatmax(Float64)) /
                                   maximum(budget.max_real)
end

@testset "propagate_coefficients! validates its arguments" begin
    fixture = ou_solution()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    cache = CoefficientPropagationCache(ops, fixture.W)
    initial = initial_coefficients(fixture.W)
    increments = brownian_matrix(10, 0.01)
    shape = (ops.n_fom, ops.model_order, ops.n_monomials)

    @test_throws DimensionMismatch propagate_coefficients!(
        Array{ComplexF64, 4}(undef, shape..., 5), ops, initial, increments, cache)
    @test_throws DimensionMismatch propagate_coefficients!(
        Array{ComplexF64, 4}(undef, shape..., 11), ops,
        zeros(ComplexF64, 2, 1, ops.n_monomials), increments, cache)
    # One driving channel is not enough for a one-noise model: it needs drift plus one.
    @test_throws DimensionMismatch propagate_coefficients(
        ops, initial, reshape(fill(0.01, 10), 1, 10), cache)
    @test_throws ArgumentError propagate_coefficients(
        ops, initial, increments, cache; level = 0)
    @test_throws DimensionMismatch initial_coefficients!(
        zeros(ComplexF64, 2, 1, ops.n_monomials), fixture.W)
    @test_throws DimensionMismatch initial_coefficients(
        fixture.W; offset = zeros(ComplexF64, 2, 1, 1))

    history = propagate_coefficients(ops, initial, increments, cache)
    @test_throws DimensionMismatch reconstruct_from_coefficients(
        ops, history, zeros(ComplexF64, 1, 5), cache)
end

@testset "the initial offset is additive and documented" begin
    fixture = ou_solution()
    offset = fill(ComplexF64(0.05), 1, 1, length(fixture.mset))
    @test initial_coefficients(fixture.W; offset) ≈
          initial_coefficients(fixture.W) .+ offset
end

end # module
