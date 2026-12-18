module EvaluateTests

using LinearAlgebra
using Random
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# `evaluate_trajectory`, asserted. The function composes primitives that were already
# tested separately, so nothing here re-asserts that `integrate_reduced` integrates or that
# `apply_modal_closure!` replaces rather than adds. What is asserted is the things a
# wrapper can get wrong and its parts cannot:
#
#  1. **that it is the same arithmetic.** `Windowed()` is checked `==` against
#     the hand composition, not `≈`: the premise is that no numeric path
#     moved, and a tolerance would let one move by less than the tolerance;
#  2. **that the bookkeeping agrees with the propagators' own.** `signatures` against the
#     history the run produced.
#
# The restart tests (`Windowed(h)`, `boundaries` against `window_signatures!`'s reset
# positions, the window→step conversion, `reset_discontinuity`/`boundary_jump`, and the
# two identities measured under a restart — example 11's F4 and example 25 §10c) went with the
# restart option (they left the repository).
#
# The example-25 record block at the end is the gate: the published `Continuous`
# number, to the digit the page prints, computed through this function on the
# page's own configuration.

# =============================================================================
# 1. The wrapper is the composition
# =============================================================================

# The scalar additive Ornstein--Uhlenbeck fixture, whose `NVAR` is 2 -- the state and the
# frozen noise scale. Small enough that every mechanical assertion below costs nothing, and
# it carries a real word axis, which is what the assertions are about.
const N_STEPS = 400
const DT = 0.005
const Y0 = ComplexF64[0.3, 1.0]

increments() = brownian_matrix(N_STEPS, DT; seed = 11)

@testset "Windowed, one window and many, is the hand composition, bit for bit" begin
    solution = ou_solution(; max_word_degree = 6, order = 3)
    steps = increments()

    # The global path. One window over the whole path is what `integrate_reduced`
    # integrates, and `Windowed()` may not mean anything else.
    cache = IntegrationCache(solution.W, solution.R)
    z_reference, signature_reference = integrate_reduced(
        solution.R, Y0, steps, cache)
    states_reference = reconstruct_trajectory(
        solution.W, z_reference, signature_reference, cache)

    global_run = evaluate_trajectory(
        solution.W, solution.R, steps, Y0; strategy = Windowed(), dt = DT)
    @test global_run.z == z_reference
    @test global_run.signatures == signature_reference
    @test global_run.states == states_reference
    # The block layout is the model's own `(dimension, order)` at every sample, and it is
    # not collapsed on the way out -- an evaluator that returned a matrix would be handing
    # a second-order model's caller half its state.
    @test size(global_run.states) == (size(states_reference, 1), 1, N_STEPS + 1)
    # The `Drivers.times` convention, which is `range(...; length = n + 1)` and not
    # `0:dt:total` -- the two differ in the last bits, and a page drawing its own axis
    # against a `Trajectory`'s would otherwise be comparing two roundings.
    @test global_run.times == collect(range(0.0, DT * N_STEPS; length = N_STEPS + 1))
    @test global_run.provenance.dt == DT
    @test global_run.provenance.words
end

@testset "the driver method reads a driver and records its provenance" begin
    solution = ou_solution(; max_word_degree = 4, order = 2)
    steps = increments()
    # `src/` may not name `DriverSpec`, so a driver here is anything carrying the fields.
    # A NamedTuple is the smallest thing that is one, and testing with it is the statement
    # that the examples layer's type is not required.
    driver = (; increments = steps, dt = DT, name = "ou-probe", seed = 11)

    from_driver = evaluate_trajectory(
        solution.W, solution.R, driver, Y0; strategy = Windowed())
    from_matrix = evaluate_trajectory(
        solution.W, solution.R, steps, Y0; strategy = Windowed(), dt = DT)
    @test from_driver.states == from_matrix.states
    @test from_driver.provenance.driver_id == "ou-probe"
    @test from_driver.provenance.seed == 11
    @test from_matrix.provenance.driver_id === nothing
    @test from_matrix.provenance.seed === nothing

    # Row 1 of an increment matrix is the drift channel and *is* `dt`, so the matrix method
    # needs no keyword to know the step. A default that had to be supplied would be copied
    # from the matrix at every call site, which is a second spelling of one number.
    @test evaluate_trajectory(solution.W, solution.R, steps, Y0;
        strategy = Windowed()).provenance.dt == DT

    # An object that is not a driver is refused where it is read, naming what is missing.
    @test_throws ArgumentError evaluate_trajectory(
        solution.W, solution.R, (; dt = DT), Y0; strategy = Windowed())
    @test_throws ArgumentError evaluate_trajectory(
        solution.W, solution.R, (; increments = steps), Y0;
        strategy = Windowed())
end

# =============================================================================
# 2. A finite window throws (the restart option, and the window→step conversion its tests
#    asserted, are retired)
# =============================================================================

@testset "a window that is not a multiple of dt throws" begin
    @test_throws ArgumentError Windowed(0.0)
    @test_throws ArgumentError Continuous(0)
end

# =============================================================================
# 5. The second-order Duffing fixture
# =============================================================================

# The scalar Duffing oscillator at native second order, `m q'' + c q' + k q + κq³ = σ∘B'`,
# solved. `test/Validation/test_multichannel_and_order.jl` carries the same fixture for a
# different subject (the empty-word sector and the additive anchor); it is rebuilt here
# rather than reached for because that file is a testset script, not a fixture module, and
# `include`ing it would re-run its assertions. The pencil is overdamped — `m = 2, c = 3,
# k = 1` gives the real roots `-1` and `-1/2` — so one real master eigenvalue needs no
# conjugate machinery, which is what keeps this cheap.
const D_M, D_C, D_K = 2.0, 3.0, 1.0
const D_KAPPA, D_SIGMA = 0.6, 0.8
const D_LAMBDA = -1.0

function duffing_second_order(; max_word_degree = 3, max_poly = 3)
    # `(3, 0)`: three arguments from the displacement slice and none from the velocity
    # slice. The trailing zero is what makes this an `ORD = 2` map.
    cubic = MultilinearMap(
        (result, a, b, cc) -> (result[1] -= D_KAPPA * a[1] * b[1] * cc[1]),
        (3, 0); fully_asymmetric = false)
    linear_terms = (
        fill(ComplexF64(D_K), 1, 1),
        fill(ComplexF64(D_C), 1, 1),
        fill(ComplexF64(D_M), 1, 1)
    )
    base = NthOrderModel(linear_terms, (cubic,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(base,
        (LoadContribution(base;
            nonlinear_terms = (load_scale_channel(ComplexF64[D_SIGMA]; order = 2),)),))
    mset = all_multiindices_up_to(2, max_poly; min_degree = 1)
    eigenvalues = SVector{1, ComplexF64}(D_LAMBDA)
    modes = reshape(ComplexF64[1], 1, 1)
    mode_derivatives = reshape(ComplexF64[D_LAMBDA], 1, 1, 1)
    left_mode_derivatives = left_eigenmode_orders_from_slice(
        base.linear_terms, modes, eigenvalues)[:, 1:1, :]
    resonance_set = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[D_LAMBDA], 1.0e-12; external_eigenvalues = ComplexF64[0])
    W, R = solve_cohomological_problem(
        model, mset, eigenvalues, modes, modes, resonance_set;
        master_modes_derivatives = mode_derivatives,
        left_modes_derivatives = left_mode_derivatives,
        max_word_degree, show_progress = false)
    return (; model, W, R, mset)
end

# The two-mode companion pencil of `m q'' + c q' + k q`, in the descriptor form
# `B₁ = [I 0; 0 M]`, `A = [0 I; -K -C]` every page in the tree uses, biorthonormalised the
# way `master_spectrum` does it.
function companion(stiffness, damping, mass)
    B1 = ComplexF64[1 0; 0 mass]
    A = ComplexF64[0 1; -stiffness -damping]
    values, right = eigen(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B1))
    left = inv(Matrix{ComplexF64}(B1) * right)'
    return (; B1, A, values, right, left)
end

# =============================================================================
# 6. Second-order models
# =============================================================================

@testset "Windowed accepts a second-order model" begin
    # `Trajectory.states` carries the `(N, ORD, steps + 1)` block layout the second-order
    # integrator returns, so slice `[:, 1, :]` is the displacement history and `[:, 2, :]`
    # the velocity history. Nothing in `src/FullOrderReference` is touched to get there:
    # `reconstruct_trajectory` already returns the model's own block shape and this
    # function does not collapse it.
    duffing = duffing_second_order()
    steps = brownian_matrix(200, 0.01; seed = 5)
    y0 = ComplexF64[0.05, 1.0]

    trajectory = evaluate_trajectory(
        duffing.W, duffing.R, steps, y0;
        strategy = Windowed(), dt = 0.01)
    @test size(trajectory.states) == (1, 2, 201)

    cache = IntegrationCache(duffing.W, duffing.R)
    z, signatures = integrate_reduced(
        duffing.R, y0, steps, cache)
    @test trajectory.states == reconstruct_trajectory(duffing.W, z, signatures, cache)
end

@testset "Continuous (the test oracle) refuses a model it was not given" begin
    solution = ou_solution(; max_word_degree = 4, order = 2)
    steps = increments()
    @test_throws ArgumentError evaluate_trajectory(
        solution.W, solution.R, steps, Y0;
        strategy = Continuous(8; model = nothing), dt = DT)

    # And with the model it is the hand composition.
    cache = IntegrationCache(solution.W, solution.R)
    z, _ = integrate_reduced(solution.R, Y0, steps, cache)
    ops = CoefficientOperators(solution.model, solution.W, solution.R)
    coefficient_cache = CoefficientPropagationCache(ops, solution.W)
    history = propagate_coefficients(
        ops, initial_coefficients(solution.W), steps, coefficient_cache; level = 6)
    reference = reconstruct_from_coefficients(ops, history, z, coefficient_cache)

    trajectory = evaluate_trajectory(
        solution.W, solution.R, steps, Y0;
        strategy = Continuous(6; model = solution.model), dt = DT)
    @test trajectory.states == reference
    @test trajectory.z == z
    # The word axis was summed away, so there is no history to hand back and hand
    # back a caller could contract against.
    @test trajectory.signatures === nothing
    @test trajectory.provenance.level == 6
end

# =============================================================================
# 8. The record — example 25's three strategy numbers, through `evaluate_trajectory`
# =============================================================================
#
# The six-mass chain of `examples/25_transients_validation`, at the page's own
# configuration: `T = 12`, `dt = 0.00125`, word degree 7, order 3, the projected gauge, the
# `step` driver and the `ΔT = 0.0125` window. Rebuilt against `src/` for the same reason
# section 7's fixture was, and identical to `test/references/test_example_25.jl`'s copy of
# the same arithmetic — that file pins the page's `Emax`, `ρ(A)` and per-mode split; this
# one pins the `Continuous` number of the page's restart-strategy table (its restart rows,
# and section 7, went with the restart option).
#
# **These are asserted to the digit the page prints**, not to a tolerance. The
# premise is that no numeric path moved, and `round(x; sigdigits = 6)` against the printed
# string is the only assertion that would catch a path that moved in the sixth digit. The
# page's own `results/output.txt` reads
#
#     ordinary restart          0.274269      0.197436
#     linear slave closure      0.00757995    0.00495936
#     continuous coefficients   0.00010487    7.27607e-5
#
# Cost: about 160 s, of which the word-degree-7 solve is 55 s and the coefficient
# propagation over 9 600 steps is 50 s. It is the most expensive testset in
# `test/Propagation/`, and it is the gate.

const CHAIN_N = 6
const CHAIN_MASSES = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8]
const CHAIN_K_GROUND = 4.0
const CHAIN_K_COUPLE = 18.0
const CHAIN_ALPHA = 0.04
const CHAIN_BETA = 0.002
const CHAIN_KAPPA = 0.35
const PAGE_T = 12.0
const PAGE_DT = 0.00125
const PAGE_STEPS = round(Int, PAGE_T / PAGE_DT)
const PAGE_WINDOW = 0.0125
const PAGE_Y0 = ComplexF64[zeros(6); 1]

function chain_assemble()
    mass = diagm(CHAIN_MASSES)
    stiffness = zeros(CHAIN_N, CHAIN_N)
    for i in 1:CHAIN_N
        stiffness[i, i] += CHAIN_K_GROUND
        if i < CHAIN_N
            stiffness[i, i] += CHAIN_K_COUPLE
            stiffness[i + 1, i + 1] += CHAIN_K_COUPLE
            stiffness[i, i + 1] -= CHAIN_K_COUPLE
            stiffness[i + 1, i] -= CHAIN_K_COUPLE
        end
    end
    damping = CHAIN_ALPHA * mass + CHAIN_BETA * stiffness
    B1 = ComplexF64[I(CHAIN_N) zeros(CHAIN_N, CHAIN_N); zeros(CHAIN_N, CHAIN_N) mass]
    A = ComplexF64[zeros(CHAIN_N, CHAIN_N) I(CHAIN_N); -stiffness -damping]
    G = ComplexF64[i == CHAIN_N + 1 ? 1.0 : 0 for i in 1:(2CHAIN_N)]
    cubic = MultilinearMap(
        (r, a, b, c) -> (r[CHAIN_N + 1] -= CHAIN_KAPPA * a[1] * b[1] * c[1]),
        (3,); fully_asymmetric = false)
    base = NthOrderModel((-A, B1), (cubic,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(
        base, (LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)),))
    return (; mass, stiffness, damping, B1, A, G, model)
end

# `X = (B₁Y)^{-H}` gives `XᴴB₁Y = I` identically, so a *subset* of columns stays
# biorthonormal — the property a hand-paired left eigensolve loses. Ordered by `|λ|`, which
# for a lightly damped pencil is by frequency, so slots 7:12 are the three slaved pairs.
function chain_reduction(parts)
    values, right = eigen(Matrix{ComplexF64}(parts.A), Matrix{ComplexF64}(parts.B1))
    left = inv(Matrix{ComplexF64}(parts.B1) * right)'
    order = sortperm(abs.(values))
    return (; values, right, left, order,
        master = order[1:6], slave = order[7:12])
end

function chain_solve(parts, red; word_degree)
    full = all_multiindices_up_to(7, 3; min_degree = 1)
    mset = MI.MultiindexSet(
        [exponent for exponent in full.exponents if exponent[end] <= 3])
    resonances = resonance_set_from_complex_normal_form_style(
        mset, collect(ComplexF64, red.values[red.master]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    apply_gauge!(
        resonances, monomial_id(mset, SVector(0, 0, 0, 0, 0, 0, 1)), :projected)
    W, R = solve_cohomological_problem(
        parts.model, mset, SVector{6, ComplexF64}(red.values[red.master]...),
        red.right[:, red.master], red.left[:, red.master], resonances;
        max_word_degree = word_degree, show_progress = false)
    return (; W, R, mset)
end

function page_force(generator!)
    increments = zeros(Float64, 2, PAGE_STEPS)
    increments[1, :] .= PAGE_DT
    column = zeros(Float64, 2)
    for step in 1:PAGE_STEPS
        generator!(column, step)
        increments[:, step] .= column
    end
    return increments
end

@testset "RECORD — example 25's three strategy numbers, through evaluate_trajectory" begin
    parts = chain_assemble()
    red = chain_reduction(parts)
    solved = chain_solve(parts, red; word_degree = 7)

    stream = IncrementStream(
        page_force(step_force_increments(PAGE_DT, 1.0; onset = PAGE_T / 10));
        label = "step")

    # The chart's reconstructed initial condition `W(z₀, 1)`: column 1 of any evaluation, and
    # so of the restarted run this reference was built from, to the bit.
    # One step of the one-window evaluator is enough to read it.
    start = evaluate_trajectory(
        solved.W, solved.R, stream.increments[:, 1:1], PAGE_Y0;
        strategy = Windowed(), dt = PAGE_DT).states[:, 1, 1]
    # The reference every strategy is scored against, from the *same* reconstructed initial
    # condition on the *same* stored increments, which is what makes the comparison one.
    # It is the page's reference: Heun over the substeps ladder 2, 4, 8, Richardson-
    # extrapolated, with its own floor measured — a Heun run at the ROM's step is the
    # level-2 word truncation and scored `Continuous` at its own error (1.05e-4 was that
    # number; the page's table now reads 1.05e-5, and the floor below says why).
    built = reference_with_floor(
        parts.model, start, stream.increments;
        substeps = 2, doublings = 2, external_state = ComplexF64[1])
    fom = built.trajectory
    @test built.floor < 1.0e-6
    score(states) = pathwise_error(states, fom, PAGE_DT, stream, stream)

    continuous = evaluate_trajectory(
        solved.W, solved.R, stream.increments, PAGE_Y0;
        strategy = Continuous(8; model = parts.model), dt = PAGE_DT)

    # The page's table, to the digit it prints: the `Continuous` number. The resummed evaluator
    # reads `R`'s level-1 words, the same arrays as the record's.
    @test round(score(continuous.states).einf; sigdigits = 6) == 1.05277e-5
    # And its `E2` column, which shares the denominator and is the same claim read twice.
    @test round(score(continuous.states).e2; sigdigits = 6) == 6.36586e-6
end

end # module
