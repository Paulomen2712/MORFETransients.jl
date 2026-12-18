module StochasticMetricsTests

using LinearAlgebra
using Random
# `MersenneTwister`, not `StableRNGs`: the package test environment deliberately carries
# neither Plots nor StableRNGs, so that `Pkg.test()` -- the thing CI runs on every push --
# installs no plotting stack. The seeds below only have to be fixed, not portable across
# Julia versions, and every other file in this suite uses `MersenneTwister` for that.
using Random: MersenneTwister
using StaticArrays: SVector
using Test

using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# The five figure metrics, asserted without drawing anything. That is the point of the
# metrics living in `src/` rather than in a figure builder: a number a page prints is
# checkable here, and a figure that renders is not a figure that is right.
#
# Two of these tests assert that something *bad* happens — T31's rejection and T26's
# scoping — because a test that only checked the good path would pass under the very
# defect it exists to catch.

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Example 21's model with `theta = alpha = 0` -- the fixture `spec_m4a.md` §1.3 specifies,
# and the ONLY place in M4a those values appear.
#
# It has to be this model rather than an additive OU, and the reason is the substance of
# T25. Writing `u = z^2 h`, the slave coefficient obeys
#
#     dh = (M h + beta e_1) dt + (N h + alpha e_2) o dB,   M = -gamma I + omega J,
#                                                          N = theta J,
#
# so with `theta = alpha = 0` the noise leaves the coefficient equation entirely, `h_det`
# is the steady state of what remains, and the resummed process is pinned there: constant.
# An additive OU does NOT have that property -- its anchor `W_{e_sigma,(1)} = sigma` sits at a
# one-letter word, so the additive channel injects noise straight into `W-hat_0` and it
# moves. Measured: 0.152 relative drift, which is the fixture being wrong and not the
# propagator.
#
# `theta = alpha = 0` is a FIXTURE and never a page configuration. Example 21 runs 0.25 and
# 0.6, and `spec_m4a.md` §1.3 is the record of what confusing the two cost.
function deterministic_coefficient_fixture(;
        lambda = -0.3, sigma = 0.15, damping = 0.8, omega = 1.4,
        beta = 1.0, max_word_degree = 8)
    theta = 0.0
    alpha = 0.0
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
    # Mandatory: without it the solver writes sigma into the parametrisation and the
    # closed form above stops describing what is solved.
    RES.set_resonance!(
        resonance_set, 1, monomial_id(mset, SVector(1)), true)
    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(lambda),
        reshape(ComplexF64[1, 0, 0], 3, 1), reshape(ComplexF64[1, 0, 0], 3, 1),
        resonance_set; max_word_degree, show_progress = false)
    return (; model, W, R, mset)
end

# ---------------------------------------------------------------------------

@testset "T31: pathwise_error is same-realisation, and exact on the collapse" begin
    # Anti-cheat rule 2 made enforceable. The failure this guards against has no
    # symptom: two independently seeded streams give an E2 that is smooth in t, larger
    # than the truth, and flat in the word level -- indistinguishable in a figure from a
    # converged truncation floor.
    increments = brownian_matrix(200, 1.0e-3; seed = 7)
    shared = IncrementStream(increments; label = "shared")
    # Numerically EQUAL contents, different object. This is the sharp form: a metric
    # that compared contents would accept this, and it is still two draws.
    twin = IncrementStream(copy(increments); label = "twin")

    rom = randn(MersenneTwister(1), 3, 201)
    fom = copy(rom)

    @test_throws ArgumentError pathwise_error(rom, fom, 1.0e-3, shared, twin)

    # And it is not simply always throwing.
    agreed = pathwise_error(rom, fom, 1.0e-3, shared, shared)
    @test agreed isa PathwiseError

    # The zero-noise collapse, exactly. There is no tolerance anywhere in the
    # computation, so this is `=== 0.0` and not `< eps`.
    @test agreed.e2 === 0.0
    @test agreed.einf === 0.0

    # A real disagreement is measured rather than refused.
    perturbed = fom .+ 0.25
    scored = pathwise_error(perturbed, fom, 1.0e-3, shared, shared)
    @test scored.e2 > 0
    @test isfinite(scored.e2)
    @test isfinite(scored.einf)
end

@testset "T31b: the zero-noise collapse through the real propagator" begin
    # The sharper form: drive `coupled_solution` with drift increments only, where the
    # resummed processes are a fixed point of the drift channel, and score the
    # reconstruction against itself on one stream. Exactly zero, not nearly.
    fixture = coupled_solution()
    increments = zeros(Float64, 2, 300)
    increments[1, :] .= 1.0e-3
    stream = IncrementStream(increments; label = "zero noise")

    reduced_cache = IntegrationCache(fixture.W, fixture.R)
    trajectory, signatures = integrate_reduced(
        fixture.R, ComplexF64[0.35], increments, reduced_cache)
    states = reconstruct_trajectory(
        fixture.W, trajectory, signatures, reduced_cache)

    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    cache = CoefficientPropagationCache(ops, fixture.W)
    history = propagate_coefficients(
        ops, initial_coefficients(fixture.W), increments, cache; level = 12)
    propagated = reconstruct_from_coefficients(ops, history, trajectory, cache)

    @test pathwise_error(states, states, 1.0e-3, stream, stream).e2 === 0.0
    # The two evaluators on a noise-free path agree to the step map's own accuracy.
    @test pathwise_error(propagated, states, 1.0e-3, stream, stream).e2 < 1e-10
end

@testset "T25: the offset is off-manifold, on a theta = alpha = 0 fixture" begin
    # With the coefficient equation deterministic and `coefficient_offset = 0`, the
    # resummed process is pinned at `W_{gamma, empty}` and must be exactly constant.
    # This is the anti-cheat guard for the attractivity/accuracy distinction: it makes
    # it impossible to reintroduce a spiral the parametrisation does not produce without
    # this going red.
    fixture = deterministic_coefficient_fixture()
    ops = CoefficientOperators(fixture.model, fixture.W, fixture.R)
    cache = CoefficientPropagationCache(ops, fixture.W)
    initial = initial_coefficients(fixture.W)
    increments = brownian_matrix(400, 1.0e-3; seed = 11)

    history = propagate_coefficients(ops, initial, increments, cache; level = 10)
    scale = maximum(abs, initial)
    drift = maximum(
        maximum(abs, @view(history[:, :, :, sample]) .- initial)
    for sample in axes(history, 4))
    @test drift / scale < 1e-12

    # And the offset really does move it, so the test above is not vacuous.
    offset = fill(ComplexF64(0.05), size(initial))
    displaced = propagate_coefficients(
        ops, initial_coefficients(fixture.W; offset), increments, cache; level = 10)
    @test maximum(abs, displaced[:, :, :, 1] .- initial) > 1e-3
end

@testset "ensemble_summary reports a ratio by its median" begin
    # Anti-cheat rule 12. E2 is a ratio and its sample mean is set by whichever
    # realisation had the smallest denominator, so one quiet path in an ensemble moves
    # the mean by orders of magnitude and the median not at all.
    values = [1.0, 1.1, 0.9, 1.05, 1000.0]
    summary = ensemble_summary(values)
    @test summary.median ≈ 1.05
    @test summary.mean > 100
    @test summary.lower <= summary.median <= summary.upper
    @test summary.n == 5
    @test summary.n_dropped == 0

    # Non-finite entries are dropped and COUNTED, so a band over fewer realisations than
    # were run says so rather than quietly narrowing.
    with_nan = ensemble_summary([1.0, 2.0, NaN, Inf])
    @test with_nan.n == 2
    @test with_nan.n_dropped == 2
end

# ---------------------------------------------------------------------------
# The house rules as functions: R1, the per-mode split, R5, R8
# ---------------------------------------------------------------------------
#
# Every one of these is arithmetic that several pages were doing for themselves and each
# was doing slightly differently, so each is asserted here against a value written down by
# hand rather than against a second implementation.

@testset "R1: relative_error carries the denominator it divided by" begin
    # One row, four samples, chosen so every number below is exact in binary and can be
    # read off the definition without a calculator.
    reference = reshape([1.0, 2.0, 3.0, 4.0], 1, 4)

    # "Predicting zero" — rule R2's line. A reduced model that returns nothing has
    # E(t) = ‖x_ref‖/max‖x_ref‖ and therefore Emax = 1 EXACTLY, which is what makes the
    # E = 1 line on every error panel a statement rather than a convention.
    zero_rom = relative_error(zeros(1, 4), reference)
    @test zero_rom.series == [0.25, 0.5, 0.75, 1.0]
    @test zero_rom.emax == 1.0
    @test zero_rom.e2 == 1.0
    @test zero_rom.denominator == 4.0
    @test occursin("max_t", zero_rom.label)

    # The denominator is `max_t ‖x_ref‖` and not, say, the pointwise reference: a constant
    # gap of 0.5 against a reference peaking at 4 is E = 0.125 everywhere, not a curve
    # that rises as the reference falls.
    offset = relative_error(reference .+ 0.5, reference)
    @test offset.series ≈ fill(0.125, 4)
    @test offset.emax ≈ 0.125
    @test offset.denominator == 4.0
    # E₂ has a DIFFERENT denominator, which is why both are stored. The gap is constant at
    # 0.5, so ∫‖Δ‖² = 0.25 T and ∫‖x_ref‖²dt by the trapezoid on dt = 1 is
    # 0.5(1 + 16) + 4 + 9 = 21.5 over 3 steps.
    @test offset.e2 ≈ sqrt((0.25 * 3) / 21.5)
    @test offset.denominator_l2 ≈ sqrt(21.5 / 3)
    @test offset.denominator_l2 != offset.denominator

    # Two rows, so the norm over components is doing something. At each sample the gap is
    # (0.3, 0.4), whose l2 is exactly 0.5 and whose l∞ is 0.4; the reference peaks at
    # ‖(3,4)‖ = 5 in l2 and at 4 in l∞.
    two_row = [1.0 2.0 3.0; 2.0 3.0 4.0]
    shifted = two_row .+ [0.3; 0.4]
    l2 = relative_error(shifted, two_row)
    @test l2.denominator ≈ 5.0
    @test l2.emax ≈ 0.5 / 5.0
    linf = relative_error(shifted, two_row; norm = :linf)
    @test linf.denominator ≈ 4.0
    @test linf.emax ≈ 0.4 / 4.0

    # Exactly zero on an exact reproduction — no tolerance anywhere, the same guarantee
    # `pathwise_error` gives on the zero-noise collapse.
    exact = relative_error(copy(reference), reference)
    @test exact.emax === 0.0
    @test exact.e2 === 0.0
    @test all(iszero, exact.series)

    # A `(dimension, order, sample)` reconstruction flattens the same way `pathwise_error`
    # flattens it, so the two metrics cannot disagree about what a sample is.
    stacked = reshape([1.0, 2.0, 3.0, 4.0], 1, 1, 4)
    @test relative_error(zeros(1, 1, 4), stacked).series == zero_rom.series

    # And the refusals. It does not resample, it does not accept two grids, and it does
    # not invent a third norm.
    @test_throws DimensionMismatch relative_error(zeros(1, 3), reference)
    @test_throws ArgumentError relative_error(zeros(1, 4), reference; norm = :l1)
    @test_throws ArgumentError relative_error(zeros(1, 4), reference;
        times_rom = [0.0, 1.0, 2.0, 3.0], times_ref = [0.0, 1.0, 2.0, 3.5])
    @test relative_error(zeros(1, 4), reference;
        times_rom = [0.0, 1.0, 2.0, 3.0], times_ref = [0.0, 1.0, 2.0, 3.0]).emax == 1.0
end

@testset "modal_split reproduces a hand-computed per-mode table" begin
    # The projection is `q = X' B x`, and it is asserted with a non-trivial `B` so that a
    # version dropping it would fail rather than agree by accident. `X = I` and
    # `B = diag(2, 3, 5, 7)` give `q_j = B_jj x_j`, so every entry below is exact.
    B = Matrix{Float64}(Diagonal([2.0, 3.0, 5.0, 7.0]))
    X = Matrix{Float64}(I, 4, 4)

    reference = [1.0 -2.0 0.5 0.0
                 0.5 1.0 -1.0 0.25
                 2.0 -1.0 1.0 0.0
                 1.0 1.0 1.0 1.0]
    # Rows 1 and 2 are the "retained" pattern: scaled by (1 − ε), so the per-mode error is
    # ε exactly — the gap is ε|q| and it is largest where |q| is largest. Rows 3 and 4 are
    # the "slaved" pattern the page's diagnosis turns on: predicted as zero, so the error
    # is exactly 1 and no polynomial order can move it.
    reduced = copy(reference)
    reduced[1, :] .*= (1 - 0.003878)
    reduced[2, :] .*= (1 - 0.005046)
    reduced[3, :] .= 0.0
    reduced[4, :] .= 0.0

    rows = modal_split(reduced, reference, X, B;
        eigenvalues = [1.5, 2.5 + 1.0im, 8.0, 9.0])
    @test length(rows) == 4
    @test [row.rank for row in rows] == [1, 2, 3, 4]

    # Rows 1 and 2: the error is the scale factor, and `max_reference` is the number it
    # was divided by — rule R1 applied per mode, so a bar chart can print its own divisor.
    @test rows[1].relative_error ≈ 0.003878 rtol=1e-12
    @test rows[2].relative_error ≈ 0.005046 rtol=1e-12
    @test rows[1].max_reference ≈ 2.0 * 2.0          # |−2| × B₁₁
    @test rows[2].max_reference ≈ 3.0 * 1.0
    @test rows[1].max_reduced ≈ 2.0 * 2.0 * (1 - 0.003878)

    # Rows 3 and 4: "predicting zero" on a mode. Exactly 1, with no tolerance, which is
    # what makes the slave bars of the per-mode figure a claim about capacity rather than
    # about truncation.
    @test rows[3].relative_error == 1.0
    @test rows[4].relative_error == 1.0
    @test rows[3].max_reduced == 0.0

    # `|λ|` comes through as a modulus, including for a complex pair.
    @test rows[1].eigenvalue_modulus ≈ 1.5
    @test rows[2].eigenvalue_modulus ≈ abs(2.5 + 1.0im)
    # And without a spectrum the split is still produced, with `NaN` in that column.
    @test isnan(modal_split(reduced, reference, X, B)[1].eigenvalue_modulus)

    # `ranks` selects and orders the reported rows: a page comparing conjugate pairs asks
    # for every other one and gets them in the order it asked.
    pairs = modal_split(reduced, reference, X, B; ranks = [3, 1])
    @test [row.rank for row in pairs] == [3, 1]
    @test pairs[2].relative_error ≈ 0.003878 rtol=1e-12

    # A genuinely non-diagonal projection, checked against the same arithmetic written out
    # by hand: `X' B` is what the page applies, and a transpose in the wrong place would
    # pass a diagonal test and fail this one.
    Bfull = [2.0 1.0; 0.0 3.0]
    Xfull = [1.0 2.0; -1.0 0.0]
    ref2 = [1.0 0.0 -1.0; 0.0 2.0 1.0]
    red2 = zeros(2, 3)
    q_expected = Xfull' * Bfull * ref2
    split = modal_split(red2, ref2, Xfull, Bfull)
    @test split[1].max_reference ≈ maximum(abs, view(q_expected, 1, :))
    @test split[2].max_reference ≈ maximum(abs, view(q_expected, 2, :))
    @test all(row -> row.relative_error == 1.0, split)

    @test_throws DimensionMismatch modal_split(zeros(2, 2), ref2, Xfull, Bfull)
    @test_throws DimensionMismatch modal_split(red2, ref2, Xfull, Matrix{Float64}(I, 3, 3))
    @test_throws ArgumentError modal_split(red2, ref2, Xfull, Bfull; ranks = [3])
end

@testset "R5: the amplitude axis is a length, and its map prints itself" begin
    # `max|φ₁ z₁| / L` in closed form: the maxima over the mesh and over time separate,
    # because |φ₁(x) z₁(t)| is a product of a function of x and a function of t.
    mode_shape = [0.3, -1.2, 0.5]
    z = [0.1, -0.25, 0.2]
    @test physical_amplitude(z, mode_shape, 4.0) ≈ 2.0 * 1.2 * 0.25 / 4.0
    # The paper's convention and the physical one differ by exactly two — a rigid shift on
    # a log axis, which is why neither is allowed to be silent.
    @test physical_amplitude(z, mode_shape, 4.0; factor = 1.0) ≈ 1.2 * 0.25 / 4.0
    @test physical_amplitude(z, mode_shape, 4.0) ==
          2 * physical_amplitude(z, mode_shape, 4.0; factor = 1.0)
    # A scalar `z` is the same call.
    @test physical_amplitude(-0.25, mode_shape, 4.0) ≈ 2.0 * 1.2 * 0.25 / 4.0
    # A complex master coordinate is taken by modulus, not by real part.
    @test physical_amplitude(0.15 + 0.2im, mode_shape, 4.0) ≈ 2.0 * 1.2 * 0.25 / 4.0

    @test_throws ArgumentError physical_amplitude(z, mode_shape, 0.0)
    @test_throws ArgumentError physical_amplitude(z, Float64[], 4.0)

    # `amplitude_map` reads the same number off a parametrisation's linear coefficient.
    # The oracle is the arithmetic the blade's own normalisation performs —
    # `factor · ‖φ₁‖∞ / L` on the `[1, 0, …]` column — written here on a synthetic `W` so
    # that the assertion does not depend on a serialised file from another repository.
    mset = MI.MultiindexSet([SVector(0, 0), SVector(1, 0), SVector(0, 1), SVector(2, 0)])
    coefficients = zeros(ComplexF64, 3, 1, 4)
    coefficients[:, 1, 2] .= ComplexF64.(mode_shape)      # the linear column φ₁
    coefficients[:, 1, 4] .= 17.0                         # a quadratic column, ignored
    W = (; poly = (; coefficients, multiindex_set = mset))

    map = amplitude_map(W; reference_length = 4.0)
    @test map.scale ≈ 2.0 * 1.2 / 4.0
    @test map.mode_peak ≈ 1.2
    @test map(0.25) ≈ physical_amplitude(0.25, mode_shape, 4.0)
    @test map(z) ≈ physical_amplitude(z, mode_shape, 4.0)
    @test map.row === nothing
    @test occursin("φ₁", sprint(show, MIME"text/plain"(), map))

    # A named row rather than the structure's peak: a page reporting one node's
    # displacement passes its row and gets that row's coefficient.
    at_row = amplitude_map(W; row = 1, reference_length = 4.0)
    @test at_row.scale ≈ 2.0 * 0.3 / 4.0
    @test at_row.row == 1

    # The refusal that matters: a set with no linear column would give a conversion of
    # exactly zero, putting every point of every amplitude axis at the origin.
    quadratic_only = MI.MultiindexSet([SVector(0, 0), SVector(2, 0)])
    @test_throws ArgumentError amplitude_map(
        (;
        poly = (; coefficients = zeros(ComplexF64, 3, 1, 2),
        multiindex_set = quadratic_only)))
    # And a linear column that is present but identically zero, which is the same defect
    # arriving by a different route.
    @test_throws ArgumentError amplitude_map(
        (; poly = (; coefficients = zeros(ComplexF64, 3, 1, 4), multiindex_set = mset)))

    # A stochastic `W` carries a trailing word axis; the linear displacement is the empty
    # word, and the map must read the same number off either shape.
    with_words = zeros(ComplexF64, 3, 1, 4, 5)
    with_words[:, 1, 2, 1] .= ComplexF64.(mode_shape)
    with_words[:, 1, 2, 3] .= 99.0                        # a word column, not the map's
    worded = amplitude_map(
        (; poly = (; coefficients = with_words, multiindex_set = mset));
        reference_length = 4.0)
    @test worded.scale ≈ map.scale
end

@testset "R8: the knob table prints the specification's rows from data" begin
    # Four rows of the redesign's closing table, verbatim. The printer is a printer: the
    # rows are the page's data, so a page whose measurement disagreed with the
    # specification prints its own number rather than the specification's.
    rows = [
        (;
            symptom = "flat in Q, flat in ΔT, flat in p; slaves at 100% in the " *
                      "per-mode split",
            cause = "transverse memory deleted at resets (term C)",
            knob = "evaluator: linear closure of the slaves with share; continuous " *
                   "coefficients where the terms allow",
            check = "per-mode bars; slave-share sweep"),
        (; symptom = "error ≈ 1 from rest",
            cause = "forcing absorbed in W (term D)",
            knob = "flag e_sigma (graph style on sigma)",
            check = "max|R[e_sigma, (l)]| ≠ 0; max|z| ≠ 0"),
        (; symptom = "grows with amplitude as a power; flat in Q, ΔT",
            cause = "amplitude truncation (term A)",
            knob = "p",
            check = "slope p + 1 in the peak amplitude; p and p + 2 agree"),
        (; symptom = "rises with ΔT past mu ≈ 1; unrestarted run above E = 1",
            cause = "per-window word truncation (term B)",
            knob = "shorten the window to mu <= 1, or raise Q at short windows " *
                   "(normal-form style)",
            check = "the epsilon_K guide")
    ]

    widths = (34, 30, 34, 30)
    text = sprint(io -> print_knob_table(io, rows; widths))
    lines = split(text, '\n')

    # The header carries the specification's own column wording.
    @test startswith(lines[1], "symptom on the figure")
    @test occursin("what it is", lines[1])
    @test occursin("knob", lines[1])
    @test occursin("check that confirms it", lines[1])
    @test all(==('-'), replace(lines[2], " " => ""))

    # Every cell is recovered from the rendering, which is what "reproduces the table"
    # means: unwrap each column of each block and it is the string that went in. This
    # catches a wrapper that dropped a word, reordered the columns, or hyphenated a
    # symbol — none of which a spot check for a substring would notice.
    starts = (1, widths[1] + 3, widths[1] + widths[2] + 5,
        widths[1] + widths[2] + widths[3] + 7)
    # Sliced by CHARACTER, not by byte: the cells carry `ΔT`, `≈` and `≠`, and a byte
    # range through them cuts a column two characters short — which is how this
    # reconstruction found its first two defects.
    function column_text(block, slot)
        pieces = String[]
        for line in block
            padded = collect(rpad(line, sum(widths) + 6))
            stop = slot == 4 ? length(padded) : starts[slot] + widths[slot] - 1
            piece = strip(String(padded[starts[slot]:min(stop, length(padded))]))
            isempty(piece) || push!(pieces, String(piece))
        end
        return join(pieces, " ")
    end

    blocks = Vector{Vector{String}}()
    current = String[]
    for line in lines[3:end]
        if isempty(strip(line))
            isempty(current) || push!(blocks, current)
            current = String[]
        else
            push!(current, line)
        end
    end
    isempty(current) || push!(blocks, current)

    @test length(blocks) == 4
    for (block, row) in zip(blocks, rows)
        @test column_text(block, 1) == row.symptom
        @test column_text(block, 2) == row.cause
        @test column_text(block, 3) == row.knob
        @test column_text(block, 4) == row.check
        # The wrapping actually happened on the long rows, so the reconstruction above is
        # a test of the wrapper and not of a single-line passthrough.
        @test length(block) >= 1
    end
    @test any(block -> length(block) >= 3, blocks)

    # No line runs past the table's width, which is what makes an `output.txt` comparison
    # independent of where it ran. Counted in characters, which is what `rpad` aligns on.
    @test maximum(line -> length(collect(line)), lines) <= sum(widths) + 6

    # A row without a check is the row a reader cannot act on, and it throws by name.
    @test_throws ArgumentError print_knob_table(IOBuffer(),
        [(; symptom = "s", cause = "c", knob = "k")])
    @test_throws ArgumentError print_knob_table(IOBuffer(), rows; widths = (4, 4, 4, 4))
end

end # module
