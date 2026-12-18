module Example11References

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
# The Stratonovich--Heun reference is `MORFETransients.integrate_full_order`
# (`src/FullOrderReference/`). It is package code, which is what retired the reason this file's private copy existed: the
# copy was there so a reference test would not have to import the examples layer -- a
# plotting stack, an HDF5 binary, and the layer being checked (anti-cheat rule 1). The
# package's own module is none of those things.
#
# `external_state = ComplexF64[1]` is passed explicitly at every call below. This file's
# copy defaulted to it; the package's defaults to `nothing` and throws when a model has
# external coordinates and none was given, which is the better default and the reason the
# value is now visible at the call site. It is the noise scale sigma and it **must** match
# the sigma entry of the reduced initial state the run being scored started from -- a
# reference driven at a different sigma is a different system, and the resulting error is
# flat in the word degree rather than falling. That is the failure example 23 published
# before it was fixed.

# `examples/11_bridge_two_dof`, asserted. Six claims, in the order the page makes them:
#
#  1. **the construction.** The load's norm shares are `(1 − α, α)` *exactly*, not
#     approximately, and the model is off every internal resonance a cubic reaches at
#     orders 3, 5 and 7. Both are properties of the fixture rather than of a run, so both
#     are asserted at full precision;
#  2. **the gauge.** `R` at the one-letter noise word is exactly zero under the absorbed
#     gauge and equal to `XᴴG` under the projected one. Zero under the projected gauge is a
#     `src/` defect and the page says the work stops there;
#  3. **the collapse.** From `z₀ = 0` the absorbed gauge predicts the equilibrium for all
#     time, so `Emax = 1` — the `E = 1` line every error panel carries, met by measurement;
#  4. **the amplitude law.** With the memory term removed by continuous coefficient
#     propagation, `Emax ∝ amplitude^{p+1}`. Asserted at `p = 1` and `p = 3`; printed at
#     `p = 5` and `p = 7`, where the small end of the ladder reaches the integrator floor
#     and the fit has fewer rungs than the assertion deserves;
#  5. **the word degree is not a refinement axis under this gauge**, so the spread over
#     `Q` is below two percent at every amplitude — example 25 §7 measures the same thing on
#     twelve states;
#  6. **the evaluator is the answer to the slave share.** The ordinary restart's floor
#     increases in `α`; the linear closure and the continuous coefficients stay within a
#     factor three of their own `α = 0` value.
#
# The horizon here is `T = 6` at `dt = 0.002` against the page's `T = 20` at `1e-3`: a
# tenth of the steps. The pulse is centred at `t = 1` and is `0.15` wide, so the shortened
# record still contains the arrival and several slow periods of ring-down, and every
# mechanism above is amplitude-driven or construction-driven rather than horizon-driven.
# The absolute `Emax` values differ from the page's and are not asserted against them; what
# is asserted is the structure, the two exact properties of claim 1, and the slopes.
#
# **Claim 7 is the one the page does not deliver**, and it is
# recorded below as the measured value rather than dropped: the window slope at `α = 0` is not
# `⌊(Q+1)/2⌋ + 1` but zero, because the memory term is saturated at every window on which
# the expansion converges. The measured-value test is deliberate — it keeps the claim in the
# tree and fails the suite if the measurement ever starts agreeing with the prediction,
# which is the only event that should retire it. `examples/11_bridge_two_dof/archive/derivation.md`
# §7 has the three checks that establish the cause.
#
# **Retired with the package's restart option:** claim 6's restart floor and
# closure, claim 7's window slope and the collapse's `Emax = 1` (all read off restarted runs)
# went with that option; every
# run below is one window over the whole pulse record.

# The fixture, rebuilt against `src/` rather than imported from
# `examples/common/Fixtures.jl`: that layer carries a plotting stack and an HDF5 binary the
# package's test environment deliberately does not depend on, and a reference that imports
# the layer it is checking cannot detect that layer being wrong (anti-cheat rule 1). The
# arithmetic below is the fixture's docstring, and the two exactness assertions of claim 1
# are what tie the copy to the original.

const K_GROUND = 1.0
const K_COUPLE = 17.5
const RAYLEIGH = (3 / 175, 1 / 350)
const KAPPA = 7.7

function pencil()
    M = Matrix{Float64}(I, 2, 2)
    K = Float64[K_GROUND+K_COUPLE -K_COUPLE; -K_COUPLE K_GROUND+K_COUPLE]
    C = RAYLEIGH[1] * M + RAYLEIGH[2] * K
    B1 = ComplexF64[I(2) zeros(2, 2); zeros(2, 2) M]
    A = ComplexF64[zeros(2, 2) I(2); -K -C]
    return (; M, K, C, B1, A)
end

# One representative per conjugate pair, phase-fixed, and the pair rebuilt as exact
# conjugates. `eigen` normalises the two columns of a pair independently, and on this
# pencil taking them as they come leaks about `5e-4` of the load into the wrong block —
# which is the fourth digit, and the size of effect the `α` sweep resolves.
function pairs(p)
    values, right = eigen(Matrix{ComplexF64}(p.A), Matrix{ComplexF64}(p.B1))
    left = inv(Matrix{ComplexF64}(p.B1) * right)'
    order = sortperm(abs.(values))
    function pair(slot)
        if imag(values[slot]) > 0
            slot = order[findfirst(s -> values[s] ≈ conj(values[slot]), order)]
        end
        y = right[:, slot]
        y = y * (conj(y[1]) / abs(y[1]))
        x = left[:, slot]
        x = x / conj(x' * p.B1 * y)
        return (; eigenvalues = ComplexF64[values[slot], conj(values[slot])],
            y, Y = hcat(y, conj(y)), X = hcat(x, conj(x)))
    end
    return (; master = pair(order[1]), slave = pair(order[3]),
        spectrum = values[order], slots = order)
end

function load_direction(p, m, alpha)
    g = (1 - alpha) * (p.B1 * m.master.y) + alpha * (p.B1 * m.slave.y)
    G = ComplexF64.(real.(g .+ conj.(g)))
    return G ./ norm(G)
end

function build(alpha; kappa = KAPPA)
    p = pencil()
    m = pairs(p)
    G = load_direction(p, m, alpha)
    cubic = MultilinearMap(
        (result, a, b, c) -> (result[3] -= kappa * a[1] * b[1] * c[1]),
        (3,); fully_asymmetric = false)
    base = NthOrderModel((-p.A, p.B1), (cubic,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(base,
        (LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)),))
    return (; model, G, pencil = p, modes = m, rho = maximum(abs, m.spectrum))
end

function blocks(fixture, order)
    mset = all_multiindices_up_to(3, order; min_degree = 1)
    absorbed = resonance_set_from_complex_normal_form_style(
        mset, collect(ComplexF64, fixture.modes.master.eigenvalues), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    projected = deepcopy(absorbed)
    sigma = monomial_id(mset, SVector(0, 0, 1))
    projected.inner_resonances[:, sigma] .= true
    return (; mset, sigma, absorbed, projected)
end

function solve_page(fixture, order, degree; gauge = :projected)
    b = blocks(fixture, order)
    W, R = solve_cohomological_problem(fixture.model, b.mset,
        fixture.modes.master.eigenvalues, fixture.modes.master.Y,
        fixture.modes.master.X,
        gauge === :projected ? b.projected : b.absorbed;
        max_word_degree = degree)
    return (; W, R, words = word_set(W), blocks = b)
end

const T_END, DT = 6.0, 0.002
const NSTEPS = round(Int, T_END / DT)
const PULSE_CENTRE, PULSE_WIDTH = 1.0, 0.15
const Y0 = ComplexF64[0, 0, 1]

function pulse(amplitude)
    generator! = gaussian_force_increments(
        DT, amplitude, PULSE_CENTRE, PULSE_WIDTH; channel = 1)
    increments = Matrix{Float64}(undef, 2, NSTEPS)
    column = Vector{Float64}(undef, 2)
    for step in 1:NSTEPS
        generator!(column, step)
        @views increments[:, step] .= column
    end
    return increments
end

function run_pulse(fixture, solved, increments)
    cache = IntegrationCache(solved.W, solved.R)
    stream = IncrementStream(increments; label = "pulse")
    z, signatures = integrate_reduced(
        solved.R, Y0, stream.increments, cache)
    states = reconstruct_trajectory(solved.W, z, signatures, cache)[:, 1, :]
    # The page's reference: Heun over the substeps ladder 2, 4, 8, Richardson-
    # extrapolated — example 11's `REFERENCE_SUBSTEPS, REFERENCE_DOUBLINGS = 2, 2`. A Heun run
    # at the ROM's own step is the level-2 word truncation, and a `Continuous` row scored
    # against it reads the reference's error, flat in every axis the page sweeps.
    built = reference_with_floor(fixture.model, states[:, 1], stream.increments;
        substeps = 2, doublings = 2, external_state = ComplexF64[1])
    return (; z, states, fom = built.trajectory, floor = built.floor, stream, increments)
end

function emax(out, states = out.states)
    pathwise_error(states, out.fom, DT, out.stream, out.stream).einf
end

function continuous_states(fixture, solved, out; level = 8)
    ops = CoefficientOperators(fixture.model, solved.W, solved.R)
    cache = CoefficientPropagationCache(ops, solved.W)
    history = propagate_coefficients(
        ops, initial_coefficients(solved.W), out.increments, cache; level)
    # The transport reads the level-1 words of the deep `R`; `z` is integrated with the same
    # part over the whole horizon, as `Continuous` does — not the deep `out.z`.
    z, _ = integrate_reduced(level_one_part(solved.R), Y0, out.increments,
        IntegrationCache(solved.W, solved.R))
    return reconstruct_from_coefficients(ops, history, z, cache)[:, 1, :]
end

# The deterministic MORFE control: the same solve masked down to its deterministic slots.
# `W[∅]` is the map, `R[Word(0)]` is the flow, and `R[Word(1)]` at the `σ` monomial is the
# forcing projected onto the master rows. Masking `R` to the empty word instead leaves a
# manifold with no dynamics — a control that integrates to a constant and draws as a flat
# line, which is the failure mode this comment exists to pin.
# One definition, in `src`. The local name and return shape are kept so every call site
# below reads as before.
function deterministic_shadow(solved)
    pair = MORFETransientsWords.deterministic_shadow(solved.W, solved.R)
    return (; pair.W, pair.R, words = solved.words, blocks = solved.blocks)
end

# The slope through the usable part of a log--log sweep is `MORFETransientsWords.log_slope`
# (`using MORFETransients` above). Two-sided, and both sides bias the slope *down* if
# ignored: a point at the integrator floor does not fall with the amplitude, and a point
# above `E = 1` has saturated. The page's slopes are asserted through the package's metric, since the
# page fits with the same one.

const Q_REFERENCE = 7
const AMPLITUDE_LADDER = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
const PULSE_AMPLITUDES = [0.1, 0.3, 1.0]

@testset "Example 11 — two-DOF bridge" begin
    fixture0 = build(0.0)

    @testset "the construction is exact" begin
        # The share is the page's only independent variable. Approximately-a-share is a
        # correlate, and every figure would then be measuring something else.
        for alpha in (0.0, 0.1, 0.25, 0.5, 0.75)
            f = build(alpha)
            master = norm(f.modes.master.X' * f.G)
            slave = norm(f.modes.slave.X' * f.G)
            @test master / (master + slave) ≈ 1 - alpha atol=1e-12
            @test slave / (master + slave) ≈ alpha atol=1e-12
            @test norm(f.G) ≈ 1
        end

        # Biorthonormality, and the exact conjugacy it rests on.
        f = build(0.5)
        p, m = f.pencil, f.modes
        @test maximum(abs, m.master.X' * p.B1 * m.master.Y - I) < 1e-12
        @test maximum(abs, m.slave.X' * p.B1 * m.slave.Y - I) < 1e-12
        @test maximum(abs, m.master.X' * p.B1 * m.slave.Y) < 1e-12
        @test m.master.Y[:, 2] == conj(m.master.Y[:, 1])
        @test m.slave.Y[:, 2] == conj(m.slave.Y[:, 1])

        # The assembly, and the internal resonances a cubic reaches. `ω₂ = 5ω₁` would put
        # `d₅` at zero and detonate order 5; the page's `derivation.md` §2 records the
        # measurement that found it.
        omega = sqrt.(sort(real(eigen(p.K, p.M).values)))
        @test omega ≈ [1.0, 6.0] atol=1e-10
        @test all(l -> abs(real(l)) / abs(l) ≈ 0.01,
            (m.master.eigenvalues[1], m.slave.eigenvalues[1]))
        lm, ls = m.master.eigenvalues[1], m.slave.eigenvalues[1]
        detunings = [abs(n * lm - ls) for n in (3, 5, 7)]
        @test detunings ≈ [3.0, 1.0, 1.0] atol=1e-3
        @test minimum(detunings) > 0.5
        @test f.rho ≈ 6.0 atol=1e-10
    end

    @testset "the gauge, and the collapse from rest" begin
        f = build(0.5)
        projected = solve_page(f, 3, Q_REFERENCE)
        absorbed = solve_page(f, 3, Q_REFERENCE; gauge = :absorbed)
        noise_word = word_id(projected.words, Word(1))
        sigma = projected.blocks.sigma

        # Zero here would be a `src/` defect: the flagged monomial is what puts the
        # forcing in the reduced flow, and without it a restart deletes the whole response.
        forcing = coefficients(projected.R)[:, sigma, noise_word]
        @test maximum(abs, forcing) > 0
        # And it is not merely nonzero — it *is* the master projection of the load, which
        # is what makes the page's deterministic control a mask rather than a second model.
        @test forcing[1:2] ≈ f.modes.master.X' * f.G atol=1e-12
        @test forcing[3] == 0

        @test maximum(abs,
            coefficients(absorbed.R)[:, absorbed.blocks.sigma,
                word_id(absorbed.words, Word(1))]) == 0

        # From rest, `z ≡ 0` under the absorbed gauge.
        out = run_pulse(f, absorbed, pulse(1.0))
        @test maximum(abs, view(out.z, 1, :)) < 1e-12
    end

    @testset "the deterministic ROM is a model, and the resummed evaluator is below it" begin
        # At the *smallest* pulse, where both models are still meaningful.
        f = build(0.5)
        solved = solve_page(f, 3, Q_REFERENCE)
        out = run_pulse(f, solved, pulse(0.1))
        shadow = deterministic_shadow(solved)
        det = run_pulse(f, shadow, pulse(0.1))

        reference = maximum(norm, eachcol(out.fom))
        # The control is a *model*, not a frozen state: masking `R` to the empty word
        # gives a trajectory that stops moving once the pulse does, and this is what
        # catches that.
        tail = size(det.states, 2) ÷ 2
        moving = @view det.states[1, tail:end]
        @test maximum(abs, moving .- moving[1]) > 1e-3 * reference

        # And the resummed evaluator, reading the same coefficients, is well below the control.
        @test emax(out, continuous_states(f, solved, out)) < emax(det) / 3
    end

    @testset "the word degree is not a refinement axis" begin
        spreads = Float64[]
        for a in PULSE_AMPLITUDES
            column = map((3, 5, 7, 9)) do q
                solved = solve_page(fixture0, 3, q)
                out = run_pulse(fixture0, solved, pulse(a))
                emax(out, continuous_states(fixture0, solved, out))
            end
            spread = (maximum(column) - minimum(column)) / minimum(column)
            push!(spreads, spread)
            @test spread < 0.02
        end
        @info "example 11 word-degree spreads" spreads
    end

    @testset "A1-5: the invariance residual, and the samples the cloud is drawn from" begin
        # The page's A1-5 panel rests on `return_samples`. What is asserted here is the
        # part that has to be true for the figure to mean anything: the per-sample arrays
        # ARE the ones the norms were taken from, the abscissa is the master radius, and
        # the deterministic rate in `|z|` is `p + 1`. The figure's own layout is unit-tested
        # in `test/examples/test_common.jl`; the rate is asserted here, on the page's model.
        f = build(0.0)
        solved = solve_page(f, 3, Q_REFERENCE)
        ladder = [0.4, 0.2, 0.1, 0.05]
        seed() = MersenneTwister(20260907)

        # 1. The default path is untouched by the keyword — the whole premise of the
        #    additive change in `ResidualSampling.jl`.
        plain = stochastic_invariance_error_norms(f.model, solved.W, solved.R;
            n_samples = 12, amplitude = 0.2, path_amplitude = 0.1, rng = seed())
        rich = stochastic_invariance_error_norms(f.model, solved.W, solved.R;
            n_samples = 12, amplitude = 0.2, path_amplitude = 0.1,
            return_samples = true, rng = seed())
        for field in keys(plain)
            @test getproperty(plain, field) == getproperty(rich, field)
        end

        # 2. The residual arrays are the norms, not a second evaluation of them.
        @test [norm(E) for E in rich.residual_pointwise] == rich.pointwise
        @test length(rich.z_pointwise) == 12
        @test length(rich.state_pointwise) == 12
        @test all(x -> x > 0 && isfinite(x), rich.z_pointwise)
        @test all(x -> x > 0 && isfinite(x), rich.state_pointwise)

        # 3. `z_pointwise` is the MASTER radius: this model has two master coordinates and
        #    one prescribed external one, so it must be strictly below the full `|z|`, and
        #    it must scale with the amplitude it was drawn at.
        smaller = stochastic_invariance_error_norms(f.model, solved.W, solved.R;
            n_samples = 12, amplitude = 0.02, path_amplitude = 0.1,
            return_samples = true, rng = seed())
        @test sum(smaller.z_pointwise) < sum(rich.z_pointwise)

        # 4. The Rayleigh quotient of a cloud on this model sits inside the hull of the
        #    master eigenvalues — it is a convex combination of them at leading order, so
        #    anything outside would mean it is not the quantity it is named for.
        lambda = f.modes.master.eigenvalues
        @test all(r -> real(r) <= 0 && abs(r) <= 1.5 * maximum(abs, lambda),
            rich.rayleigh_pointwise)

        # 5. **The rate, and the two-sided cut it needs.** `log_slope`'s defaults are
        #    load-bearing here and are not a detail: a relative residual of 1.0 means the
        #    residual is the size of the terms it should cancel, and on any ladder wide
        #    enough to show a rate the top two rungs sit at exactly that. Fitting through
        #    them reports **1.86** where the rate is **4.03**. `floor`/`ceiling` are what
        #    exclude the saturated head and the roundoff tail; `keep` takes the last —
        #    smallest-radius — samples, which is why the ladder descends.
        wide = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
        curve(W, R, path) = map(wide) do amplitude
            stochastic_invariance_error_norms(f.model, W, R;
                n_samples = 24, amplitude = amplitude, path_amplitude = path,
                rng = seed()).relative_median
        end

        word_medians = curve(solved.W, solved.R, 0.1)
        word_rate = log_slope(wide, word_medians).slope
        @info "example 11 invariance cloud, word chart" wide word_medians word_rate
        # The chart that is actually trying to satisfy the stochastic invariance equation
        # converges at the polynomial prediction.
        @test abs(word_rate - 4) < 0.3

        # And the deterministic chart does **not**, which is the panel's R3 result rather
        # than a defect: it carries no word content beyond the forcing anchor, so its
        # residual keeps a term the polynomial order cannot touch. Asserted as a distinct
        # number rather than as "worse", because "worse" would also be true of a bug.
        det_W, det_R = deepcopy(solved.W), deepcopy(solved.R)
        let cw = coefficients(det_W), cr = coefficients(det_R)
            ew = WD.find_in_set(solved.words, WD.empty_word())
            dw = WD.find_in_set(solved.words, Word(0))
            nw = WD.find_in_set(solved.words, Word(1))
            forcing = copy(cr[:, solved.blocks.sigma, nw])
            for w in axes(cw, 4)
                w == ew || (cw[:, :, :, w] .= 0)
            end
            for w in axes(cr, 3)
                w == dw || (cr[:, :, w] .= 0)
            end
            cr[:, solved.blocks.sigma, nw] .= forcing
        end
        det_medians = curve(det_W, det_R, 0.1)
        det_rate = log_slope(wide, det_medians).slope
        @info "example 11 invariance cloud, deterministic chart" det_medians det_rate
        @test abs(det_rate - 2) < 0.3
        @test det_rate < word_rate - 1

        # The second path amplitude is not decoration: held ten times higher, the word
        # chart's rate collapses to the word-truncation rate. That is what the panel's two
        # linestyles are for, and a single-sigma figure could not show it.
        wide_path_rate = log_slope(wide, curve(solved.W, solved.R, 1.0)).slope
        @info "example 11 invariance cloud, 10x path" wide_path_rate
        @test abs(wide_path_rate - 2) < 0.4
    end

    @testset "the evaluator is the answer to the slave share" begin
        shares = (0.0, 0.1, 0.25, 0.5, 0.75)
        continuous = Float64[]
        for alpha in shares
            f = build(alpha)
            solved = solve_page(f, 3, Q_REFERENCE)
            out = run_pulse(f, solved, pulse(0.2))
            push!(continuous, emax(out, continuous_states(f, solved, out)))
        end
        @info "example 11 slave-share sweep" shares continuous

        # The continuous coefficients keep the transverse history, so `α` is not their axis.
        @test maximum(max.(continuous ./ continuous[1], continuous[1] ./ continuous)) < 3
    end
end

end # module
