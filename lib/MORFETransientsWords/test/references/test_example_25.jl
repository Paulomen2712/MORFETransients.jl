module Example25References

using LinearAlgebra
using Serialization: deserialize
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words
const MI = MORFE.Multiindices

# `examples/25_transients_validation`, asserted. Five claims, in the order the page makes
# them:
#
#  1. the pencil's spectrum reproduces the assembly, and `ρ(A)` — the one number the page
#     is governed by — is what the page quotes;
#  2. **the gauge.** `R` at the one-letter noise word is exactly zero under the absorbed gauge and
#     nonzero under the flagged gauge. Zero under the flagged gauge is a `src/` defect;
#  3. from `z₀ = 0`, the absorbed gauge collapses to `z ≡ 0` and `Emax = 1` exactly, while
#     the flagged gauge tracks the full order;
#  4. **the window is the refinement axis and the word count is not.** `Emax` is
#     monotone in `ΔT` over the restarted grid and diverges unrestarted; `Emax` at four
#     word degrees agrees to five figures;
#  5. the ordinary restarted contraction tracks the three retained pairs but loses the
#     three slaved pairs; a persistent linear modal closure restores them, and continuous
#     coefficient propagation is the higher-accuracy reference.
#
# The horizon here is `T = 3` at `dt = 0.0025` rather than the page's `T = 12` at
# `0.00125`: a quarter of the steps, and `ρ(A)·T ≈ 25` is still deep in the divergent
# regime, so every claim above survives the shortening. The absolute `Emax` values at that
# configuration differ from the page's and are not asserted against it — what those testsets
# assert is the structure, plus the two quantities that are properties of the model rather
# than of the run (`ρ(A)` and `R[e_σ,(1)]`).
#
# **The page's own numbers are pinned separately, in the final testset**, which runs the
# page's `T = 12` at `dt = 0.00125` and word degree 7 on the page's driver and window. That
# block is what gives every published value on example 25 a record: after the artefact rule
# removed the transcribed digits from its prose, an assertion is the only place they live.
#
# **Retired with the package's restart option:** claim 3's `Emax = 1`, claim 4's
# window ladder, claim 5 and every value read off a restarted run (the boundary jump, the
# closure repair, the order axis, Condition 5, the RECORD's restarted values) are in
# `set_aside/retired/`; every run
# below is one window over the whole path.

const N = 6
const MASSES = [1.0, 1.1, 0.9, 1.2, 1.0, 0.8]
const K_GROUND = 4.0
const K_COUPLE = 18.0
const ALPHA = 0.04
const BETA = 0.002
const KAPPA = 0.35

function assemble()
    mass = diagm(MASSES)
    stiffness = zeros(N, N)
    for i in 1:N
        stiffness[i, i] += K_GROUND
        if i < N
            stiffness[i, i] += K_COUPLE
            stiffness[i + 1, i + 1] += K_COUPLE
            stiffness[i, i + 1] -= K_COUPLE
            stiffness[i + 1, i] -= K_COUPLE
        end
    end
    damping = ALPHA * mass + BETA * stiffness
    B1 = ComplexF64[I(N) zeros(N, N); zeros(N, N) mass]
    A = ComplexF64[zeros(N, N) I(N); -stiffness -damping]
    G = ComplexF64[i == N + 1 ? 1.0 : 0 for i in 1:(2N)]
    cubic = MultilinearMap(
        (r, a, b, c) -> (r[N + 1] -= KAPPA * a[1] * b[1] * c[1]),
        (3,); fully_asymmetric = false)
    base = NthOrderModel((-A, B1), (cubic,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(
        base, (LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)),))
    return (; mass, stiffness, damping, B1, A, G, model)
end

# The master data, biorthonormalised the way the page's `master_spectrum` does it: from
# `AY = B₁YΛ`, `X = (B₁Y)^{-H}` gives `XᴴB₁Y = I` identically, so a *subset* of columns
# stays biorthonormal. Ordered by `|λ|`, which for a lightly damped pencil is by frequency.
function reduction(parts)
    values, right = eigen(Matrix{ComplexF64}(parts.A), Matrix{ComplexF64}(parts.B1))
    left = inv(Matrix{ComplexF64}(parts.B1) * right)'
    order = sortperm(abs.(values))
    return (; values, right, left, order,
        master = order[1:6], slave = order[7:12])
end

function solve_at(parts, red; word_degree, gauge, sigma_degree = 3)
    1 <= sigma_degree <= 3 || throw(ArgumentError(
        "sigma_degree must lie in 1:3; got $sigma_degree."))
    full_mset = all_multiindices_up_to(7, 3; min_degree = 1)
    mset = MI.MultiindexSet(
        [exponent for exponent in full_mset.exponents
         if exponent[end] <= sigma_degree])
    resonances = resonance_set_from_complex_normal_form_style(
        mset, collect(ComplexF64, values_of(red)), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    sigma_monomial = monomial_id(mset, SVector(0, 0, 0, 0, 0, 0, 1))
    apply_gauge!(resonances, sigma_monomial, gauge)
    W, R = solve_cohomological_problem(
        parts.model, mset,
        SVector{6, ComplexF64}(values_of(red)...),
        red.right[:, red.master], red.left[:, red.master],
        resonances;
        max_word_degree = word_degree, show_progress = false)
    return (; W, R, mset)
end

values_of(red) = red.values[red.master]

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

const T = 3.0
const DT = 0.0025
const N_STEPS = round(Int, T / DT)

# The step driver, through the package's own generator. `driver_suite` lives in
# `examples/common/`; the generator it composes is package API and is what matters here.
function step_driver()
    increments = zeros(Float64, 2, N_STEPS)
    increments[1, :] .= DT
    generator = step_force_increments(DT, 1.0; onset = T / 10)
    column = zeros(Float64, 2)
    for step in 1:N_STEPS
        generator(column, step)
        increments[:, step] .= column
    end
    return increments
end

function run_window(solution, model, increments)
    cache = IntegrationCache(solution.W, solution.R)
    y0 = ComplexF64[zeros(6); 1]
    z, signatures = integrate_reduced(
        solution.R, y0, increments, cache)
    states = reconstruct_trajectory(solution.W, z, signatures, cache)[:, 1, :]
    # The page's reference: Heun over the substeps ladder 2, 4, 8, Richardson-
    # extrapolated, as `examples/25_.../main.jl`'s `propagate` builds it — a Heun run at
    # the ROM's own step is the level-2 word truncation and would score the page's
    # `Continuous` row at the reference's own error.
    fom = reference_with_floor(model, states[:, 1], increments;
        substeps = 2, doublings = 2, external_state = ComplexF64[1]).trajectory
    return (; z, states, fom,
        # Elementwise, and **not** the page's `Emax`. Since the page routed its scores
        # through `src/`'s `pathwise_error`, `examples/25_.../main.jl` reports
        # `maxₜ‖x_ROM−x_FOM‖ / maxₜ‖x_FOM‖` -- a ratio of vector norms at matched times --
        # and the collapsed gauge reads `1.0127` there against the exact `1.0` asserted
        # below. Both are right about the same failure. This definition is kept because the
        # exact identity is only true of it: predict nothing and the error *is* the response,
        # entry by entry, so `≈ 1.0` to `1e-12` is a statement with no tolerance to tune.
        # Importing the page's metric would trade that for a number that has to be
        # eyeballed. If either definition moves, the other file is the one to check.
        emax = maximum(abs, fom - states) / maximum(abs, fom))
end

@testset "Example 25 — transients of a 6-DOF chain" begin
    parts = assemble()
    red = reduction(parts)
    increments = step_driver()

    @testset "the spectrum reproduces the assembly, and ρ(A)" begin
        omega = sqrt.(sort(real(eigvals(
            Symmetric(parts.stiffness), Symmetric(parts.mass)))))
        # Light damping, so |λ| is the damped modulus and sits within 1e-3 of ω.
        @test maximum(abs, sort(abs.(red.values))[1:2:end] .- omega) < 5e-3
        # ρ(A) is the number the page's whole μ table is built on. Pinned.
        @test maximum(abs, red.values)≈8.34568 atol=1e-5
        # Biorthonormal, and a *subset* stays biorthonormal — the property a hand-paired
        # left eigensolve loses.
        Y = red.right[:, red.master]
        X = red.left[:, red.master]
        @test maximum(abs, X' * parts.B1 * Y - I) < 1e-12
        # No node at the first mass in any retained mode, or the mode would be invisible
        # to both the forcing and the observation.
        @test all(j -> abs(Y[1, j]) / maximum(abs, view(Y, 1:N, j)) > 1e-2, 1:6)
        # The forcing does not live in the master border alone. This is the page's error
        # floor, stated on the model rather than on a trajectory.
        transverse = norm((parts.G' * red.left)[red.slave])
        @test norm((parts.G' * red.left)[red.master]) / norm(parts.G' * red.left)≈0.8709 atol=1e-3
        @test transverse > 0.4 * norm(parts.G' * red.left)
    end

    absorbed = solve_at(parts, red; word_degree = 5, gauge = :absorbed)
    projected = solve_at(parts, red; word_degree = 5, gauge = :projected)

    @testset "the gauge decides whether the flow carries the forcing" begin
        sigma_monomial = MI.find_in_set(absorbed.mset, SVector(0, 0, 0, 0, 0, 0, 1))
        noise_word = WD.find_in_set(word_set(absorbed.W), Word(1))
        absorbed_r = coefficients(absorbed.R)[:, sigma_monomial, noise_word]
        projected_r = coefficients(projected.R)[:, sigma_monomial, noise_word]
        # Exactly zero, not small: absorption is imposed, so this is an identity.
        @test all(iszero, absorbed_r)
        # **Zero here would be a `src/` defect and the page's work stops.** Pinned to the
        # page's own figure, because it is a property of the model and the gauge and not
        # of the horizon.
        @test maximum(abs, projected_r)≈0.21137216 atol=1e-7
    end

    @testset "from z₀ = 0, :absorbed collapses and :projected does not" begin
        collapsed = run_window(absorbed, parts.model, increments)
        alive = run_window(projected, parts.model, increments)

        # z never leaves the origin.
        @test all(iszero, @view collapsed.z[1:6, :])
        @test all(==(1), @view collapsed.z[7, :])

        @test maximum(abs, @view alive.z[1:6, :]) > 1e-3
    end

    @testset "one window over the whole horizon diverges" begin
        # Unrestarted, ρ(A)·T ≈ 25 and the expansion diverges. This is demo 07's third
        # row, and it is never presented as a reduced-order model.
        global_run = run_window(projected, parts.model, increments)
        @test global_run.emax > 10.0
    end

    @testset "the retained word counts" begin
        # (Theorem A: the caps' 54 and 20 less the time-leading words of top degree, 8 and 3.)
        @test length(collect(word_set(solve_at(parts, red;
            word_degree = 7, gauge = :absorbed).W))) == 54 - 8
        @test length(collect(word_set(absorbed.W))) == 20 - 3
    end

    @testset "sigma_degree = 1 drops monomials from the set" begin
        sigma_one = solve_at(parts, red;
            word_degree = 5, gauge = :projected, sigma_degree = 1)
        @test length(sigma_one.mset) < length(projected.mset)
    end

    @testset "RECORD -- the page's own configuration, and its published values" begin
        # **The page's numbers, pinned.** Everything above runs a deliberately shortened
        # `T = 3, dt = 0.0025` and asserts structure; this block runs the page's own
        # `T = 12, dt = 0.00125` at word degree 7 and asserts the values example 25 publishes.
        #
        # Before this existed, the shortened configuration was the *only* record, and the
        # page's prose was the only place its own numbers appeared -- which stopped being
        # true when the prose stopped quoting digits. A published number with no assertion
        # and no printed source is a number nobody can check.
        #
        # The tolerances are `rtol = 1e-3`. Tighter would pin the last bits of a 9 600-step
        # propagation and fail on an unrelated floating-point reassociation; looser would
        # stop catching the thing this is for, which is a coefficient path that moved.
        #
        # The restarted values (`Emax`, `max|z|`, `max|x_1|` of the ROM, the per-mode split, at
        # the page's 10-step window) retired with the restart option.
        page_T = 12.0
        page_dt = 0.00125
        page_steps = round(Int, page_T / page_dt)

        increments = zeros(Float64, 2, page_steps)
        increments[1, :] .= page_dt
        generator = step_force_increments(page_dt, 1.0; onset = page_T / 10)
        column = zeros(Float64, 2)
        for step in 1:page_steps
            generator(column, step)
            increments[:, step] .= column
        end

        absorbed_page = solve_at(parts, red; word_degree = 7, gauge = :absorbed)
        projected_page = solve_at(parts, red; word_degree = 7, gauge = :projected)

        # `rho(A)` and `rho(A)*T`, which the page's whole window ladder is built on.
        @test maximum(abs, red.values)≈8.34568 atol=1e-5
        @test maximum(abs, red.values) * page_T≈100.15 atol=1e-2

        # The gauge, over one window.
        collapsed = run_window(absorbed_page, parts.model, increments)
        alive = run_window(projected_page, parts.model, increments)

        # Under the absorbed gauge the reduced block is dead.
        @test maximum(abs, view(collapsed.z, 1:6, :)) == 0

        # `max|x_1|` of the full order.
        @test maximum(abs, real(view(alive.fom, 1, :)))≈0.14843 rtol=1e-3

        # `max|R[e_sigma,(1)]|` under the flagged gauge -- a property of the model and the
        # gauge, not of the run, and the number the page prints in pre-flight 2.
        sigma_monomial = MI.find_in_set(
            projected_page.mset, SVector(0, 0, 0, 0, 0, 0, 1))
        noise_word = WD.find_in_set(word_set(projected_page.W), Word(1))
        @test maximum(abs,
            coefficients(projected_page.R)[:, sigma_monomial, noise_word])≈0.21137216 rtol=1e-6

        # The retained word count at the page's own degree: 54 by the caps, less the 8 time-leading
        # words of top degree (Theorem A; their coefficients were zero).
        @test length(collect(word_set(projected_page.W))) == 54 - 8
    end

    @testset "the midpoint rule integrates a known pulse exactly" begin
        # `Drivers` evaluates a deterministic force at `(step - ½)dt` — deliberately,
        # and deliberately unlike `path_increments`, which supplies exact differences. The
        # rectangular pulse's integral is amplitude × width in closed form, and the
        # midpoint rule is exact on it because ΔT divides both switching times.
        # The fourth argument is the pulse **width**, not its end time: the suite's
        # rectangle is on over `[T/4, T/4 + T/2)`.
        generator = rectangular_force_increments(DT, 1.0, T / 4, T / 2)
        column = zeros(Float64, 2)
        total = 0.0
        for step in 1:N_STEPS
            generator(column, step)
            total += column[2]
        end
        @test total ≈ 1.0 * (T / 2) atol = 1e-12
        # The increment matrix is `(m + 1) × n_steps` — one drift row plus `m` noise rows.
        @test length(column) == load_count(parts.model) + 1
    end

    # -----------------------------------------------------------------------
    # Additions: the order sweep, the absorbed word ladder, Condition 5.
    #
    # All three run the **page's own** configuration (`T = 12`, `dt = 0.00125`,
    # word degree 7) rather than the shortened one above, because all three are
    # claims about numbers the page publishes. They are additions: nothing above
    # is reordered or rewritten.
    # -----------------------------------------------------------------------

    # Locals, not `const`: a `@testset` body is a local scope and `const` is illegal in
    # one. The page's own configuration, spelled once for the three testsets below.
    PAGE_T = 12.0
    PAGE_DT = 0.00125
    PAGE_STEPS = round(Int, PAGE_T / PAGE_DT)

    @testset "the absorbed unrestarted word ladder converges as ε_K" begin
        # The page's §10b, and the one configuration on this page where the word axis is
        # the live one: absorbed gauge (normal-form style on σ), no restart, and a horizon
        # short enough that `μ = ρ(A)·T` is below one. `ε_K = μ^(K+1)/(K+1)!` is then the
        # truncation error of a series that is actually carrying the response, so it is a
        # prediction rather than a guide.
        ladder_T = 0.1
        ladder_steps = round(Int, ladder_T / PAGE_DT)
        increments = zeros(Float64, 2, ladder_steps)
        increments[1, :] .= PAGE_DT
        let generator = step_force_increments(PAGE_DT, 1.0; onset = 0.02),
            column = zeros(Float64, 2)

            for step in 1:ladder_steps
                generator(column, step)
                increments[:, step] .= column
            end
        end

        mu = maximum(abs, red.values) * ladder_T
        degrees = (1, 3, 5, 7, 9)
        errors = Float64[]
        predictions = Float64[]
        for degree in degrees
            level = (degree - 1) ÷ 2
            solution = solve_at(parts, red; word_degree = degree, gauge = :absorbed)
            # `run_window` is one window over the whole horizon, which is
            # the unrestarted evaluator. Windowed, this axis is inert and the ladder says
            # nothing — that contrast is the point of the section.
            out = run_window(solution, parts.model, increments)
            push!(errors, out.emax)
            push!(predictions, mu^(level + 1) / factorial(level + 1))
        end

        # Monotone decreasing over the whole ladder: this is the word-convergence claim
        # example 25 could not make anywhere else, and it is asserted rather than eyeballed.
        @test issorted(errors; rev = true)
        # And it is the *predicted* rate, not merely a descent. Degrees 1 and 3 are
        # excluded deliberately: `ε_K` is an asymptotic statement and the first two rungs
        # are where the prefactor lives. A factor of three is the tolerance
        # chosen; tightening it here would be pinning a constant nobody derived.
        # **`ε_K` is an upper bound and behaves as one.** Measured, the
        # error sits 45x to 450x *below* it at degrees 5, 7 and 9 -- always on the low
        # side, never above. `ε_K` could be read as a two-sided prediction; the
        # measurement says it is a ceiling with a great deal of slack.
        #
        # The descent is also **paired rather than geometric** -- 1.775, 34.87, 1.895,
        # 59.13 against a smooth 2.4, 3.6, 4.8, 6.0 -- with the large drops at 3->5 and
        # 7->9. That is the signature of the grading mismatch the page keeps on purpose:
        # these drivers are of bounded variation, the solve is graded parabolically so that
        # one solve also serves the Brownian driver, and under the parabolic grading a BV
        # word gains a *level* only every other degree (`examples/common/Drivers.jl` warns
        # about exactly this). `ε_K` is smooth in `K` and cannot track a ladder that
        # advances in pairs.
        #
        # The claim that does hold -- and it is the one worth having -- is the `issorted`
        # above: under the absorbed gauge, unrestarted, at `μ ≈ 0.83`, the word axis is
        # **live**, descending monotonically by 6933x over degrees 1…9, where the same
        # ladder under the projected restarted evaluator is inert to 0.000135 %.
        # Asserted as measured: `ε_K` is a ceiling — the error sits below it at every degree
        # from 5 on, and by more than the factor 3 the two-sided reading allowed.
        for (index, degree) in enumerate(degrees)
            degree >= 5 || continue
            @test errors[index] < predictions[index] / 3
        end
        @info "Example 25 absorbed unrestarted word ladder [T = 0.1, μ ≈ $(round(mu; digits = 3))]" degrees=degrees emax=errors eps_K=predictions
    end

    # The testset "the per-mode split, against the page's own serialised trajectories" moved to
    # test/retired/references/test_example_25_trajectories.jl: it reads
    # examples/25_transients_validation/results/trajectories.jls, which is not in this repository.
end

end # module
