module Example24References

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const MI = MORFE.Multiindices
const WD = MORFETransientsWords.Words

# `examples/24_suspension_irregular_road_ou`, asserted.
#
# **The comparison against the NumPy oracle is not here.** It needs HDF5, and
# `test/Project.toml` deliberately carries none of the examples environment's
# dependencies — the same reason `test/examples/runtests.jl` is not included from
# `test/runtests.jl`. It lives in `test/examples/test_oracle.jl`, which runs against
# `examples/Project.toml` and reads the file through `examples/common/ReferenceIO.jl`,
# the module that exists for exactly that and until now had no consumer.
#
# What is left here is everything checkable without the file: the anchor family against
# its closed form recomputed in Julia, the absorption gauge, the Neumann-series identity,
# and the convergence of the truncation. The closed form is the same identity NumPy
# evaluates, so the two files check the same claim from two sides.

const M_S, M_U = 320.0, 40.0
const K_S, K_T = 22_000.0, 200_000.0
const C_S = 1_500.0
const KAPPA = 4.0e6
const THETA, Q_ROAD = 25.0, 0.055

const B1 = ComplexF64[1 0 0 0 0
                      0 1 0 0 0
                      0 0 M_S 0 0
                      0 0 0 M_U 0
                      0 0 0 0 1]
const A = ComplexF64[0 0 1 0 0
                     0 0 0 1 0
                     -K_S K_S -C_S C_S 0
                     K_S -(K_S+K_T) C_S -C_S K_T
                     0 0 0 0 -THETA]
const G = ComplexF64[0, 0, 0, 0, Q_ROAD]

"""
    build(; word_degree, order, gauge = :absorbed)

`gauge` makes the testset below gauge-conditional. The page selects the same choice by
flagging or leaving unflagged the pure noise-scale monomial: the absorbed gauge absorbs the response
into `W`, while the flagged gauge projects its master component into `R`.
"""
function build(; word_degree = 7, order = 3, gauge::Symbol = :absorbed)
    progressive = MultilinearMap(
        (r, a, b, c) -> begin
            rattle = (a[1] - a[2]) * (b[1] - b[2]) * (c[1] - c[2])
            r[3] -= KAPPA * rattle
            r[4] += KAPPA * rattle
        end,
        (3,); fully_asymmetric = false)
    base = NthOrderModel((-A, B1), (progressive,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(
        base, (LoadContribution(base; nonlinear_terms = (load_scale_channel(G),)),))

    # `eigen(A, B1)` — the model is `NthOrderModel((-A, B1), …)`, so `B₀ = -A` and
    # MORFE's `B₁dU = -B₀U dt` is `B₁U̇ = AU`. Calling it with `-A` flips every eigenvalue
    # and the only symptom is a master pair with a positive real part.
    values, vectors = eigen(Matrix{ComplexF64}(A), Matrix{ComplexF64}(B1))
    mechanical = findall(v -> abs(imag(v)) > 1e-8, values)
    body = mechanical[argmin(abs.(values[mechanical]))]
    partner = argmin(abs.(values .- conj(values[body])))
    Y = copy(vectors)
    Y[:, partner] .= conj(view(vectors, :, body))
    X = inv(Matrix{ComplexF64}(B1) * Y)'
    slots = [body, partner]

    mset = all_multiindices_up_to(3, order; min_degree = 1)
    resonances = resonance_set_from_complex_normal_form_style(
        mset, collect(ComplexF64, values[slots]), 1.0e-10;
        external_eigenvalues = ComplexF64[0])
    sigma_monomial = monomial_id(mset, SVector(0, 0, 1))
    apply_gauge!(resonances, sigma_monomial, gauge)
    W, R = solve_cohomological_problem(
        model, mset, SVector{2, ComplexF64}(values[slots]...),
        Y[:, slots], X[:, slots], resonances;
        max_word_degree = word_degree, show_progress = false)
    return (; model, W, R, mset, values, slots, Y, X, gauge)
end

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

@testset "Example 24 — suspension on an irregular road" begin
    fixture = build()
    words = word_set(fixture.W)
    sigma_monomial = MI.find_in_set(fixture.mset, SVector(0, 0, 1))
    anchor(word) = coefficients(fixture.W)[:, 1, sigma_monomial,
        WD.find_in_set(words, word)]

    @testset "the pencil is nonsingular and the master pair is stable" begin
        # The whole point of the finite unsprung mass: the original specification made
        # `B₁` singular, and `SolveCache` factorises it with `check = true`.
        @test abs(det(Matrix{ComplexF64}(B1))) > 1e-6
        @test rank(Matrix{ComplexF64}(B1)) == 5
        @test all(real.(fixture.values[fixture.slots]) .< 0)
        # And the road pole is faster than the master pair, so the road state is validly
        # slaved. At `θ = 6` it is not, and the reduction sits on an error floor near
        # `1e-2` that no truncation moves.
        @test THETA > maximum(abs.(fixture.values[fixture.slots]))
    end

    @testset "the master modes are conjugate and exactly biorthonormal" begin
        Y = fixture.Y[:, fixture.slots]
        X = fixture.X[:, fixture.slots]
        @test Y[:, 1] ≈ conj(Y[:, 2])
        @test X' * Matrix{ComplexF64}(B1) * Y ≈ I atol = 1e-10
    end

    @testset "the anchor family is exact, for every retained tap" begin
        operator = Matrix{ComplexF64}(B1) \ Matrix{ComplexF64}(A)
        predicted = Matrix{ComplexF64}(B1) \ G
        taps = 0
        for k in 0:5
            word = k == 0 ? Word(1) : Word(1, ntuple(_ -> 0, k)...)
            WD.find_in_set(words, word) === nothing && break
            taps = k

            # `W_{e_σ,(1,0^k)} = (B₁⁻¹A)^k B₁⁻¹G`, exactly. The same identity is checked
            # against NumPy in `test/examples/test_oracle.jl`; here it is checked against
            # the closed form recomputed in Julia, which is the half that needs no file.
            @test anchor(word) ≈ predicted rtol = 1e-9

            predicted = operator * predicted
        end
        # A word degree of 7 admits `k ≤ 3`, because `Word(1,0^k)` costs `1 + 2k`.
        @test taps == 3
    end

    # The contract that decides which word a caller reads a coefficient out of, asserted
    # here rather than trusted. `W[∅]` carries the deterministic *map* and `R[Word(0)]`
    # carries the deterministic *flow*; `R[∅]` is structurally zero. The failure this
    # catches has no symptom — reading `R` at the empty word returns an exact zero with no
    # error and no warning, so a quantity built from it is silently identically zero, which
    # is how a backbone curve came out flat on the page that owns this fixture.
    @testset "the empty word carries the map, not the flow" begin
        empty_word = WD.find_in_set(words, WD.empty_word())
        drift_word = WD.find_in_set(words, Word(0))
        @test all(iszero, coefficients(fixture.R)[:, :, empty_word])
        # And the drift word is not merely non-zero: its linear coefficient on the body row
        # is the body eigenvalue, which is what makes it the flow rather than some other
        # live slot.
        linear = monomial_id(fixture.mset, SVector(1, 0, 0))
        @test coefficients(fixture.R)[1, linear, drift_word] ≈
              fixture.values[fixture.slots[1]] atol = 1e-10
        # The map is at the empty word and is not zero there, which is the other half.
        @test !all(iszero, coefficients(fixture.W)[:, :, :, empty_word])
    end

    @testset "under :absorbed the absorption gauge holds — R carries no forcing" begin
        # The additive field attaches to `e_σ`. Under the absorbed gauge that monomial is left
        # unflagged, so the response is absorbed into W and R carries no forcing.
        @test all(iszero,
            coefficients(fixture.R)[:, :, WD.find_in_set(words, Word(1))])
    end

    @testset "under :projected it does not, and the anchor family survives" begin
        # The gauge-conditional half. the flagged gauge is the choice this page needs for a
        # restartable reduced-order model.
        reduced = build(; gauge = :projected)
        reduced_words = word_set(reduced.W)
        noise_word = WD.find_in_set(reduced_words, Word(1))
        sigma_id = MI.find_in_set(reduced.mset, SVector(0, 0, 1))

        Y = reduced.Y[:, reduced.slots]
        X = reduced.X[:, reduced.slots]
        expected = (X' * Matrix{ComplexF64}(B1) * Y) \ (X' * G)
        @test coefficients(reduced.R)[1:2, sigma_id, noise_word] ≈ expected atol = 1e-12
        @test maximum(abs, expected) > 1e-6

        # **The anchor family is what this page is for, and the gauge must not break it.**
        # `W_{e_σ,(1,0^k)} = (B₁⁻¹A)^k B₁⁻¹G` holds under the absorbed gauge; under the flagged gauge the
        # `k = 0` member loses the master projection to `R` and every deeper tap is then
        # the transported remainder rather than the transported whole. So the identity is
        # re-derived from the moved anchor rather than asserted unchanged -- which is the
        # difference between a gauge and a defect.
        operator = Matrix{ComplexF64}(B1) \ Matrix{ComplexF64}(A)
        reduced_anchor(word) = coefficients(reduced.W)[:, 1, sigma_id,
            WD.find_in_set(reduced_words, word)]
        predicted = reduced_anchor(Word(1))
        @test predicted ≈ (Matrix{ComplexF64}(B1) \ G) - Y * expected rtol = 1e-9
        for k in 1:3
            predicted = operator * predicted
            @test reduced_anchor(Word(1, ntuple(_ -> 0, k)...)) ≈ predicted rtol = 1e-9
        end
    end

    @testset "the truncation is the resolvent's Neumann series" begin
        # `(iωB₁ - A)⁻¹G = Σ_k W_{e_σ,(1,0^k)} / (iω)^{k+1}`, so the retained taps *are* the
        # truncated expansion — and it converges above `ρ(B₁⁻¹A)` and diverges below.
        # That is the whole content of the page's PSD figure, stated as an identity.
        rho = maximum(abs, eigvals(
            Matrix{ComplexF64}(B1) \ Matrix{ComplexF64}(A)))
        @test 70 < rho < 80

        anchors = [anchor(k == 0 ? Word(1) : Word(1, ntuple(_ -> 0, k)...))
                   for k in 0:3]
        truncated(w) = sum(anchors[k + 1] / (im * w)^(k + 1) for k in 0:3)
        exact(w) = (im * w * Matrix{ComplexF64}(B1) - Matrix{ComplexF64}(A)) \ G

        for w in (5 * rho, 10 * rho, 50 * rho)
            @test truncated(w) ≈ exact(w) rtol = 0.05
        end
        # And below the convergence frequency it genuinely fails, which is what makes the
        # page's acceptance band a claim rather than a formality.
        @test !isapprox(truncated(rho / 5), exact(rho / 5); rtol = 0.2)
    end

    @testset "the reduced model tracks the full order, and the degree is what binds" begin
        n_steps, dt = 2000, 2.5e-6
        increments = zeros(Float64, 2, n_steps)
        increments[1, :] .= dt
        stream = MersenneTwister(20250816)
        for step in 1:n_steps
            increments[2, step] = sqrt(dt) * randn(stream)
        end
        y0 = ComplexF64[0.004, 0.004, 1.0]

        function error_at(degree)
            solved = build(; word_degree = degree)
            cache = IntegrationCache(solved.W, solved.R)
            trajectory, signatures = integrate_reduced(
                solved.R, y0, increments, cache)
            states = reconstruct_trajectory(
                solved.W, trajectory, signatures, cache)
            reference = integrate_full_order(
                solved.model, states[:, 1, 1], increments;
                external_state = ComplexF64[1])
            return maximum(abs, reference - states[:, 1, :]) /
                   maximum(abs, reference)
        end

        errors = [error_at(d) for d in (3, 5, 7)]
        # Each extra tap multiplies the error by roughly `‖B₁⁻¹A‖T/k`, which is what a
        # convergent Neumann series does. What is asserted is the *shape* of that — the
        # ordering and the per-step gain — rather than the digits: this file draws its own
        # realisation from `MersenneTwister`, and the page draws a different one from
        # `StableRNG`, so the absolute error is not shared between them. The page's value
        # at degree 7 is `2.5e-4`; this realisation gives `4.4e-3`, and both are the same
        # claim about convergence.
        @test issorted(errors; rev = true)
        @test errors[1] > 20 * errors[3]
        @test errors[3] < 1e-2
    end
end

end # module
