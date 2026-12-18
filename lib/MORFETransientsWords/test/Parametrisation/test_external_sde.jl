module StochasticExternalSDETests

# =============================================================================
# Stochastic external systems: dtheta = g(theta) dt + Q sigma o dB
# =============================================================================
#
# The landing gate for the external-SDE API is an equivalence test, and this file is
# it (project rule 6: a change of representation is justified by a passing equivalence
# test, not by an argument).
#
# **What is compared, and why it is the right pair.** Example 24 carries a coloured road
# by *state augmentation*: the Ornstein-Uhlenbeck coordinate `r` is a fifth row of the
# full-order model. The external-SDE API carries the same road as an *external*
# coordinate on a four-state mechanical model. The two constructions share coefficient
# slots only when they share coordinates, and that happens on exactly one of example 24's
# master sets -- `[body, partner, road]`, the three-mode set the page names in its
# residue screening -- with the noise-scale monomial projected on the road row. Then
#
#   augmented master coordinate z_road   <->   external coordinate theta
#   solved      R[road, e_sigma, (1)]    <->   prescribed  R[theta, e_sigma, (1)] = Q
#
# and every mechanical row of `W`, every master row of `R` and the scale row line up
# one-to-one. That equality is asserted below **exactly**, with `==` on every shared
# slot and no tolerance anywhere.
#
# **The body-pair master set of example 24 as shipped is deliberately not compared for
# equality, because the two constructions there are not the same object.** With the
# road slaved, its response is developed as a truncated word series -- example 24's own
# "anchor family" `W_{e_sigma,(1,0^k)} = (B1^-1 A)^k B1^-1 G`, section 3, which the page
# describes as the truncated resolvent. With the road external, `theta` is a coordinate
# and its response is the resolvent itself, resolved exactly at the empty word. The two
# agree only in the limit of infinite word degree. The structural identity that says so
# is asserted instead, at the first slot where the two part company.
#
# The rest of the file is the API's own contract: the frozen-scale validation, the
# `Q = 0` case reproducing today's construction to the bit, the level-1 support of `R`'s
# external rows, and both evaluators plus the residual sampler running on a model built
# through the new API.

using LinearAlgebra
using Test
using Random: MersenneTwister
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# -----------------------------------------------------------------------------
# The quarter car of example 24, in both roads.
#
# Duplicated from the page rather than shared with it, which is the house rule for a
# reference fixture: a test that builds its model by calling the page's own code cannot
# fail when the page's model is wrong.
# -----------------------------------------------------------------------------

const M_S, K_S, C_S, KAPPA = 320.0, 22_000.0, 1_500.0, 4.0e6
const K_T, M_U, THETA, Q_WEAK = 200_000.0, 40.0, 25.0, 0.055
# Order and word degree of the equivalence solve. Both constructions are solved twice
# over at every gate run, so this is the one place the cost is set; the log records the
# same comparison at `word_degree = 5`, where it also holds exactly.
const ORDER, WORD_DEGREE = 3, 3

# The progressive suspension spring, cubic in the rattle space. It reads state entries
# 1 and 2 and writes 3 and 4, so the *same* term is valid on the five-state augmented
# model and on the four-state mechanical one -- which is part of why the equivalence is
# meaningful rather than an artefact of two different nonlinearities.
function progressive()
    MORFE.MultilinearMap(
        (r, a, b, c) -> begin
            rattle = (a[1] - a[2]) * (b[1] - b[2]) * (c[1] - c[2])
            r[3] -= KAPPA * rattle
            r[4] += KAPPA * rattle
        end, (3,); fully_asymmetric = false)
end

# The four mechanical states, and the tyre column that couples the road into them.
const B_MECH = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 M_S 0; 0 0 0 M_U]
const A_MECH = ComplexF64[0 0 1 0
                          0 0 0 1
                          -K_S K_S -C_S C_S
                          K_S -(K_S + K_T) C_S -C_S]
const TYRE = ComplexF64[0, 0, 0, K_T]

# The same system with the road as a fifth state: example 24's model exactly.
const B_AUG = ComplexF64[1 0 0 0 0; 0 1 0 0 0; 0 0 M_S 0 0; 0 0 0 M_U 0; 0 0 0 0 1]
const A_AUG = ComplexF64[0 0 1 0 0
                         0 0 0 1 0
                         -K_S K_S -C_S C_S 0
                         K_S -(K_S + K_T) C_S -C_S K_T
                         0 0 0 0 -THETA]

"""
Example 24's construction: the road is a state, the noise is additive on its row, and the
amplitude rides on the frozen noise-scale coordinate.
"""
function augmented_model()
    base = NthOrderModel((-A_AUG, B_AUG), (progressive(),), LOAD_SCALE_SYSTEM)
    return StochasticFullOrderModel(base,
        (LoadContribution(base;
            nonlinear_terms = (load_scale_channel(ComplexF64[0, 0, 0, 0, 1]),)),))
end

"""
The same road through the external-SDE API: four mechanical states, `theta` external
with `dtheta = -THETA*theta dt + sigma o dB`, and no diffusion field on the structure
at all -- the case that cannot be written as an extra first-order row of a second-order
model, which is what the API is for.
"""
function external_model()
    system = external_sde((-THETA,), reshape(ComplexF64[1], 1, 1))
    tyre = MORFE.MultilinearMap((res, r) -> (res .+= TYRE .* r[1]; res), (0,), 1)
    base = NthOrderModel(
        (-A_MECH, B_MECH), (progressive(), tyre), external_drift(system))
    return StochasticFullOrderModel(base, (); external_diffusion = system), system
end

"""
The mechanical spectrum, with the body pair forced to be exact conjugates.

Both constructions take their master pair from **this** decomposition -- the four-state
one. That is not a convenience: the augmented pencil is block upper triangular, so its
mechanical eigenvectors have an exactly zero road entry and mechanical part equal to
these, and padding with that zero is exact rather than approximate.
"""
function mechanical_spectrum()
    values, vectors = eigen(A_MECH, B_MECH)
    oscillatory = findall(v -> abs(imag(v)) > 1e-8, values)
    body = oscillatory[argmin(abs.(values[oscillatory]))]
    partner = argmin(abs.(values .- conj(values[body])))
    modes = copy(vectors)
    modes[:, partner] .= conj(view(vectors, :, body))
    return (; values, modes, left = inv(B_MECH * modes)', body, partner)
end

# The road eigenvector of the augmented pencil, **constructed** rather than
# eigen-solved: row 5 of `A_AUG` is decoupled, so the eigenvector at `-THETA` has road
# entry free and mechanical part solving `(A_MECH + THETA*B_MECH) phi = -TYRE`. Fixing
# the road entry to exactly one makes `z_road` the road displacement itself, which is
# the coordinate `theta` is in the external construction.
#
# Taking it from `eigen` on the 5x5 pencil instead gives the same vector to about 1e-16
# relative, and the equivalence below then holds to round-off rather than exactly. The
# log records that variant and its number; this file asserts the exact one, because the
# thing being tested is whether the two *representations* agree, not what an
# eigensolver's last bit is.
road_mode() = ComplexF64[((A_MECH + THETA * B_MECH) \ (-TYRE))..., 1]

"""
    augmented_solution(; order, word_degree) -> (W, R, mset)

Example 24's model solved with the **three-mode** master set `[body, partner, road]` and
the noise-scale monomial projected on the road row. `NVAR = 4` as `(z1, z2, z_road,
sigma)`.

Projecting `e_sigma` on the road row is not a free choice made to help the comparison:
it is what makes the augmented road *restartable*, and it is the only gauge under which
the augmented construction has a reduced coefficient at the one-letter word at all --
which is the coefficient the external construction prescribes.
"""
function augmented_solution(; order = ORDER, word_degree = WORD_DEGREE)
    spectrum = mechanical_spectrum()
    slots = [spectrum.body, spectrum.partner]
    modes = hcat(vcat(spectrum.modes[:, slots], zeros(ComplexF64, 1, 2)), road_mode())
    left = inv(B_AUG * hcat(
        vcat(spectrum.modes, zeros(ComplexF64, 1, 4)), road_mode()))'
    eigenvalues = ComplexF64[spectrum.values[slots]..., -THETA]
    mset = MI.all_multiindices_up_to(4, order; min_degree = 1)
    resonances = resonance_set_from_complex_normal_form_style(
        mset, eigenvalues, 1e-10; external_eigenvalues = ComplexF64[0])
    resonances.inner_resonances[3, monomial_id(mset, SVector(0, 0, 0, 1))] = true
    W, R = solve_cohomological_problem(
        augmented_model(), mset, eigenvalues, modes,
        left[:, [slots..., 5]], resonances;
        max_word_degree = word_degree, show_progress = false)
    return (; W, R, mset)
end

"""
    external_solution(; order, word_degree) -> (W, R, mset, model, system)

The same road through the external-SDE API, with the body pair as the only masters.
`NVAR = 4` as `(z1, z2, theta, sigma)` -- the same four coordinates in the same order.
"""
function external_solution(; order = ORDER, word_degree = WORD_DEGREE)
    spectrum = mechanical_spectrum()
    slots = [spectrum.body, spectrum.partner]
    eigenvalues = ComplexF64[spectrum.values[slots]...]
    model, system = external_model()
    mset = MI.all_multiindices_up_to(4, order; min_degree = 1)
    resonances = resonance_set_from_complex_normal_form_style(
        mset, eigenvalues, 1e-10;
        external_eigenvalues = ComplexF64[-THETA, 0])
    W, R = solve_cohomological_problem(
        model, mset, eigenvalues, spectrum.modes[:, slots],
        spectrum.left[:, slots], resonances;
        max_word_degree = word_degree, show_progress = false)
    return (; W, R, mset, model, system)
end

# -------------------------------------------------------------------------
# A second, small model built entirely through the new API: a 2-DOF-free
# oscillator whose stiffness is modulated by an Ornstein-Uhlenbeck coordinate.
# It is the cheapest fixture on which the external rows of `R` are not trivially
# empty, so it carries the support statement and both evaluators.
# -------------------------------------------------------------------------
const OU_ZETA, OU_OMEGA, OU_KAPPA, OU_Q = 0.05, 2.0, 3.0, 0.7

function stiffness_ou_solution(; order = 3, word_degree = 3)
    A = ComplexF64[0 1; -OU_OMEGA^2 -2OU_ZETA*OU_OMEGA]
    B = Matrix{ComplexF64}(I, 2, 2)
    system = external_sde((-OU_KAPPA,), reshape(ComplexF64[OU_Q], 1, 1))
    # A genuinely multiplicative coupling: the external coordinate modulates the
    # stiffness, so the reduced dynamics acquires noise words of its own and the
    # support statement below is not true merely by the external rows being empty.
    coupling = MORFE.MultilinearMap(
        (res, a, r) -> (res[2] -= OU_OMEGA^2 * a[1] * r[1]; res),
        (1,), 1; fully_asymmetric = false)
    base = NthOrderModel((-A, B), (coupling,), external_drift(system))
    model = StochasticFullOrderModel(base, (); external_diffusion = system)
    values, vectors = eigen(A, B)
    mset = MI.all_multiindices_up_to(4, order; min_degree = 1)
    resonances = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[values...], 1e-10;
        external_eigenvalues = ComplexF64[-OU_KAPPA, 0])
    W, R = solve_cohomological_problem(
        model, mset, ComplexF64[values...], vectors, inv(B * vectors)',
        resonances; max_word_degree = word_degree, show_progress = false)
    return (; model, W, R, mset, system)
end

@testset "Stochastic external systems" begin
    @testset "the frozen scale coordinate is enforced, not assumed" begin
        # `Q` is constant and a constant has no monomial: the whole point of the scale
        # coordinate is to give it one. A scale coordinate that moved would make the
        # seeded coefficient time-dependent, and the seeding writes it once -- so every
        # way of describing a moving scale is refused at construction.
        @test_throws DimensionMismatch StochasticExternalSystem(
            ExternalSystem((-1.0 + 0im, 0.0 + 0im)), reshape(ComplexF64[1], 1, 1))
        @test_throws ArgumentError StochasticExternalSystem(
            ExternalSystem((-1.0 + 0im, -2.0 + 0im)), ComplexF64[1; 0;;])
        @test_throws ArgumentError StochasticExternalSystem(
            ExternalSystem((-1.0 + 0im, 0.0 + 0im)), ComplexF64[1; 1;;])
        @test_throws ArgumentError StochasticExternalSystem(
            ExternalSystem((-1.0 + 0im, 0.0 + 0im)), ComplexF64[1; 0;;];
            scale_coordinate = 3)

        system = external_sde((-THETA,), reshape(ComplexF64[1], 1, 1))
        # The scale coordinate is appended, so the external system is one larger than
        # the number of driven coordinates -- the design decision the docstring records.
        @test external_system_size(system) == 2
        @test load_scale_coordinate(system) == 2
        @test external_diffusion(system) == ComplexF64[1; 0;;]
        @test external_drift(system).eigenvalues == [-THETA + 0im, 0 + 0im]

        # A base without an external system has nowhere to put the external SDE.
        plain = NthOrderModel((-A_MECH, B_MECH))
        @test_throws ArgumentError StochasticFullOrderModel(
            plain, (LoadContribution(plain),);
            external_diffusion = reshape(ComplexF64[1], 1, 1))
    end

    @testset "channels are the union of the two sides" begin
        model, system = external_model()
        # No `LoadContribution` was given at all: the letter exists because the
        # external SDE diffuses on it, and `load_contribution` must still be total.
        @test load_count(model) == 1
        @test load_contribution(model, 1) isa LoadContribution
        @test external_diffusion(model) === system
        @test external_system_size(model) == 2
    end

    @testset "the OU road: equivalence with example 24's state augmentation" begin
        augmented = augmented_solution()
        external = external_solution()
        @test augmented.mset == external.mset
        words = word_set(external.W.poly)
        @test words == word_set(augmented.W.poly)

        # The slot map. Both pairs have `NVAR = 4` over the same coordinates in the
        # same order, so the monomial axis is the identity. The rows are:
        #   W    1:4  the four mechanical states  (the augmented model's fifth row is
        #             the road, which the external model represents as a coordinate
        #             rather than a state, so it is not a shared slot)
        #   R    1:2  the master pair, 3 the road/theta row, 4 the scale row
        n_shared = 0
        n_identical = 0
        n_nonzero = 0
        mismatch = nothing
        # `wid` and `mid` rather than `word_id` and `monomial_id`: those two names are
        # `TestPreamble.jl`'s asserting set lookups, and a loop variable would shadow
        # them for the rest of the testset.
        for wid in eachindex(words), mid in eachindex(external.mset.exponents)

            for row in 1:4
                a = coefficients(augmented.W)[row, 1, mid, wid]
                b = coefficients(external.W)[row, 1, mid, wid]
                n_shared += 1
                a === b && (n_identical += 1)
                iszero(a) || (n_nonzero += 1)
                a == b ||
                    mismatch === nothing &&
                    (mismatch = (:W, words[wid], external.mset[mid], row, a, b))
            end
            for row in 1:4
                a = coefficients(augmented.R)[row, mid, wid]
                b = coefficients(external.R)[row, mid, wid]
                n_shared += 1
                a === b && (n_identical += 1)
                iszero(a) || (n_nonzero += 1)
                a == b ||
                    mismatch === nothing &&
                    (mismatch = (:R, words[wid], external.mset[mid], row, a, b))
            end
        end
        # Reported rather than only asserted: the counts are the gate's own numbers,
        # and the first differing slot is what the landing rule asks for when this
        # fails. Both cost one line.
        println("\n  the OU road, augmented against external:  ", n_shared,
            " shared slots, ", n_shared - n_identical,
            " differing only in the sign of a zero, ", n_nonzero, " nonzero")
        mismatch === nothing ||
            @info "first differing slot" mismatch
        @test mismatch === nothing
        # Not vacuous: the comparison has to have compared something. Both counts are
        # exact and would move if either construction changed shape.
        @test n_shared > 1000
        @test n_nonzero > 100
        # `===` is stricter than `==` on `Complex`: it separates `-0.0` from `0.0`. A
        # handful of shared slots carry a signed zero on one side and not the other,
        # which is not a value difference -- `==` above is the equality that matters --
        # but the count is pinned so that a real regression cannot hide behind it.
        # Pinned at 32: macOS counts 17 such slots, Windows 3; the
        # values are equal under `==` on both.
        @test n_identical >= n_shared - 32

        # The road coordinate is the same coordinate in both, and this is the slot that
        # says so: the augmented solve *computes* the reduced coefficient at the
        # one-letter word by projecting the additive force on the road master row, and
        # the external solve *prescribes* it as `Q`. They are the same number.
        sigma_id = monomial_id(external.mset, SVector(0, 0, 0, 1))
        one_letter = word_id(words, Word(1))
        @test coefficients(external.R)[3, sigma_id, one_letter] == 1
        @test coefficients(augmented.R)[3, sigma_id, one_letter] ==
              coefficients(external.R)[3, sigma_id, one_letter]

        # And the drift row: the augmented road eigenvalue against the external one.
        drift = word_id(words, Word(0))
        road_id = monomial_id(external.mset, SVector(0, 0, 1, 0))
        @test coefficients(external.R)[3, road_id, drift] == -THETA
        @test coefficients(augmented.R)[3, road_id, drift] == -THETA
    end

    @testset "why the body-pair master set is a different object" begin
        # Example 24 as shipped slaves the road, and the two constructions then do not
        # share a manifold -- so this testset asserts the *structural* reason rather
        # than an equality that cannot hold. Both identities are exact.
        external = external_solution()
        words = word_set(external.W.poly)
        sigma_id = monomial_id(external.mset, SVector(0, 0, 0, 1))
        theta_id = monomial_id(external.mset, SVector(0, 0, 1, 0))
        one_letter = word_id(words, Word(1))
        empty = word_id(words, empty_word())

        # With `theta` external and no diffusion field on the structure, the only thing
        # that reaches the scale monomial at the one-letter word is the transport of the
        # prescribed row through the manifold's own theta-dependence:
        #     W_{e_sigma,(1)} = -Q * W_{e_theta, empty}.
        # That is the resolvent response, resolved exactly at the empty word.
        Q = external_diffusion(external.system)[1, 1]
        @test coefficients(external.W)[1:4, 1, sigma_id, one_letter] ≈
              -Q .* coefficients(external.W)[1:4, 1, theta_id, empty] rtol=1e-12
        @test !iszero(coefficients(external.W)[1, 1, sigma_id, one_letter])

        # The augmented construction has nothing there at all: its additive force lives
        # on the road row, so `W_{e_sigma,(1)} = B^-1 G` has zero mechanical part, and
        # the road's response only appears one drift letter later -- the first tap of
        # example 24's anchor family, i.e. the truncated resolvent. This is the first slot
        # at which the two constructions part company, and it is not a tolerance.
        body = mechanical_spectrum()
        slots = [body.body, body.partner]
        mset3 = MI.all_multiindices_up_to(3, ORDER; min_degree = 1)
        eigenvalues = ComplexF64[body.values[slots]...]
        resonances = resonance_set_from_complex_normal_form_style(
            mset3, eigenvalues, 1e-10; external_eigenvalues = ComplexF64[0])
        modes = vcat(body.modes[:, slots], zeros(ComplexF64, 1, 2))
        left = inv(B_AUG * hcat(
            vcat(body.modes, zeros(ComplexF64, 1, 4)), road_mode()))'
        Wa, _ = solve_cohomological_problem(
            augmented_model(), mset3, eigenvalues, modes,
            left[:, slots], resonances;
            max_word_degree = WORD_DEGREE, show_progress = false)
        sigma3 = monomial_id(mset3, SVector(0, 0, 1))
        shipped = word_id(word_set(Wa.poly), Word(1))
        @test all(iszero, coefficients(Wa)[1:4, 1, sigma3, shipped])
    end

    @testset "Q = 0 is today's construction, to the bit" begin
        # The regression half of rule 6. Every page in the tree carries additive noise
        # through `LOAD_SCALE_SYSTEM`, which is this type's `Q = 0` case, and a model
        # built without `external_diffusion` must take the code path it took before the
        # keyword existed. `===` on every coefficient, not a tolerance.
        function scalar_additive(; external)
            lambda, sigma = -0.5, 0.3
            B0 = fill(ComplexF64(0.5), 1, 1)
            B1 = Matrix{ComplexF64}(reshape([1.0], 1, 1))
            base = linear_model((B0, B1), LOAD_SCALE_SYSTEM)
            noise = LoadContribution(base;
                nonlinear_terms = (load_scale_channel(ComplexF64[sigma]),))
            model = external ?
                    StochasticFullOrderModel(base, (noise,);
                external_diffusion = zeros(ComplexF64, 1, 1)) :
                    StochasticFullOrderModel(base, (noise,))
            mset = MI.all_multiindices_up_to(2, 3; min_degree = 1)
            resonances = resonance_set_from_complex_normal_form_style(
                mset, ComplexF64[lambda], 1e-12; external_eigenvalues = ComplexF64[0])
            return solve_cohomological_problem(
                model, mset, SVector{1, ComplexF64}(lambda),
                reshape(ComplexF64[1], 1, 1), reshape(ComplexF64[1], 1, 1),
                resonances; max_word_degree = 6, show_progress = false)
        end
        W_today, R_today = scalar_additive(; external = false)
        W_zero, R_zero = scalar_additive(; external = true)
        @test all(coefficients(W_today) .=== coefficients(W_zero))
        @test all(coefficients(R_today) .=== coefficients(R_zero))
        # Not vacuous, and specifically not vacuous *where it matters*: the additive
        # channel has to have written coefficients at the one-letter noise word, which
        # is exactly the slot the external seeding would write into if `Q` were not
        # zero. A comparison over an all-zero array would pass whatever the seeding did.
        words = word_set(W_today.poly)
        @test any(!iszero,
            coefficients(W_today)[:, :, :, word_id(words, Word(1))])
        @test count(!iszero, coefficients(W_today)) >= 4
    end

    @testset "R's external rows are supported at one-letter words only" begin
        # The test the walkthrough asks for (`sec:externalsde`): an additive external
        # noise carrying its own frozen scale is solved, and the external rows of `R`
        # come out at one-letter words and nowhere else -- which is what keeps
        # the resummed evaluators' transport of the external rows exact.
        #
        # The solve borders at every word, so the *master* rows reach level two and above by
        # design on this multiplicative coupling; the external rows are *prescribed*, not
        # solved, so no border rule can move them, and this is where that is checked rather
        # than assumed.
        solution = stiffness_ou_solution()
        R = solution.R
        words = word_set(R.poly)
        support = Tuple{Word, Any, Int}[]
        for w in eachindex(words), (m, exponent) in enumerate(solution.mset), row in 3:4
            iszero(coefficients(R)[row, m, w]) && continue
            push!(support, (words[w], exponent, row))
        end
        # Printed, as the walkthrough asks: the support is the statement.
        println("\n  R's external rows are supported at:")
        for (w, exponent, row) in support
            println("    row ", row, "  ", w, "  ", exponent, "  -> ",
                coefficients(R)[row, monomial_id(solution.mset, SVector(exponent...)),
                    word_id(words, w)])
        end
        @test !isempty(support)
        @test all(entry -> level(entry[1]) == 1, support)
        @test reduced_word_support(R).level >= 2                    # the master rows are deep
        # The reduced propagator reaches a trajectory on the deep pair (test A2).
        increments = zeros(ComplexF64, 2, 50)
        increments[1, :] .= 1.0e-3
        increments[2, :] .= 1.0e-2
        @test integrate_reduced_trajectory(
            R, ComplexF64[0.01, 0.01, 0.0, 1.0], increments,
            IntegrationCache(ComplexF64, solution.W, R)) isa Matrix

        # And the seeded coefficient is `Q` itself, at the scale monomial: the design
        # decision of `StochasticExternalSystem`, read back off a solved pair.
        sigma_id = monomial_id(solution.mset, SVector(0, 0, 0, 1))
        @test coefficients(R)[3, sigma_id, word_id(words, Word(1))] == OU_Q
        @test iszero(coefficients(R)[4, sigma_id, word_id(words, Word(1))])
    end

    @testset "both evaluators and the residual sampler run on the new API" begin
        # The gate's third clause. A representation that solved but could not be
        # evaluated would be useless, and the two evaluators fail in different ways:
        # the contraction one carries the signature history, the resummed one integrates
        # the word axis away -- so only the second can notice a transport table that
        # never learned to read the external rows at their one-letter words.
        #
        # The resummed evaluator reads the level-1 words of `R`; the deep words are the
        # contraction evaluator's.
        solution = stiffness_ou_solution()
        W, R = solution.W, solution.R
        # **Fifty steps, and the horizon is the point.** The two evaluators are the same
        # object computed two ways and they agree *to the word truncation*, so the
        # comparison only says something about the implementations while the iterated
        # integrals are small. Measured on this fixture:
        # the relative gap is 2.3e-4 at `T = 0.05` and 7.8e-2 at `T = 0.4` for
        # `word_degree = 3`, and falls to 9.3e-6 at `T = 0.05` for `word_degree = 5`.
        # Falling with the truncation at fixed horizon is what says the gap is the
        # truncation and not a defect; a longer window here would be asserting the
        # truncation error and calling it agreement.
        increments = zeros(Float64, 2, 50)
        increments[1, :] .= 1.0e-3
        increments[2, :] .= sqrt(1.0e-3) .* randn(MersenneTwister(20260828), 50)
        y0 = ComplexF64[0.02, 0.02, 0.05, 1.0]

        cache = IntegrationCache(ComplexF64, W, R)
        trajectory, signatures = integrate_reduced(R, y0, increments, cache)
        states = reconstruct_trajectory(W, trajectory, signatures, cache)
        @test size(states) == (2, 1, 51)
        @test all(isfinite, states)
        # The external coordinate is now a *stochastic* reduced coordinate: it has to
        # have moved, and the frozen scale beside it has to have not.
        @test maximum(abs, trajectory[3, :] .- trajectory[3, 1]) > 0
        @test all(==(ComplexF64(1)), trajectory[4, :])

        operators = CoefficientOperators(solution.model, W, R)
        propagation = CoefficientPropagationCache(operators, W)
        history = propagate_coefficients(
            operators, initial_coefficients(W), increments, propagation; level = 8)
        resummed = reconstruct_from_coefficients(
            operators, history, trajectory, propagation)
        @test size(resummed) == size(states)
        @test maximum(abs, resummed .- states) / maximum(abs, states) < 1.0e-3

        # The residual sampler: solver-independent -- it evaluates the invariance
        # identity at sampled `(z, J)` rather than replaying the solve -- and so the one
        # thing that would notice a seeded coefficient the equation does not satisfy.
        norms = stochastic_invariance_error_norms(
            solution.model, W, R;
            amplitude = 1.0e-2, path_amplitude = 1.0e-2, n_samples = 16,
            rng = MersenneTwister(20260828))
        @test isfinite(norms.relative)
        @test norms.relative < 1.0e-2
    end

    # One frozen scale per driven row. The blade's defect in miniature — an OU
    # stiffness parameter θ AND an additive gust on the frozen σ — with θ's diffusion
    # seeded at its own σ_θ, so a σ-scan at fixed θ leaves the θ channel unchanged.
    @testset "separate_scales: a σ-scan at fixed θ leaves the θ channel unchanged" begin
        A = ComplexF64[0 1; -OU_OMEGA^2 -2OU_ZETA*OU_OMEGA]
        B = Matrix{ComplexF64}(I, 2, 2)
        G = ComplexF64[0, 1]
        function build(; separate)
            system = external_sde((-OU_KAPPA,), reshape(ComplexF64[OU_Q], 1, 1);
                separate_scales = separate)
            n_ext = external_system_size(system)
            coupling = MORFE.MultilinearMap(
                (res, a, r) -> (res[2] -= OU_OMEGA^2 * a[1] * r[1]; res),
                (1,), 1; fully_asymmetric = false)
            base = NthOrderModel((-A, B), (coupling,), external_drift(system))
            gust = LoadContribution(base;
                nonlinear_terms = (load_scale_channel(G; coordinate = n_ext),))
            model = StochasticFullOrderModel(base, (gust,); external_diffusion = system)
            values, vectors = eigen(A, B)
            nvar = 2 + n_ext
            mset = MI.all_multiindices_up_to(nvar, 3; min_degree = 1)
            resonances = resonance_set_from_complex_normal_form_style(
                mset, ComplexF64[values...], 1e-10;
                external_eigenvalues = ComplexF64[-OU_KAPPA, zeros(n_ext - 1)...])
            W, R = solve_cohomological_problem(
                model, mset, ComplexF64[values...], vectors, inv(B * vectors)',
                resonances; max_word_degree = 3, show_progress = false)
            return (; model, system, W, R, mset, n_ext)
        end
        tied = build(; separate = false)      # (θ, σ): θ's diffusion rides σ
        own = build(; separate = true)        # (θ, σ_θ, σ): θ's diffusion rides σ_θ
        @test external_system_size(own.system) == 3
        @test load_scale_coordinate(own.system) == 3
        @test row_scale_coordinates(own.system) == [2, 0, 0]
        @test row_scale_coordinates(tied.system) == [2, 0]
        # The seeding: θ's row of R at the one-letter word of ITS letter sits at e_{σ_θ}
        # and nowhere else.
        theta_row = 2 + 1
        letter = Int(WD.child_id(word_set(own.W), WD.EMPTY_WORD_ID, 1))
        e_sigma_theta = monomial_id(own.mset, SVector(0, 0, 0, 1, 0))
        e_sigma = monomial_id(own.mset, SVector(0, 0, 0, 0, 1))
        @test coefficients(own.R)[theta_row, e_sigma_theta, letter] == ComplexF64(OU_Q)
        @test coefficients(own.R)[theta_row, e_sigma, letter] == 0
        @test coefficients(tied.R)[theta_row, monomial_id(tied.mset, SVector(0, 0, 0, 1)), letter] ==
              ComplexF64(OU_Q)
        # The σ-scan on the reduced model: same increments, σ and 2σ.
        # One Brownian letter: θ's diffusion and the gust share channel 1 (the union of
        # the two sides), so the increment carries `dt` and one `dB`.
        @test load_count(own.model) == 1
        increments = zeros(Float64, 2, 80)
        increments[1, :] .= 1.0e-3
        increments[2, :] .= sqrt(1.0e-3) .* randn(MersenneTwister(2026), 80)
        function theta_series(sol, y0)
            cache = IntegrationCache(ComplexF64, sol.W, sol.R)
            trajectory, signatures = integrate_reduced(sol.R, y0, increments, cache)
            states = reconstruct_trajectory(sol.W, trajectory, signatures, cache)
            return real.(trajectory[theta_row, :]), states
        end
        θ_own_1, states_own_1 = theta_series(own, ComplexF64[0.02, 0.02, 0.05, 1.0, 0.3])
        θ_own_2, states_own_2 = theta_series(own, ComplexF64[0.02, 0.02, 0.05, 1.0, 0.6])
        @test θ_own_1 == θ_own_2                       # θ untouched by σ, to the bit
        # The structure did move with σ (the gust's response, in W under this gauge).
        @test maximum(abs, states_own_1 .- states_own_2) > 0
        θ_tied_1, _ = theta_series(tied, ComplexF64[0.02, 0.02, 0.05, 0.3])
        θ_tied_2, _ = theta_series(tied, ComplexF64[0.02, 0.02, 0.05, 0.6])
        @test θ_tied_1 != θ_tied_2                     # the old layout: θ's noise rides σ
        # And the reference side integrates the same equation: `external_ou_step!` on the
        # system scales row by row, so θ is the same at σ = 0.3 and 0.6.
        function reference_theta(system, external0)
            current = collect(ComplexF64, external0)
            next = similar(current)
            mid = similar(current)
            series = ComplexF64[current[1]]
            for k in axes(increments, 2)
                external_ou_step!(
                    next, mid, current, system, view(increments, :, k), 1.0e-3)
                current .= next
                push!(series, current[1])
            end
            return series
        end
        # The model's own (channel-padded) system, which is what the reference integrates;
        # the padding keeps the per-row scales.
        own_padded = external_diffusion(own.model)
        tied_padded = external_diffusion(tied.model)
        @test row_scale_coordinates(own_padded) == [2, 0, 0]
        @test reference_theta(own_padded, [0.05, 1.0, 0.3]) ==
              reference_theta(own_padded, [0.05, 1.0, 0.6])
        @test reference_theta(tied_padded, [0.05, 0.3]) !=
              reference_theta(tied_padded, [0.05, 0.6])
        @test row_scale_factors(own.system, [0.05, 1.0, 0.3]) == [1.0, 1.0, 1.0]
        @test row_scale_factors(tied.system, [0.05, 0.3]) == [0.3, 1.0]
        # The layout's validation: a driven row must name a frozen scale, never itself.
        drift = external_drift(own.system)
        Q = external_diffusion(own.system)
        @test_throws ArgumentError StochasticExternalSystem(drift, Q; scale_coordinate = 3,
            row_scales = [0, 0, 0])
        @test_throws ArgumentError StochasticExternalSystem(drift, Q; scale_coordinate = 3,
            row_scales = [1, 0, 0])
        @test_throws DimensionMismatch StochasticExternalSystem(
            drift, Q; scale_coordinate = 3,
            row_scales = [2, 0])
    end
end

end # module
