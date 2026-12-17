module StochasticAnalyticExampleTests

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

"""
Triangular Stratonovich fixture: `y1 = z`, `y2` driven by `rho * y1^nonlinear_degree`.

`nonlinear_degree` and `fully_asymmetric` default to the published quadratic case.
Degree 3 gives a symmetric cubic — a repeated derivative order at arity 3, which is what
the joint-symmetry replay needs to be exercised on — and `fully_asymmetric = true` forces
every ordered factorisation to be replayed instead, as an independent oracle.
"""
function triangular_fixture(
        tau;
        max_word_degree = 4,
        nonlinear_degree = 2,
        fully_asymmetric = false
)
    lambda = -0.2
    sigma = 0.1
    rho = 2.0
    A = ComplexF64[lambda 0.0; 0.0 nonlinear_degree*lambda]
    base = NthOrderModel((-A, Matrix{ComplexF64}(I, 2, 2)))
    nonlinear_noise = MultilinearMap(
        nonlinear_degree == 2 ?
        ((result, a, b) -> (result[2] += rho * a[1] * b[1])) :
        ((result, a, b, c) -> (result[2] += rho * a[1] * b[1] * c[1])),
        (nonlinear_degree,);
        fully_asymmetric
    )
    noise = LoadContribution(
        base;
        linear_terms = (ComplexF64[sigma 0.0; 0.0 tau],),
        nonlinear_terms = (nonlinear_noise,)
    )
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(1, nonlinear_degree; min_degree = 1)
    linear_id = monomial_id(mset, SVector(1))
    quadratic_id = monomial_id(mset, SVector(nonlinear_degree))
    eigenvalues = SVector{1, ComplexF64}(lambda)
    modes = reshape(ComplexF64[1, 0], 2, 1)
    left_modes = copy(modes)
    resonance_set = empty_resonance_set(mset, 1)
    RES.set_resonance!(resonance_set, 1, linear_id, true)

    # The deterministic graph is y1=z, y2=0 and dz=lambda*z*dt.
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 2, 1, 0, ComplexF64)
    deterministic_W.poly.coefficients[1, 1, linear_id] = 1
    deterministic_R.poly.coefficients[1, linear_id] = lambda

    W, R = solve_cohomological_problem(
        model,
        mset,
        eigenvalues,
        modes,
        left_modes,
        resonance_set;
        max_word_degree,
        deterministic_solution = (deterministic_W, deterministic_R),
        show_progress = false
    )
    return (;
        lambda,
        sigma,
        rho,
        tau,
        W,
        R,
        linear_id,
        quadratic_id
    )
end

# The slave coefficients obey a two-line recurrence, derived from the model rather than
# read off the solver. The fixture is
#
#     dy1 = lambda y1 dt + sigma y1                 o dB
#     dy2 = 2 lambda y2 dt + (tau y2 + rho y1^2)    o dB
#
# with `y1 = z` and `dz = lambda z dt + sigma z o dB`, so substituting
# `y2 = z^2 sum_M w_M J_M` and matching the two channels word by word gives
#
#     w_{M*0} = 0
#     w_{M*1} = (tau - 2 sigma) w_M + rho [M empty]
#
# seeded by `w_empty = 0`, the deterministic graph `y2 = 0`. The `2 sigma` is the two `z`
# factors each contributing one, which is why the resonant limit is `tau = 2 sigma` and
# not `tau = sigma`. Hence `w_{(1^k)} = rho * delta^(k-1)` with `delta = tau - 2 sigma`,
# and at rho = 2, sigma = 0.1, tau = 0.5 -- so delta = 0.3 -- that is 2, 0.6, 0.18, 0.054.
@testset "Triangular Stratonovich coefficient benchmark" begin
    fixture = triangular_fixture(0.5; max_word_degree = 4)
    word_set = fixture.W.poly.word_set
    delta = fixture.tau - 2 * fixture.sigma
    # Asserted in both forms against the one solve, because they fail differently: a
    # literal pins the value, so a recurrence "corrected" to match a broken solver still
    # fails, and the closed form pins the law, so four numbers that happen to come out
    # right cannot pass for it.
    literals = (2.0, 0.6, 0.18, 0.054)
    closed_form = fixture.rho .* delta .^ (0:3)

    @test size(fixture.W.poly.coefficients)[1:2] == (2, 1)
    for (level_value, expected_value) in enumerate(literals)
        word = Word(ntuple(_ -> 1, level_value))
        coefficient = w_coefficient(
            fixture.W, fixture.quadratic_id, word_id(word_set, word))
        @test coefficient[2, 1]≈expected_value atol=2e-11 rtol=2e-11
        @test coefficient[2, 1]≈closed_form[level_value] atol=2e-11 rtol=2e-11
        @test coefficient[1, 1] ≈ 0 atol = 2e-11
    end

    # `w_{M*0} = 0` kills every drift-bearing word, and the pure-noise words are where
    # the whole family lives. Asserted as a pair: the vanishing half on its own would
    # pass on a solver that returned zeros.
    for word in word_set
        isempty(word) && continue
        coefficient = w_coefficient(
            fixture.W, fixture.quadratic_id, word_id(word_set, word))
        if time_letter_count(word) > 0
            @test coefficient ≈ zeros(ComplexF64, 2, 1) atol = 2e-11
        else
            @test maximum(abs, coefficient) > 1e-14
        end
    end

    drift_id = word_id(word_set, Word(0))
    noise_id = word_id(word_set, Word(1))
    @test iszero(w_coefficient(fixture.W, fixture.linear_id, drift_id))
    @test r_coefficient(fixture.R, fixture.linear_id, drift_id)[1] ≈
          fixture.lambda
    @test r_coefficient(fixture.R, fixture.linear_id, noise_id)[1] ≈
          fixture.sigma
    # The complement of the sweep below, stated where the sweep is rather than left to
    # be inferred from the two equalities above: `dz = lambda z dt + sigma z o dB` has
    # exactly two nonzero coefficients, and a solver returning zeros satisfies the sweep.
    @test maximum(abs, r_coefficient(fixture.R, fixture.linear_id, drift_id)) > 1e-14
    @test maximum(abs, r_coefficient(fixture.R, fixture.linear_id, noise_id)) > 1e-14
    for word in word_set
        isempty(word) && continue
        id = word_id(word_set, word)
        word in (Word(0), Word(1)) && continue
        @test r_coefficient(fixture.R, fixture.linear_id, id) ≈
              zeros(ComplexF64, 1) atol = 2e-11
    end
    for id in eachindex(word_set)
        @test r_coefficient(fixture.R, fixture.quadratic_id, id) ≈
              zeros(ComplexF64, 1) atol = 2e-11
    end
end

# The joint (multiindex x word) symmetry path evaluates one representative per orbit of
# the diagonal slot permutation and scales it by the orbit size. Declaring the same
# genuinely-symmetric term `fully_asymmetric = true` forces every ordered factorisation
# to be replayed instead, which is the independent oracle. Degree 3 is the load-bearing
# case: a repeated derivative order at arity >= 3 is where a wrong orbit size would show
# up, and degree 2 cannot distinguish a factor of 2 from a factor of 2.
@testset "Symmetric replay matches fully-ordered replay" begin
    for nonlinear_degree in (2, 3)
        symmetric = triangular_fixture(
            0.5; nonlinear_degree, fully_asymmetric = false)
        ordered = triangular_fixture(
            0.5; nonlinear_degree, fully_asymmetric = true)
        # The two paths sum the same terms in different orders, so they agree to
        # round-off rather than bit-for-bit (measured worst case ~1 ulp on larger
        # models). The tolerance is deliberately far tighter than any multiplicity
        # error, which would be an O(1) factor, not an O(eps) drift.
        @test coefficients(symmetric.W) ≈ coefficients(ordered.W) rtol = 1e-13
        @test coefficients(symmetric.R) ≈ coefficients(ordered.R) rtol = 1e-13
        @test count(!iszero, coefficients(symmetric.W)) > 0
    end
end

# ---------------------------------------------------------------------------
# Additive noise with a nonlinear stochastic term
# ---------------------------------------------------------------------------
# The former zero-monomial additive oracle was removed with the compatibility path. Pure
# additive forcing is covered by the noise-scale tests and by examples 22–25.

@testset "Triangular resonant limit" begin
    sigma = 0.1
    fixture = triangular_fixture(2 * sigma; max_word_degree = 3)
    word_set = fixture.W.poly.word_set
    first_noise = w_coefficient(
        fixture.W, fixture.quadratic_id, word_id(word_set, Word(1)))[2, 1]
    @test first_noise ≈ fixture.rho atol = 2e-11
    for level_value in 2:3
        word = Word(ntuple(_ -> 1, level_value))
        coefficient = w_coefficient(
            fixture.W, fixture.quadratic_id, word_id(word_set, word))[2, 1]
        @test coefficient ≈ 0 atol = 2e-11
    end
end

# ---------------------------------------------------------------------------
# A closed form for the external SDE
# ---------------------------------------------------------------------------
#
# The smallest model on which a stochastic external system does something, solved
# against a derivation done by hand rather than against another run of the solver.
#
#     dx     = (lambda + theta) x dt
#     dtheta = -kappa theta dt + q sigma o dB,      dsigma = 0, sigma_0 = 1
#
# One state, one master (`z`), external coordinates `(theta, sigma)`, so `NVAR = 3` as
# `(z, theta, sigma)`. The whole point is that `theta` is *not* a state: the model has no
# diffusion field at all, and every stochastic coefficient below arrives by transport of
# the one seeded external row `R[theta, e_sigma, (1)] = q`.
#
# ## The derivation
#
# Write `x = W(z, theta, sigma; J)` and `dz = R(z, theta, sigma; J)`. Stratonovich, so
# the chain rule is the classical one.
#
# **The deterministic coefficient `W_{z*theta, empty}`.** Substituting and matching the
# `dt` terms at the monomial `z*theta`:
#
#     LHS  d/dt of W along the flow:  lambda z dW/dz + (-kappa theta) dW/dtheta
#                                     = (lambda - kappa) W_{z theta} (z theta)
#     RHS  (lambda + theta) W        = (lambda W_{z theta} + 1) (z theta)
#
# where the `+1` is the `theta * z` term of `(lambda + theta) * z`. Hence
# `(lambda - kappa) W_{z theta} = lambda W_{z theta} + 1`, i.e.
#
#     W_{z theta, empty} = -1 / kappa                                            (i)
#
# independent of `lambda`, which is the first thing worth pinning: the coefficient is a
# property of the external rate alone.
#
# **The reduced coefficient `R_{z, z*sigma, (1)}`.** Substitute `x = z(1 - theta/kappa)`
# from (i) into the model and solve for `dz`:
#
#     dx = dz (1 - theta/kappa) - (z/kappa) dtheta
#        = dz (1 - theta/kappa) + z theta dt - (z q sigma / kappa) o dB
#     dx = (lambda + theta) z (1 - theta/kappa) dt
#
# so, to first order in `theta`,
#
#     dz = lambda z dt + (q/kappa) z sigma o dB                                  (ii)
#
# The monomial `z*sigma` is resonant on the master row (`s = lambda + 0 = lambda`), so
# the bordered solve puts (ii) in `R` and leaves `W_{z*sigma,(1)} = 0` — the third
# assertion below, and the one that would break first if the border ever stopped seeing
# the transported external row.
#
# The same three numbers read as the solver's own arithmetic: the transport
# `T^{(1)}_{z sigma, empty}` has exactly one nonzero entry, `W_{z theta, empty} * q` at
# `beta = e_sigma, i = theta`, and the bordered solve turns `-B T` into `R`.

@testset "Closed form: a master driven by an Ornstein-Uhlenbeck external coordinate" begin
    lambda, kappa, q = -0.5, 3.0, 0.7
    system = external_sde((-kappa,), reshape(ComplexF64[q], 1, 1))
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(reshape([1.0], 1, 1))
    # `theta * x`: state degree one, external multiplicity one, total degree two.
    coupling = MLM.MultilinearMap(
        (res, a, r) -> (res[1] += a[1] * r[1]; res), (1,), 1;
        fully_asymmetric = false)
    base = NthOrderModel((B0, B1), (coupling,), external_drift(system))
    model = StochasticFullOrderModel(base, (); external_diffusion = system)

    mset = all_multiindices_up_to(3, 2; min_degree = 1)
    resonances = resonance_set_from_complex_normal_form_style(
        mset, ComplexF64[lambda], 1e-12;
        external_eigenvalues = ComplexF64[-kappa, 0])
    W, R = solve_cohomological_problem(
        model, mset, SVector{1, ComplexF64}(lambda),
        reshape(ComplexF64[1], 1, 1), reshape(ComplexF64[1], 1, 1),
        resonances; max_word_degree = 4, show_progress = false)

    words = W.poly.word_set
    empty = word_id(words, empty_word())
    one_letter = word_id(words, Word(1))
    z_theta = monomial_id(mset, SVector(1, 1, 0))
    z_sigma = monomial_id(mset, SVector(1, 0, 1))

    @test coefficients(W)[1, 1, z_theta, empty] ≈ -1 / kappa rtol = 1e-13   # (i)
    @test coefficients(R)[1, z_sigma, one_letter] ≈ q / kappa rtol = 1e-13  # (ii)
    @test coefficients(W)[1, 1, z_sigma, one_letter] ≈ 0 atol = 1e-14

    # The seeded row itself, read back: it is an input, and the solve must not have
    # touched it.
    @test coefficients(R)[2, monomial_id(mset, SVector(0, 0, 1)), one_letter] == q
    # ... and the external drift row is still the external eigenvalue.
    @test coefficients(R)[2, monomial_id(mset, SVector(0, 1, 0)),
        word_id(words, Word(0))] == -kappa
end

end # module
