module FullOrderReferenceTests

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
include(joinpath(@__DIR__, "..", "CorePreamble.jl"))

# The checks on `integrate_full_order` that run against a *solution* rather than against a
# second integrator. The function is package code, so its correctness check belongs in the
# package's own suite.
#
# The fixture is rebuilt here rather than imported from `examples/common/Fixtures.jl`: a
# test in `test/` that reaches into `examples/` for its model would make the suite depend
# on the example environment, which is exactly the dependency to avoid.
# It is the same scalar Ornstein-Uhlenbeck system `scalar_ou` builds — the noise-scale
# channel carries amplitude one and the external coordinate carries the physical amplitude,
# so `external_state = [0.3]` is a diffusion of 0.3.

"""The scalar OU system `du = lambda u dt + sigma * dB`, in the package's own terms."""
function scalar_ou_model(; lambda::Real = -0.5)
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(I, 1, 1)
    base = linear_model((B0, B1), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        nonlinear_terms = (load_scale_channel(ComplexF64[1.0]),))
    return StochasticFullOrderModel(base, (noise,))
end

"""
A second-order model with no nonlinearity — `m u'' + c u' + k u = sigma * dB`.

`integrate_full_order` must refuse it. Stepping an `NthOrderModel{2}` means assembling the
companion form, and a reference that guessed at that would be a second numerical method
wearing the name of the first. The second-order method is its own file.
"""
function scalar_second_order_model(; m = 1.0, c = 0.05, k = 1.0, kappa = 0.4)
    stiffness = fill(ComplexF64(k), 1, 1)
    damping = fill(ComplexF64(c), 1, 1)
    mass = fill(ComplexF64(m), 1, 1)
    # `multiindex = (3, 0)`: three arguments from derivative order 0, none from order 1.
    # The trailing zero is what makes this an `ORD = 2` map. It is also what binds `ORD`
    # at all — `NthOrderModel((k, c, m), ())` cannot infer it from an empty tuple, and the
    # one-argument constructor that accepts no nonlinear terms warns on every call.
    cubic = MultilinearMap(
        (result, a, b, cc) -> (result[1] -= kappa * a[1] * b[1] * cc[1]),
        (3, 0);
        fully_asymmetric = false)
    base = NthOrderModel((stiffness, damping, mass), (cubic,))
    # A second-order noise field takes two linear blocks, not three: the mass block cannot
    # be modulated without changing what the pencil means.
    noise = LoadContribution(base;
        linear_terms = (fill(ComplexF64(0.1), 1, 1), zeros(ComplexF64, 1, 1)))
    return StochasticFullOrderModel(base, (noise,))
end

"""
A **two-state** first-order model carrying an external system and a **degree-one** drift
term: `du = A u dt + f sigma dt + e_1 sigma dB`.

The degree-one term is the case the drift loop used to drop. Its every argument is an
external factor, so it is a prescribed load rather than a nonlinearity, and
`NthOrderModel`'s `evaluate_nonlinear_terms!` is willing to evaluate it at degree 1.
Two states rather than one
so that the forcing can be put on a row the noise channel does not drive, which is what
makes the drift contribution attributable.
"""
function prescribed_forcing_model(;
        lambda = (-0.5, -1.5), load = ComplexF64[0.0, 2.0])
    B0 = ComplexF64[-lambda[1] 0; 0 -lambda[2]]
    B1 = Matrix{ComplexF64}(I, 2, 2)
    stored = copy(load)
    # `multiindex = (0,)` is one argument slot drawn from derivative order 0 and none
    # taken, with `multiplicity_external = 1` supplying the only factor: `deg` is 1 and
    # the term reads no state. This is what `load_scale_channel` builds for a diffusion
    # field; here it sits in the **drift**, which is the whole point of the fixture.
    forcing = MultilinearMap(
        (result, external) -> (result .+= eltype(result)(external[1]) .* stored; result);
        multiindex = (0,),
        multiplicity_external = 1,
        fully_asymmetric = false)
    base = NthOrderModel((B0, B1), (forcing,), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base;
        nonlinear_terms = (load_scale_channel(ComplexF64[1.0, 0.0]),))
    return StochasticFullOrderModel(base, (noise,))
end

@testset "integrate_full_order matches an exact solution" begin
    model = scalar_ou_model(; lambda = -0.5)
    n_steps = 1000
    dt = 0.001
    increments = brownian_matrix(n_steps, dt; seed = 4)

    trajectory = integrate_full_order(
        model, ComplexF64[0], increments; external_state = ComplexF64[0.3])
    @test size(trajectory) == (1, n_steps + 1)

    # Exact Ornstein-Uhlenbeck on the *same* increments, so the comparison is against
    # a solution and not against a second integrator.
    exact = zeros(ComplexF64, n_steps + 1)
    for step in 1:n_steps
        exact[step + 1] = exp(-0.5 * dt) * exact[step] +
                          0.3 * exp(-0.5 * dt / 2) * increments[2, step]
    end
    coarse = maximum(abs, vec(trajectory) - exact) / maximum(abs, exact)
    @test coarse < 1e-6
    # Refining must improve it — a scheme converging to the wrong (Ito) solution
    # would sit at a fixed offset instead.
    refined = integrate_full_order(
        model, ComplexF64[0], increments;
        substeps = 4, external_state = ComplexF64[0.3])
    @test maximum(abs, vec(refined) - exact) / maximum(abs, exact) < coarse

    @test_throws DimensionMismatch integrate_full_order(
        model, ComplexF64[0, 0], increments; external_state = ComplexF64[0.3])
    @test_throws ArgumentError integrate_full_order(
        model, ComplexF64[0], increments;
        substeps = 0, external_state = ComplexF64[0.3])
    # A second-order model does not reach this method: `SecondOrder.jl` adds the more
    # specific method. So the model is *accepted*, and what it refuses is the **state shape**: a second-order
    # model takes `(n, 2)` or a stacked `[x; ẋ]`, not one number. That is a
    # `DimensionMismatch`, and the message says so.
    #
    # The first-order method's own order guard is still there and still needed — it is
    # what an order-three model would meet — but nothing in the tree builds one, so it is
    # unreachable from here by construction rather than by omission. The second-order suite
    # (`test/FullOrderReference/`) is where the second-order method is asserted.
    @test_throws DimensionMismatch integrate_full_order(
        scalar_second_order_model(), ComplexF64[0], increments)
    second_order = integrate_full_order(
        scalar_second_order_model(), zeros(ComplexF64, 1, 2), increments)
    # `(n, ORD, steps + 1)`: derivative blocks, not a flattened companion state.
    @test size(second_order) == (1, 2, size(increments, 2) + 1)
end

@testset "integrate_full_order is reachable from the package" begin
    # `examples/common/Runs.jl` does not define it, the FEM examples
    # in the sibling repository can `using MORFETransients` and get it, and the name is
    # exported rather than reached for through the submodule.
    @test integrate_full_order === MORFETransients.FullOrderReference.integrate_full_order
    @test :integrate_full_order in names(MORFETransients)

    # The external-coordinate contract, which is what a caller gets wrong first.
    model = scalar_ou_model()
    increments = brownian_matrix(10, 0.01)
    @test_throws ArgumentError integrate_full_order(model, ComplexF64[0], increments)
    @test_throws DimensionMismatch integrate_full_order(
        model, ComplexF64[0], increments; external_state = ComplexF64[1, 1])
    # Too few channels in `increments` is a dimension error, not a silent short run.
    @test_throws DimensionMismatch integrate_full_order(
        model, ComplexF64[0], reshape(increments[1, :], 1, :);
        external_state = ComplexF64[1])
end

@testset "a prescribed degree-one drift term is integrated, not dropped" begin
    # The regression for the degree-one fix. The reference's drift loop ran
    # from degree 2, so on a model whose only drift term is degree one — prescribed
    # forcing through the external system — it integrated `du = A u dt` and returned a
    # trajectory that never left the origin. Nothing in the shipped tree hit it (every
    # drift nonlinearity is degree two or more), which is why it needs a fixture of its
    # own rather than a page.
    model = prescribed_forcing_model()
    sigma = 0.75
    n_steps = 2000
    dt = 0.0005
    # The noise channel is switched off, so what moves the state is the drift term and
    # nothing else. A test that left the noise on would pass on the first row's diffusion
    # while the drift stayed dropped.
    increments = zeros(Float64, 2, n_steps)
    increments[1, :] .= dt

    trajectory = integrate_full_order(
        model, ComplexF64[0, 0], increments; external_state = ComplexF64[sigma])

    # 1. It moves at all. This is the assertion the defect fails: before the fix every
    #    entry here was exactly zero.
    @test maximum(abs, trajectory) > 0.5
    # 2. Only the row the load is on. The load is `(0, 2)`, so row 1 stays at the origin.
    @test all(iszero, @view trajectory[1, :])

    # 3. It is the *right* forcing, against the closed form
    #    `u(t) = (f sigma / lambda) (exp(lambda t) - 1)` — a scalar linear ODE from rest.
    lambda = -1.5
    load = 2.0
    exact = [(load * sigma / lambda) * (exp(lambda * k * dt) - 1) for k in 0:n_steps]
    error = maximum(abs, vec(trajectory[2, :]) - exact) / maximum(abs, exact)
    @test error < 1e-5
    # 4. Refining improves it, which is what separates the right forcing from a forcing
    #    of the right size that is being integrated wrongly.
    refined = integrate_full_order(
        model, ComplexF64[0, 0], increments;
        substeps = 4, external_state = ComplexF64[sigma])
    @test maximum(abs, vec(refined[2, :]) - exact) / maximum(abs, exact) < error

    # 5. It is the external coordinate that drives it. At `sigma = 0` the load vanishes
    #    and the model is unforced again — so a term that had been added at the wrong
    #    degree, or a constant that ignored `external_state`, would fail here.
    quiet = integrate_full_order(
        model, ComplexF64[0, 0], increments; external_state = ComplexF64[0.0])
    @test all(iszero, quiet)
end

# =============================================================================
# `evolve_external = true` on a second-order model with an OU-modulated stiffness
# =============================================================================
#
# `_reference_external_system(::StochasticFullOrderModel{2})` named its field `Q` and put
# the external SYSTEM in it: `external_diffusion(model)` returns the `StochasticExternalSystem`
# the model was built with, and `external_diffusion(::StochasticExternalSystem)` is the
# matrix. So `evolve_external = true` reached `external_ou_step!` with a system where the
# signature wants an `AbstractMatrix` and died on a `MethodError` — never seen, because the
# keyword had no caller in `test/` or `examples/`. This is such a caller, in miniature: the blade's OU recipe on one degree of
# freedom, `m ü + c u̇ + k(1 + θ) u = σ Ż`, `dθ = −θ/τ dt + q σ dB_θ`.
"""`m ü + c u̇ + k(1 + θ) u = σ Ż_g` with `θ` an OU coordinate and `σ` the frozen scale."""
function ou_stiffness_second_order_model(; m = 1.0, c = 0.05, k = 1.0, tau = 0.5, q = 0.3)
    stiffness = fill(ComplexF64(k), 1, 1)
    damping = fill(ComplexF64(c), 1, 1)
    mass = fill(ComplexF64(m), 1, 1)
    # (θ, σ): the SDE on θ, σ frozen and last; the θ noise on letter 2, the gust on letter 1.
    system = external_sde((-1 / tau + 0im,), [0.0 q])
    # `k θ u` on the second-order row — one displacement factor, one external factor.
    coupling = MultilinearMap(
        (result, u, ext) -> (result[1] -= k * ext[1] * u[1]; result);
        multiindex = (1, 0), multiplicity_external = 1)
    base = NthOrderModel((stiffness, damping, mass), (coupling,),
        external_drift(system))
    gust = LoadContribution(base;
        nonlinear_terms = (load_scale_channel(ComplexF64[1.0];
            order = 2, coordinate = 2),))
    return StochasticFullOrderModel(base, (gust,); external_diffusion = system), system
end

@testset "evolve_external = true integrates the OU coordinate beside a second-order structure" begin
    model, system = ou_stiffness_second_order_model()
    dt, steps = 0.01, 400
    rng = MersenneTwister(11)
    increments = vcat(fill(dt, 1, steps), sqrt(dt) .* randn(rng, 2, steps))
    y0 = ComplexF64[0.1 0.0]
    sigma = 0.2

    # The call that used to throw a `MethodError` from inside `external_ou_step!`.
    evolving = integrate_full_order(model, y0, increments;
        external_state = ComplexF64[0.0, sigma], evolve_external = true)
    frozen = integrate_full_order(model, y0, increments;
        external_state = ComplexF64[0.0, sigma])
    @test size(evolving) == (1, 2, steps + 1)
    @test all(isfinite, evolving)
    # A moving θ changes the answer, or the keyword did nothing.
    @test maximum(abs, evolving .- frozen) > 1e-6 * maximum(abs, frozen)

    # The θ the structure saw is the OU step on the same column, which a reference that
    # caches the series reproduces with `external_ou_step!` directly. Held at θ = 0 the
    # evolving run must reduce to the frozen one: `q = 0` gives no θ motion.
    still, _ = ou_stiffness_second_order_model(; q = 0.0)
    held = integrate_full_order(still, y0, increments;
        external_state = ComplexF64[0.0, sigma], evolve_external = true)
    frozen_still = integrate_full_order(still, y0, increments;
        external_state = ComplexF64[0.0, sigma])
    @test held ≈ frozen_still rtol = 1e-12

    # And a frozen NONZERO θ is a stiffer oscillator: with `q = 0` and θ₀ = 0.5 the evolving
    # run decays θ toward zero, so its stiffness starts at 1.5k and relaxes, while the frozen
    # run stays at 1.5k — the two must differ, and both must differ from θ = 0.
    relaxing = integrate_full_order(still, y0, increments;
        external_state = ComplexF64[0.5, sigma], evolve_external = true)
    stiff = integrate_full_order(still, y0, increments;
        external_state = ComplexF64[0.5, sigma])
    @test maximum(abs, relaxing .- stiff) > 1e-4 * maximum(abs, stiff)
    @test maximum(abs, stiff .- frozen_still) > 1e-4 * maximum(abs, frozen_still)

    # **The diffusion is `Q σ`, as the reduced model integrates it.** `_seed_external_diffusion!`
    # writes the external SDE's diffusion into `R` at the monomial `e_σ`, so the reduced θ
    # row reads `Q σ dB_θ`; the reference must integrate the same SDE or `evolve_external`
    # scores two models against each other (on the blade's OU load, a θ gap of
    # exactly `1 − σ₀`). The identity: at scale `s` with diffusion `q`, the run equals the
    # run at scale 1 with diffusion `q s` and the gust row scaled by `s` — the gust reads the
    # scale coordinate too — to roundoff. Without the scaling the two θ paths differ by `s`.
    s_scale = 0.25
    scaled_model, _ = ou_stiffness_second_order_model(; q = 0.3 * s_scale)
    inc_scaled = copy(increments)
    inc_scaled[2, :] .*= s_scale
    at_scale = integrate_full_order(model, y0, increments;
        external_state = ComplexF64[0.0, s_scale], evolve_external = true)
    at_unit = integrate_full_order(scaled_model, y0, inc_scaled;
        external_state = ComplexF64[0.0, 1.0], evolve_external = true)
    @test at_scale ≈ at_unit rtol = 1e-10

    # **The convenience `external_ou_step!(…, system, …)` integrates the same SDE.** A
    # reference that caches "the θ the structure saw" reproduces it with this form on the
    # stored increments; handing the raw `Q` to the per-coordinate step gave a series
    # `1/σ` times the one integrated beside the structure (on the blade's OU load).
    # The check: the θ that makes the evolving run is the one this form
    # produces, and it is `σ` times the raw-`Q` series.
    ext = ComplexF64[0.0, s_scale]
    nxt = similar(ext)
    mid = similar(ext)
    raw_ext = copy(ext)
    raw_nxt = similar(ext)
    raw_mid = similar(ext)
    lam = external_drift(system).eigenvalues
    for step in 1:steps
        column = view(increments, :, step)
        external_ou_step!(nxt, mid, ext, system, column, dt)
        copyto!(ext, nxt)
        external_ou_step!(raw_nxt, raw_mid, raw_ext, lam, external_diffusion(system),
            column, dt)
        copyto!(raw_ext, raw_nxt)
    end
    @test ext[2] == s_scale && raw_ext[2] == s_scale
    @test ext[1] ≈ s_scale * raw_ext[1] rtol = 1e-12
    # And it is the θ the structure saw: a frozen run held at the convenience form's
    # endpoint θ agrees with the evolving run's LAST step better than one held at the raw
    # series' endpoint (thirty times larger here, `1/s_scale = 4`).
    last_inc = increments[:, end:end]
    y_last = at_scale[:, :, end - 1]
    held_right = integrate_full_order(model, y_last, last_inc;
        external_state = ComplexF64[real(ext[1]), s_scale])
    held_raw = integrate_full_order(model, y_last, last_inc;
        external_state = ComplexF64[real(raw_ext[1]), s_scale])
    err_right = maximum(abs, held_right[:, :, end] .- at_scale[:, :, end])
    err_raw = maximum(abs, held_raw[:, :, end] .- at_scale[:, :, end])
    @test err_right < err_raw
end

end # module FullOrderReferenceTests
