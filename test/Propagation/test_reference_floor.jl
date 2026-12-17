module ReferenceFloorTests

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransients: print_reference_floor   # not exported
include(joinpath(@__DIR__, "..", "CorePreamble.jl"))

# The reference with its floor measured. On the scalar OU system the solution driven
# by the piecewise-linear interpolant of the stored increments is exact per segment,
# `x_{n+1} = e^{λΔt} x_n + σ ΔB φ₁(λΔt)`, so the extrapolated reference's error against it can
# be compared with the floor it reports.

function ou_model(; lambda = -0.5)
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(I, 1, 1)
    base = linear_model((B0, B1), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1.0]),))
    return StochasticFullOrderModel(base, (noise,))
end

function duffing_model(; lambda = -0.5, kappa = 0.8)
    B0 = fill(ComplexF64(-lambda), 1, 1)
    B1 = Matrix{ComplexF64}(I, 1, 1)
    cubic = MultilinearMap((r, a, b, c) -> (r[1] -= kappa * a[1] * b[1] * c[1]), (3,);
        fully_asymmetric = false)
    base = NthOrderModel((B0, B1), (cubic,), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1.0]),))
    return StochasticFullOrderModel(base, (noise,))
end

phi1(z) = abs(z) < 1e-8 ? 1 + z / 2 : (exp(z) - 1) / z

function exact_ou(lambda, sigma, x0, increments)
    n = size(increments, 2)
    x = Vector{ComplexF64}(undef, n + 1)
    x[1] = x0
    for k in 1:n
        dt = increments[1, k]
        x[k + 1] = exp(lambda * dt) * x[k] + sigma * increments[2, k] * phi1(lambda * dt)
    end
    return reshape(x, 1, :)
end

@testset "the extrapolated OU reference is inside its own floor" begin
    lambda, sigma, dt, n = -0.5, 0.3, 0.05, 400
    increments = brownian_matrix(n, dt; seed = 11)
    model = ou_model(; lambda)
    ref = reference_with_floor(model, ComplexF64[0.7], increments;
        substeps = 1, doublings = 2, external_state = ComplexF64[sigma])
    exact = exact_ou(lambda, sigma, 0.7, increments)
    err = maximum(abs, ref.trajectory .- exact) / maximum(abs, exact)
    @test ref.extrapolated
    @test 1.7 <= ref.order <= 2.3
    @test ref.substeps == 4
    @test length(ref.ladder) == 3
    # the raw Heun error at the finest rung is above the extrapolant's, and the extrapolant's
    # error is bounded by the floor it reports (to a factor the halving ratio allows)
    raw = integrate_full_order(model, ComplexF64[0.7], increments; substeps = 4,
        external_state = ComplexF64[sigma])
    raw_err = maximum(abs, raw .- exact) / maximum(abs, exact)
    @test err < raw_err
    @test err <= 4 * ref.floor + 1e-14
    @test ref.floor < ref.raw_floor
    io = IOBuffer()
    print_reference_floor(io, ref; label = "OU", dt = dt)
    text = String(take!(io))
    @test occursin("Richardson extrapolant", text)
    @test occursin("its floor", text)
end

@testset "a cubic model: order two observed, the floor falls with the ladder" begin
    dt, n = 0.05, 300
    increments = brownian_matrix(n, dt; seed = 5)
    model = duffing_model()
    ref = reference_with_floor(model, ComplexF64[0.9], increments;
        substeps = 1, doublings = 3, external_state = ComplexF64[0.4])
    changes = [r.change for r in ref.ladder[2:end]]
    @test all(diff(changes) .< 0)
    @test ref.extrapolated
    @test 1.7 <= ref.order <= 2.3
    @test ref.floor < ref.raw_floor
end

@testset "a target keeps doubling, and max_substeps stops it" begin
    dt, n = 0.05, 200
    increments = brownian_matrix(n, dt; seed = 2)
    model = duffing_model()
    loose = reference_with_floor(model, ComplexF64[0.9], increments;
        substeps = 1, doublings = 2, external_state = ComplexF64[0.4])
    tight = reference_with_floor(model, ComplexF64[0.9], increments;
        substeps = 1, doublings = 2, target = loose.floor / 50, external_state = ComplexF64[0.4])
    @test tight.substeps > loose.substeps
    @test tight.reached_target
    @test tight.floor <= loose.floor / 50
    capped = reference_with_floor(model, ComplexF64[0.9], increments;
        substeps = 1, doublings = 2, target = 1e-30, max_substeps = 8, external_state = ComplexF64[0.4])
    @test !capped.reached_target
    @test capped.substeps == 8
end

@testset "rows restricts the norm" begin
    dt, n = 0.05, 100
    increments = brownian_matrix(n, dt; seed = 3)
    model = duffing_model()
    a = reference_with_floor(
        model, ComplexF64[0.9], increments; substeps = 1, doublings = 2,
        rows = 1:1, external_state = ComplexF64[0.4])
    b = reference_with_floor(
        model, ComplexF64[0.9], increments; substeps = 1, doublings = 2,
        external_state = ComplexF64[0.4])
    @test a.floor == b.floor
    @test_throws ArgumentError reference_with_floor(model, ComplexF64[0.9], increments; substeps = 0)
end

end # module
