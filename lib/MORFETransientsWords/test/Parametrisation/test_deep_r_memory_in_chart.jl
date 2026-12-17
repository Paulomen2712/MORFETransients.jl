module DeepRMemoryInChartTests

# `deep_r = :memory_in_chart` on Xu & Roberts (1996)'s pitchfork, dx = (αx − axy)dt + F_x∘dW₁, dy = (−βy + bx²)dt + F_y∘dW₂, at
# α = 0 (one real master, graph style). The reduced dynamics must be XR's eq. (33) — every drift memory integral removed by
# integration by parts (Roberts 2008, §3.2, Principle 5; a double pole by applying it twice) — and only the products of a kernel
# process with an increment, Z⁽²⁾dW₁ and Z⁽³⁾dW₁, may remain. `:off` keeps the memory in the drift (XR's eq. (18)).

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

function pitchfork(deep_r; β = 1.0, a = 1.0, b = 1.0, Fx = 0.1, Fy = 0.1)
    A = ComplexF64[0 0; 0 -β]
    quad = MultilinearMap((r, u, v) -> (r[1] -= a * u[1] * v[2]; r[2] += b * u[1] * v[1]),
        (2,); fully_asymmetric = true)
    base = NthOrderModel((-A, Matrix{ComplexF64}(I, 2, 2)), (quad,), LOAD_SCALE_SYSTEM)
    model = StochasticFullOrderModel(base,
        (
            LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[Fx, 0]),)),
            LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[0, Fy]),))))
    mset = MI.MultiindexSet([e
                             for e in MI.all_multiindices_up_to(2, 7; min_degree = 1).exponents
                             if e[1] <= 5 && e[2] <= 2])
    res = resonance_set_from_graph_style(
        mset, ComplexF64[0], ComplexF64[0], ComplexF64[], 1e-10)
    modes = reshape(ComplexF64[1, 0], 2, 1)
    W, R = solve_cohomological_problem(
        model, mset, ComplexF64[0], modes, copy(modes), res; max_word_degree = 7,
        letter_weights = [1, 2, 2], show_progress = false, deep_r)
    r(p, q, letters...) = coefficients(R)[
        1, monomial_id(mset, SVector(p, q)), word_id(word_set(W), collect(Int, letters))]
    return (; W, R, mset, r, β, a, b, Fx, Fy)
end

@testset "deep_r = :memory_in_chart gives Xu & Roberts (33)" begin
    @test_throws ArgumentError pitchfork(:deep)
    s = pitchfork(:memory_in_chart)
    β, a, b, Fx, Fy = s.β, s.a, s.b, s.Fx, s.Fy
    xr33 = [((3, 0), (0,), -a * b / β), ((5, 0), (0,), -2a^2 * b^2 / β^3),
        ((0, 1), (1,), Fx), ((2, 1), (1,), 2a * b * Fx / β^2),
        ((1, 1), (2,), -a * Fy / β), ((3, 1), (2,), -4a^2 * b * Fy / β^3), (
            (0, 2), (2, 1), -a * Fx * Fy / β),
        ((1, 2), (1, 1), 2a * b * Fx^2 / β^2)]
    for (e, L, x) in xr33
        @test s.r(e..., L...) ≈ x rtol = 1e-10
    end
    # the irreducible products keep their kernel: Z⁽³⁾dW₁ = Σ (−β)^k J_{(1,0^k)} dW₁ at z σ²
    @test s.r(1, 2, 1, 0, 1) ≈ -β * 2a * b * Fx^2 / β^2 rtol = 1e-10
    # the memory integral of (18) is gone from the drift: R at z σ (2, 0) is zero under :memory_in_chart, −aF_y under :off
    @test abs(s.r(1, 1, 2, 0)) < 1e-14
    off = pitchfork(:off)
    @test off.r(1, 1, 2, 0) ≈ -a * Fy rtol = 1e-12
    @test off.r(1, 1, 2) == 0
end

end
