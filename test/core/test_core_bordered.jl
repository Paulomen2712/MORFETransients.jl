# The bordered solve at exact inner resonances. On an
# undamped model every z^{k+1}z̄^k monomial has the shift λ exactly, and the plain LU skipped its slave part. A three-mass chain,
# M = I, quadratic and cubic springs on mass 1, no letter (free vibration), master the slowest pair, p = 5:
#   B1  C = 0 solves its inner resonances by the bordered system; a damped chart has none;
#   B2  the undamped chart's sensor rows are the limit of the damped charts' as C = εK, ε → 0 (they differ by O(ε));
#   B3  from a small amplitude the undamped chart follows the undamped full chain (RK4).
module CoreBordered

using Test, LinearAlgebra, SparseArrays
using MORFETransients

const CB_K = [2.0 -1.0 0.0; -1.0 2.0 -1.0; 0.0 -1.0 2.0]
const CB_κ2, CB_κ3 = 0.4, 0.6

function cb_chart(ε)
    C = ε .* CB_K
    f2(u, v) = (y = zeros(ComplexF64, 3); y[1] = CB_κ2 * u[1] * v[1]; y)
    f3(u, v, w) = (y = zeros(ComplexF64, 3); y[1] = CB_κ3 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(1.0I, 3, 3), sparse(C), sparse(CB_K);
        force2 = f2, force3 = f3, load = zeros(3, 1),
        sensors = Matrix{Float64}(I, 3, 3))
    E = eigen(Symmetric(CB_K))
    Φ = E.vectors
    pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), SpectralPair[];
        master_order = 5, joint_order = 1, max_load_letters = 0)
    return pc, sqrt(E.values[1]), Φ[:, 1]
end

pc0, ω, φ1 = cb_chart(0.0)
pcs = [cb_chart(ε)[1] for ε in (1.0e-5, 1.0e-6)]

@testset "B1 the bordered solves" begin
    @info "undamped chart: $(pc0.counts.resonant) resonant monomials, $(pc0.counts.bordered) bordered; damped: $(pcs[1].counts.bordered)"
    @test pc0.counts.bordered >= 1
    @test pcs[1].counts.bordered == 0
end

@testset "B2 the undamped rows are the damped rows' limit" begin
    gap(c) = maximum(abs, Matrix(c.obs) .- Matrix(pc0.obs)) / maximum(abs, pc0.obs)
    g5, g6 = gap(pcs[1]), gap(pcs[2])
    @info "damped against undamped sensor rows: ε = 1e-5 $(g5), ε = 1e-6 $(g6)"
    @test size(pcs[1].obs) == size(pc0.obs)
    @test g6 < 1.0e-5                                   # measured 8.67e-7 (was 1e-3)
    @test g6 < g5 / 5                                   # O(ε): the gap shrinks with ε
end

@testset "B3 free vibration against the undamped full chain" begin
    a0 = 0.05
    T1 = 2π / ω
    h = T1 / 400
    N = round(Int, 5T1 / h)
    r = integrate_product(pc0, h, zeros(2N + 1); z0 = ComplexF64[a0, a0])
    y = r.obs
    # the full chain from the chart's own state at t = 0: displacement y[:, 1], velocity by a five-point difference of a short run
    δ = T1 * 1.0e-5
    Y0 = integrate_product(pc0, δ, zeros(9); z0 = ComplexF64[a0, a0]).obs
    x = Y0[:, 1]
    v = (-25 .* Y0[:, 1] .+ 48 .* Y0[:, 2] .- 36 .* Y0[:, 3] .+ 16 .* Y0[:, 4] .-
         3 .* Y0[:, 5]) ./ (12δ)
    acc(x) = (fn = zeros(3); fn[1] = CB_κ2 * x[1]^2 + CB_κ3 * x[1]^3; -(CB_K * x) .- fn)
    X = zeros(3, N + 1)
    X[:, 1] = x
    m = 32
    hs = h / m
    for k in 1:N
        for _ in 1:m
            k1x, k1v = v, acc(x)
            k2x, k2v = v .+ hs / 2 .* k1v, acc(x .+ hs / 2 .* k1x)
            k3x, k3v = v .+ hs / 2 .* k2v, acc(x .+ hs / 2 .* k2x)
            k4x, k4v = v .+ hs .* k3v, acc(x .+ hs .* k3x)
            x = x .+ hs / 6 .* (k1x .+ 2 .* k2x .+ 2 .* k3x .+ k4x)
            v = v .+ hs / 6 .* (k1v .+ 2 .* k2v .+ 2 .* k3v .+ k4v)
        end
        X[:, k + 1] = x
    end
    e = norm(y .- X) / norm(X)
    @info "undamped chart against the undamped full chain over 5 T1: $e (peak $(maximum(abs, X)))"
    @test e < 1.0e-5                                    # measured 1.35e-7 (was 1e-2)
end

end # module
