# Velocity and acceleration sensors. A four-mass
# chain (spring 1–2 modulated by the letter, G¹ = −εK_P, plus a force on mass 4; a cubic spring on mass 1), a smooth sine rate,
# from rest; master the slowest pair, the kernel the three others; three sensors on the tip: displacement, velocity,
# acceleration. Against the full chain by RK4 (32 sub-steps per chart step), its acceleration from the equation of motion:
#   S1  the displacement rows are those of a displacement-only build;
#   S2  the tip's displacement, velocity and acceleration follow the full chain's;
#   S3  the velocity output is the time derivative of the displacement output (central differences on the chart's own record).
module CoreSensors

using Test, LinearAlgebra, SparseArrays
using MORFETransients

function cs_chain()
    m = [1.0, 1.1, 0.9, 1.2]
    kg, kc = 1.0, 0.6
    M = diagm(m)
    K = zeros(4, 4)
    for i in 1:4
        K[i, i] += kg
        i < 4 &&
            (K[i, i] += kc; K[i + 1, i + 1] += kc; K[i, i + 1] -= kc; K[i + 1, i] -= kc)
    end
    C = 0.01M + 0.005K
    e = zeros(4)
    e[1] = 1
    e[2] = -1
    KP = kc * (e * e')
    g = zeros(4)
    g[4] = 0.05
    return (; M, C, K, G1 = -0.25 .* KP, g, κ3 = 0.5)
end

function cs_ops(md, S, kinds)
    f2(u, v) = zeros(ComplexF64, 4)
    f3(u, v, w) = (y = zeros(ComplexF64, 4); y[1] = md.κ3 * u[1] * v[1] * w[1]; y)
    return SparseModelOperators(
        sparse(md.M), sparse(md.C), sparse(md.K); force2 = f2, force3 = f3,
        load = [Load(md.g; G1 = md.G1)], sensors = S, sensor_kinds = kinds)
end

function cs_chart(md, S, kinds)
    ops = cs_ops(md, S, kinds)
    E = eigen(Symmetric(md.K), Symmetric(md.M))
    Φ = E.vectors
    master = spectral_pair(ops, Φ[:, 1])
    kernel = [spectral_pair(ops, Φ[:, j]) for j in 2:4]
    return parametrise(
        ops, master, kernel; master_order = 5, joint_order = 5, max_load_letters = 2),
    sqrt(E.values[1])
end

# the full chain from rest under the rate X(t) = a sin(Ωt): tip displacement, velocity, acceleration at the chart's steps
function cs_full(md, a, Ω, h, N)
    Mi = inv(md.M)
    acc(t, x, v) = (X = a * sin(Ω * t); fn = zeros(4); fn[1] = md.κ3 * x[1]^3;
        Mi * (X .* (md.g .+ md.G1 * x) .- md.C * v .- md.K * x .- fn))
    x = zeros(4)
    v = zeros(4)
    out = zeros(3, N + 1)
    m = 32
    hs = h / m
    for k in 1:N, j in 0:(m - 1)

        t = (k - 1) * h + j * hs
        k1x, k1v = v, acc(t, x, v)
        k2x, k2v = v .+ hs / 2 .* k1v,
        acc(t + hs / 2, x .+ hs / 2 .* k1x, v .+ hs / 2 .* k1v)
        k3x, k3v = v .+ hs / 2 .* k2v,
        acc(t + hs / 2, x .+ hs / 2 .* k2x, v .+ hs / 2 .* k2v)
        k4x, k4v = v .+ hs .* k3v, acc(t + hs, x .+ hs .* k3x, v .+ hs .* k3v)
        x = x .+ hs / 6 .* (k1x .+ 2 .* k2x .+ 2 .* k3x .+ k4x)
        v = v .+ hs / 6 .* (k1v .+ 2 .* k2v .+ 2 .* k3v .+ k4v)
        j == m - 1 && (out[:, k + 1] = [x[4], v[4], acc(k * h, x, v)[4]])
    end
    return out
end

md = cs_chain()
tip = zeros(4)
tip[4] = 1.0
pc, ω1 = cs_chart(md, hcat(tip, tip, tip), [:displacement, :velocity, :acceleration])
pd, _ = cs_chart(md, reshape(tip, 4, 1), nothing)
T1 = 2π / ω1
h = T1 / 400
N = round(Int, 4T1 / h)
a = 0.4
Ω = 0.9ω1
X = [a * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
y = integrate_product(pc, h, X).obs
yd = integrate_product(pd, h, X).obs
Y = cs_full(md, a, Ω, h, N)
rel(i) = norm(y[i, :] .- Y[i, :]) / norm(Y[i, :])

@testset "S1 displacement rows unchanged by the other kinds" begin
    @test yd[1, :] ≈ y[1, :] rtol = 1.0e-13
end

@testset "S2 displacement, velocity and acceleration against the full chain" begin
    @info "sensors against the full chain: displacement $(rel(1)), velocity $(rel(2)), acceleration $(rel(3)); tip peak $(maximum(abs, Y[1, :]))"
    @test rel(1) < 2.0e-3                               # measured 4.5e-4, 5.2e-4, 6.4e-4 (were 1e-2, 1e-2, 2e-2)
    @test rel(2) < 2.0e-3
    @test rel(3) < 2.0e-3
end

@testset "S3 the velocity output is the derivative of the displacement output" begin
    dx = (y[1, 3:end] .- y[1, 1:(end - 2)]) ./ (2h)
    gap = norm(dx .- y[2, 2:(end - 1)]) / norm(y[2, 2:(end - 1)])
    @info "chart velocity against the central difference of its displacement: $gap"
    @test gap < 3.0e-4                                  # measured 6.05e-5 (was 1e-3)
end

end # module
