# The core suite's letter tests: the four-mass chain of the statistics study (masses 1, 1.1,
# 0.9, 1.2; ground springs 1, coupling 0.6; C = 0.01M + 0.005K; cubic spring 0.5 on mass 1), its letter modulating spring 1–2
# (ε = 0.25) and pushing mass 4 (0.05). One assertion per property, each against the full chain model (RK4) or an exact value:
#   a letter that multiplies the state; a quadratic letter part; two master pairs; the closed form under piecewise-constant
#   rates; the exact noise sampler's joint law; the kernel rule and its zero-share warning.
module CoreLetters

using Test, LinearAlgebra, SparseArrays, Random
using MORFETransients
using MORFETransients: integrate_product_piecewise   # not exported

function chain_K(n, kg, kc)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += kg
        i < n &&
            (K[i, i] += kc; K[i + 1, i + 1] += kc; K[i, i + 1] -= kc; K[i + 1, i] -= kc)
    end
    return K
end

const N4 = 4
const M4 = diagm([1.0, 1.1, 0.9, 1.2])
const K4 = chain_K(4, 1.0, 0.6)
const C4 = 0.01M4 + 0.005K4
const KAPPA3 = 0.5
const E12 = [1.0, -1.0, 0.0, 0.0]
const G1 = -0.25 * 0.6 .* (E12 * E12')
const G0 = [0.0, 0.0, 0.0, 0.05]
const EIG = eigen(Symmetric(K4), Symmetric(M4))
const PHI = EIG.vectors
const OMEGA = sqrt.(EIG.values)
const OMMAX = maximum(abs, eigvals([zeros(4, 4) I; -M4 \ K4 -M4 \ C4]))
const T1 = 2pi / OMEGA[1]
const SIGMA = 0.25 / sqrt(4.0 / OMMAX)
const A0 = 0.025145

f2(u, v) = zeros(ComplexF64, N4)
f3(u, v, w) = (y = zeros(ComplexF64, N4); y[1] = KAPPA3 * u[1] * v[1] * w[1]; y)
function ops_with(L)
    SparseModelOperators(
        sparse(M4), sparse(C4), sparse(K4); force2 = f2, force3 = f3, load = L,
        sensors = Matrix{Float64}(I, N4, N4))
end
master(ops) = spectral_pair(ops, PHI[:, 1] ./ PHI[1, 1])
kernel(ops, js = 2:4) = [spectral_pair(ops, PHI[:, j] ./ PHI[1, j]) for j in js]

# the full chain model, first order, RK4 with m sub-steps per step h; the rate piecewise linear through xi at the step boundaries;
# the letter's load σ x (G0 + G1 u + g2(u)), g2 the quadratic part (a function of u, or nothing)
function full_run(xi, h, N, u0, v0; m = 16, g2 = nothing)
    Mi = inv(M4)
    function f(u, v, x)
        load = G0 .+ G1 * u
        g2 === nothing || (load .+= g2(u))
        a = Mi * (-K4 * u .- C4 * v .+ (SIGMA * x) .* load)
        a[1] -= Mi[1, 1] * KAPPA3 * u[1]^3
        return v, a
    end
    U = zeros(N4, N + 1)
    u = copy(u0)
    v = copy(v0)
    U[:, 1] = u
    hs = h / m
    for k in 1:N, j in 0:(m - 1)

        x(t) = xi[k] + (xi[k + 1] - xi[k]) * t
        k1u, k1v = f(u, v, x(j / m))
        k2u, k2v = f(u .+ hs / 2 .* k1u, v .+ hs / 2 .* k1v, x((j + 0.5) / m))
        k3u, k3v = f(u .+ hs / 2 .* k2u, v .+ hs / 2 .* k2v, x((j + 0.5) / m))
        k4u, k4v = f(u .+ hs .* k3u, v .+ hs .* k3v, x((j + 1) / m))
        u = u .+ hs / 6 .* (k1u .+ 2k2u .+ 2k3u .+ k4u)
        v = v .+ hs / 6 .* (k1v .+ 2k2v .+ 2k3v .+ k4v)
        j == m - 1 && (U[:, k + 1] = u)
    end
    return U
end
function rates(xi)
    (N = length(xi) - 1; X = zeros(2N + 1); for k in 1:(N + 1)
            X[2k - 1] = SIGMA * xi[k]
        end;
        for k in 1:N
            X[2k] = SIGMA * (xi[k] + xi[k + 1]) / 2
        end; X)
end
# the chart's initial state for the full model: displacements from the sensors, velocities by a 5-point difference of a free run
function start_state(pc)
    δ = T1 * 1.0e-5
    Y = integrate_product(pc, δ, zeros(9); z0 = ComplexF64[A0, A0]).obs
    return Y[:, 1],
    (-25 .* Y[:, 1] .+ 48 .* Y[:, 2] .- 36 .* Y[:, 3] .+ 16 .* Y[:, 4] .- 3 .* Y[:, 5]) ./
    (12δ)
end
relrms(a, b) = norm(a .- b) / norm(b)

const H = 2pi / OMMAX / 40
const NSTEP = round(Int, 5T1 / H)
const XI = randn(MersenneTwister(1001), NSTEP + 1) ./ sqrt(H)

@testset "a letter that multiplies the state: the second letter level carries it" begin
    ops = ops_with([Load(G0; G1 = G1)])
    p1 = parametrise(
        ops, master(ops), kernel(ops); master_order = 5, joint_order = 4, max_load_letters = 1)
    p2 = parametrise(
        ops, master(ops), kernel(ops); master_order = 5, joint_order = 4, max_load_letters = 2)
    u0, v0 = start_state(p2)
    U = full_run(XI, H, NSTEP, u0, v0)
    e1 = relrms(integrate_product(p1, H, rates(XI); z0 = ComplexF64[A0, A0]).obs[4, :], U[4, :])
    e2 = relrms(integrate_product(p2, H, rates(XI); z0 = ComplexF64[A0, A0]).obs[4, :], U[4, :])
    @info "four-mass chain, tip relative RMS: one letter $e1, two letters $e2 (9 Nov study: 1.9e-3, 9.9e-5)"
    @test e2 <= 5.0e-4 && e2 <= e1 / 5
end

@testset "a quadratic letter part (G²) is carried: dropping it costs more than the truncation" begin
    c2 = 3.0
    g2(u) = (y = zeros(eltype(u), N4); y[2] = c2 * u[1]^2; y)
    G2f(u, v) = (y = zeros(ComplexF64, N4); y[2] = c2 * u[1] * v[1]; y)
    with = ops_with([Load(G0; G1 = G1, G2 = G2f)])
    without = ops_with([Load(G0; G1 = G1)])
    pw = parametrise(with, master(with), kernel(with); master_order = 5,
        joint_order = 4, max_load_letters = 2)
    po = parametrise(without, master(without), kernel(without);
        master_order = 5, joint_order = 4, max_load_letters = 2)
    u0, v0 = start_state(pw)
    U = full_run(XI, H, NSTEP, u0, v0; g2)
    ew = relrms(integrate_product(pw, H, rates(XI); z0 = ComplexF64[A0, A0]).obs[4, :], U[4, :])
    eo = relrms(integrate_product(po, H, rates(XI); z0 = ComplexF64[A0, A0]).obs[4, :], U[4, :])
    @info "quadratic letter part c₂ = $c2: chart with G² $ew, without $eo"
    @test ew <= eo / 3
end

@testset "two master pairs converge in the master order like one" begin
    ops = ops_with(zeros(N4, 1))
    ms = [spectral_pair(ops, PHI[:, j] ./ PHI[1, j]) for j in 1:2]
    ks = kernel(ops, 3:4)
    h = 2pi / OMMAX / 320
    n = round(Int, 5T1 / h)
    z0 = ComplexF64[0.02, 0.01, 0.02, 0.01]
    err = map((3, 5)) do p
        pc = parametrise(ops, ms, ks; master_order = p, joint_order = 1, max_load_letters = 0)
        δ = h * 1.0e-3
        Y = integrate_product(pc, δ, zeros(9); z0).obs
        u0 = Y[:, 1]
        v0 = (-25 .* Y[:, 1] .+ 48 .* Y[:, 2] .- 36 .* Y[:, 3] .+ 16 .* Y[:, 4] .-
              3 .* Y[:, 5]) ./ (12δ)
        U = full_run(zeros(n + 1), h, n, u0, v0; m = 4)
        relrms(integrate_product(pc, h, zeros(2n + 1); z0).obs[4, :], U[4, :])
    end
    @info "two master pairs, free vibration at T_fast/320: p = 3 $(err[1]), p = 5 $(err[2]) (B4b: 6.3e-6, 1.1e-8)"
    @test err[2] <= 1.0e-6 && err[2] <= err[1] / 10
end

@testset "closed form under piecewise-constant rates: fourth order" begin
    ops = ops_with([Load(G0; G1 = G1)])
    pc = parametrise(
        ops, master(ops), kernel(ops); master_order = 5, joint_order = 4, max_load_letters = 2)
    seg = [(0.0, [0.4]), (1.3T1, [-0.2]), (2.6T1, [0.7]), (3.9T1, [0.0])]
    run(hh) = integrate_product_piecewise(pc, hh, seg, 5T1; z0 = ComplexF64[A0, A0])
    taus = [1.3T1, 2.6T1, 3.9T1, 5T1]                                   # the switches and the end: on every step grid
    at(r) = [r.obs[4, argmin(abs.(r.t .- τ))] for τ in taus]
    ref = at(run(H / 64))
    e = map(d -> relrms(at(run(H / d)), ref), (1, 2))
    @info "closed form against h/64 at the switches, h and h/2: $e (B6, every step: 7.4e-6, 4.6e-7)"
    @test e[1] / e[2] >= 8 && e[2] <= 1.0e-5
end

@testset "the exact noise sampler: the joint law of ΔB and the one-letter factors" begin
    ops = ops_with([Load(G0)])
    pc = parametrise(
        ops, master(ops), kernel(ops); master_order = 3, joint_order = 3, max_load_letters = 1)
    h = 1 / maximum(abs, pc.rates)
    ns = BrownianSampler(pc, h; σ = [SIGMA])
    Cv = ns.L * transpose(ns.L)
    n1 = length(ns.ia)
    μ = pc.rates[ns.ia]
    b = [SIGMA * pc.drive[1][1, a] for a in ns.ia]
    em1(s) = (exp(s * h) - 1) / s
    err = maximum(1:n1) do i
        exy = b[i] * em1(μ[i])                                          # E[ΔB ξ_i]
        exx = abs2(b[i]) * em1(2real(μ[i]))                             # E|ξ_i|²
        max(abs(complex(Cv[1, 1 + i], Cv[1, 1 + n1 + i]) - exy) / abs(exy),
            abs(Cv[1 + i, 1 + i] + Cv[1 + n1 + i, 1 + n1 + i] - exx) / exx)
    end
    @test n1 >= 1 && abs(Cv[1, 1] - h) <= 1.0e-12 * h && err <= 1.0e-10
end

@testset "the kernel rule, and a letter left with no share" begin
    ops = ops_with([Load(G0; G1 = G1)])
    kr = kept_slaves(ops, master(ops), [spectral_pair(ops, PHI[:, j]) for j in 1:4])
    @test sort(kr.index) == [2, 3, 4] && kr.letter_share[1] >= 0.95
    two = ops_with(hcat(M4 * PHI[:, 1], M4 * PHI[:, 4]))               # letter 1 on the master only, letter 2 on mode 4 only
    @test_logs (:warn, r"letter 2 has zero share") match_mode = :any parametrise(
        two, master(two), kernel(two, [2]);
        master_order = 3, joint_order = 3, max_load_letters = 1)
end

end # module
