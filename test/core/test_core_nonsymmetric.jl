# The product chart on non-symmetric M, C, K, with
# the true left modes. Three unknowns, M diagonal, K symmetric, C = Rayleigh damping plus a skew (gyroscopic) part, so C is
# not symmetric; one additive letter on mass 3, a sine rate near the master frequency, from rest; the master the slowest pair,
# the kernel the two others (no kernel truncation). Against the full model by RK4 (32 sub-steps per chart step):
#   L1  the left modes: ψᵀL(λ) = 0 to round-off (left_mode, the bordered solve at λ);
#   L2  linear model (no f₂, f₃): the chart is exact up to its stepping, and with the right modes put in as left modes it is not;
#   L3  with f₂, f₃ at a small amplitude the chart follows the full model.
module CoreNonSymmetric

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients
using MORFETransients: left_mode, master_order_rule   # not exported

const NS_M = diagm([1.0, 1.2, 0.9])
const NS_K = [3.0 -1.0 0.0; -1.0 2.5 -1.0; 0.0 -1.0 2.0]
const NS_G = 0.4 .* [0.0 1.0 0.0; -1.0 0.0 1.0; 0.0 -1.0 0.0]
const NS_C = 0.01 .* NS_M .+ 0.02 .* NS_K .+ NS_G

function ns_ops(κ2, κ3)
    f2(u, v) = (y = zeros(ComplexF64, 3); y[1] = κ2 * u[1] * v[1]; y)
    f3(u, v, w) = (y = zeros(ComplexF64, 3); y[1] = κ3 * u[1] * v[1] * w[1]; y)
    return SparseModelOperators(sparse(NS_M), sparse(NS_C), sparse(NS_K); force2 = f2,
        force3 = f3, load = [Load([0.0, 0.0, 1.0])],
        sensors = Matrix{Float64}(I, 3, 3))
end

# the eigenpairs of the quadratic pencil (state space), Im λ > 0, slowest first
function ns_modes()
    A = [zeros(3, 3) I; -(NS_M \ NS_K) -(NS_M \ NS_C)]
    E = eigen(A)
    keep = findall(λ -> imag(λ) > 0, E.values)
    o = keep[sortperm(abs.(E.values[keep]))]
    return [(E.values[j], E.vectors[1:3, j]) for j in o]
end

# the full model from rest: M ẍ + C ẋ + K x + f(x) = g X(t), X(t) = a sin(Ω t), RK4 with 32 sub-steps per step h
function ns_full(κ2, κ3, a, Ω, h, N)
    g = [0.0, 0.0, 1.0]
    Mi = inv(NS_M)
    f(t, x, v) = (fn = zeros(3); fn[1] = κ2 * x[1]^2 + κ3 * x[1]^3;
        Mi * (g .* (a * sin(Ω * t)) .- NS_C * v .- NS_K * x .- fn))
    x = zeros(3)
    v = zeros(3)
    X = zeros(3, N + 1)
    m = 32
    hs = h / m
    for k in 1:N, j in 0:(m - 1)

        t = (k - 1) * h + j * hs
        k1x, k1v = v, f(t, x, v)
        k2x, k2v = v .+ hs / 2 .* k1v, f(t + hs / 2, x .+ hs / 2 .* k1x, v .+ hs / 2 .* k1v)
        k3x, k3v = v .+ hs / 2 .* k2v, f(t + hs / 2, x .+ hs / 2 .* k2x, v .+ hs / 2 .* k2v)
        k4x, k4v = v .+ hs .* k3v, f(t + hs, x .+ hs .* k3x, v .+ hs .* k3v)
        x = x .+ hs / 6 .* (k1x .+ 2 .* k2x .+ 2 .* k3x .+ k4x)
        v = v .+ hs / 6 .* (k1v .+ 2 .* k2v .+ 2 .* k3v .+ k4v)
        j == m - 1 && (X[:, k + 1] = x)
    end
    return X
end

function ns_run(κ2, κ3, a; left = :true)
    ops = ns_ops(κ2, κ3)
    md = ns_modes()
    mode((λ, φ)) = left === :true ? spectral_pair(ops, λ, φ) : SpectralPair(λ, φ, φ)
    master = mode(md[1])
    kernel = [mode(x) for x in md[2:3]]
    pc = parametrise(
        ops, master, kernel; master_order = 5, joint_order = 5, max_load_letters = 2)
    Ω = 0.9 * imag(md[1][1])
    T1 = 2π / imag(md[1][1])
    h = T1 / 400
    N = round(Int, 4T1 / h)
    X = [a * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
    y = integrate_product(pc, h, X).obs
    Y = ns_full(κ2, κ3, a, Ω, h, N)
    return norm(y .- Y) / norm(Y), maximum(abs, Y)
end

@testset "L1 the left modes" begin
    ops = ns_ops(0.3, 0.5)
    @test !MORFETransients.StochasticParametrisationMethod._operators_symmetric(ops)
    for (λ, φ) in ns_modes()
        ψ = left_mode(ops, λ, φ)
        L = λ^2 .* NS_M .+ λ .* NS_C .+ NS_K
        # left_mode solves the bordered system at λ itself: round-off (iterating at λ(1 + 1e-8) leaves a residual of
        # order 1e-9)
        r = norm(transpose(L) * ψ) / (opnorm(L) * norm(ψ))
        @info @sprintf("L1 left mode at λ = %.4f%+.4fi: relative residual %.1e",
            real(λ), imag(λ), r)
        @test r < 1.0e-13
    end
end

@testset "L2 linear: the chart is exact up to its stepping; right modes as left modes are not" begin
    e_true, peak = ns_run(0.0, 0.0, 0.05)
    e_wrong, _ = ns_run(0.0, 0.0, 0.05; left = :right)
    @info "non-symmetric linear: chart against RK4 $(e_true) (true left modes), $(e_wrong) (right modes as left); peak $(peak)"
    @test e_true < 1.0e-7                               # measured 4.35e-9 on both machines (was 1e-3)
    @test e_wrong > 1.0e6 * e_true                      # ratio 1.4e8 (was 10)
end

@testset "L3 nonlinear, small amplitude: the chart follows the full model" begin
    e, peak = ns_run(0.3, 0.5, 0.05)
    @info "non-symmetric nonlinear: chart against RK4 $(e); peak $(peak)"
    @test e < 1.0e-3                                    # measured 1.85e-4 (was 1e-2)
end

# L4: the default rules on non-symmetric operators. The kernel by kept_slaves over the two slave
# pairs (their left modes in the projections), the master order by master_order_rule at the record's amplitude; the chart
# from the rule form follows the full model as the explicit one does.
@testset "L4 the default kernel and master-order rules on non-symmetric operators" begin
    ops = ns_ops(0.3, 0.5)
    md = ns_modes()
    master = spectral_pair(ops, md[1]...)
    cands = [spectral_pair(ops, x...) for x in md[2:3]]
    kr = kept_slaves(ops, master, cands)
    mo = master_order_rule(ops, master; amplitude = 0.16)
    pc = parametrise(ops, master; candidates = cands, amplitude = 0.16,
        joint_order = 5, max_load_letters = 2)
    Ω = 0.9 * imag(md[1][1])
    T1 = 2π / imag(md[1][1])
    h = T1 / 400
    N = round(Int, 4T1 / h)
    X = [0.05 * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
    y = integrate_product(pc, h, X).obs
    Y = ns_full(0.3, 0.5, 0.05, Ω, h, N)
    e = norm(y .- Y) / norm(Y)
    @info "non-symmetric rules: kernel $(kr.index) (shares $(round.([x.carried for x in kr.patterns]; sigdigits = 3))), master order $(mo.order) " *
          "(converged $(mo.converged), shifts $(round.(mo.shifts; sigdigits = 4))); rule-form chart against RK4 $e"
    @test !isempty(kr.index)
    @test mo.order >= 3 && isodd(mo.order)
    @test pc.truncation.kernel_index == kr.index
    @test e < 1.0e-3                                    # measured 1.85e-4 (was 1e-2)
end

end # module
