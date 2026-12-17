# More than four master pairs: the width of an element key is a type parameter of the build, not a fixed constant. On a seven-mass chain with classical (Rayleigh) damping, five and six master pairs, the rest kernel pairs (every
# slave a kernel pair, so the linear part is exact):
#   1. the build runs and its key width is 1 + 2m;
#   2. reversing the order of the masters leaves the response unchanged (a wrong slot of the key breaks this symmetry);
#   3. at a small pulse the response equals the linear response of the full chain (RK4 on the 14 states, fine step).
using Test, LinearAlgebra, SparseArrays
using MORFETransients

function _mm_chain(n)
    m = [1.0 + 0.1 * sin(1.3i) for i in 1:n]
    kg, kc = 1.0, 0.6
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += kg
        i < n &&
            (K[i, i] += kc; K[i + 1, i + 1] += kc; K[i, i + 1] -= kc; K[i + 1, i] -= kc)
    end
    M = diagm(m)
    C = 0.01M + 0.005K
    return M, C, K
end

@testset "more than four master pairs" begin
    n = 7
    M, C, K = _mm_chain(n)
    κ3 = 0.5
    f2(u, v) = zeros(ComplexF64, n)
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = κ3 * u[1] * v[1] * w[1]; y)
    g = zeros(n)
    g[n] = 1.0
    S = zeros(n, 2)
    S[1, 1] = 1.0
    S[n, 2] = 1.0
    ops = SparseModelOperators(
        [sparse(K), sparse(C), sparse(M)]; force2 = f2, force3 = f3, load = g, sensors = S)
    E = eigen(Symmetric(K), Symmetric(M))
    Φ = E.vectors
    modes = [spectral_pair(ops, Φ[:, j] ./ Φ[1, j]) for j in 1:n]
    ω1 = sqrt(E.values[1])
    T1 = 2π / ω1
    ωn = sqrt(E.values[end])
    h = (2π / ωn) / 200
    N = round(Int, 3T1 / h)
    d = T1 / 4
    A = 1.0e-5
    pulse(t) = t < d ? A * sin(π * t / d) : 0.0
    X = [pulse((j - 1) * h / 2) for j in 1:(2N + 1)]

    # the linear reference: RK4 on the full chain at the same half-step samples
    Ainv = M \ I
    function lin_ref()
        x = zeros(n)
        v = zeros(n)
        y = zeros(2, N + 1)
        acc(x, v, u) = Ainv * (g .* u .- C * v .- K * x)
        for k in 1:N
            u0, um, u1 = X[2k - 1], X[2k], X[2k + 1]
            k1x = v
            k1v = acc(x, v, u0)
            k2x = v .+ h / 2 .* k1v
            k2v = acc(x .+ h / 2 .* k1x, v .+ h / 2 .* k1v, um)
            k3x = v .+ h / 2 .* k2v
            k3v = acc(x .+ h / 2 .* k2x, v .+ h / 2 .* k2v, um)
            k4x = v .+ h .* k3v
            k4v = acc(x .+ h .* k3x, v .+ h .* k3v, u1)
            x = x .+ h / 6 .* (k1x .+ 2k2x .+ 2k3x .+ k4x)
            v = v .+ h / 6 .* (k1v .+ 2k2v .+ 2k3v .+ k4v)
            y[:, k + 1] .= (x[1], x[n])
        end
        return y
    end
    yl = lin_ref()

    # each number of masters compiles the build anew (about 45 s): the default suite takes five pairs, `runtests.jl slow` or this
    # file on its own takes six as well
    for m in (isdefined(Main, :RUN_SLOW) && !Main.RUN_SLOW ? (5,) : (5, 6))
        masters = modes[1:m]
        kernel = modes[(m + 1):n]
        pc = parametrise(
            ops, masters, kernel; master_order = 3, joint_order = 3, max_load_letters = 1)
        @test length(pc.lm) == 2m
        @test all(e -> length(e) == 1 + 2m, pc.atom_element)
        y = integrate_product(pc, h, X).obs
        pr = parametrise(ops, reverse(masters), kernel; master_order = 3,
            joint_order = 3, max_load_letters = 1)
        yr = integrate_product(pr, h, X).obs
        @test maximum(abs, y .- yr) <= 1.0e-10 * maximum(abs, y)            # the masters' order does not matter
        @test maximum(abs, y .- yl) <= 1.0e-6 * maximum(abs, yl)            # the linear response, exact with every slave a kernel pair
    end
end
