# The native order-p build with a letter that multiplies the state.
#   N4  a third-order model of two unknowns, B₃x⃛ + B₂ẍ + B₁ẋ + B₀x + κx₁³e₁ = (g⁰ + A₀x + A₂ẍ) Ẋ(t): the letter's load multiplies
#       slices 0 and 2 (`Load(g⁰; G1s = [A₀, nothing, A₂])`). Master the slower oscillating pair, kernel the other; the two
#       fast real roots (from the small B₃) are slaves outside the kernel (real kernel entries are tested in test_core_native_real_kernel.jl). A sine rate at 0.9
#       of the master frequency, from rest, four master periods at T₁/400, against RK4 of the model in its first-order state
#       (32 sub-steps per chart step): 1e-2. The same chart with the letter's state part left out of the operators is reported
#       beside it, to show what the part carries.
module CoreNativeLetters

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients
const SPM = MORFETransients.StochasticParametrisationMethod

const L4_B0 = [3.0 -1.0; -1.0 2.0]
const L4_B1 = 0.01 .* Matrix(1.0I, 2, 2) .+ 0.02 .* L4_B0
const L4_B2 = Matrix(1.0I, 2, 2)
const L4_B3 = 0.04 .* Matrix(1.0I, 2, 2)
const L4_κ = 0.5
const L4_g0 = [0.0, 1.0]
const L4_A0 = [0.3 0.0; 0.0 0.0]
const L4_A2 = [0.0 0.0; 0.0 0.2]

function l4_ops(; state = true)
    f2(u, v) = zeros(ComplexF64, 2)
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = L4_κ * u[1] * v[1] * w[1]; y)
    load = state ? Load(L4_g0; G1s = [L4_A0, nothing, L4_A2]) : Load(L4_g0)
    return SparseModelOperators(
        [sparse(L4_B0), sparse(L4_B1), sparse(L4_B2), sparse(L4_B3)];
        force2 = f2, force3 = f3, load,
        sensors = Matrix(1.0I, 2, 2))
end

# the eigenpairs of the pencil from its first-order companion (y = (x, ẋ, ẍ)), oscillating pairs slowest first
function l4_pairs()
    Z = zeros(2, 2)
    I2 = Matrix(1.0I, 2, 2)
    B3i = inv(L4_B3)
    A = [Z I2 Z; Z Z I2; -B3i * L4_B0 -B3i * L4_B1 -B3i * L4_B2]
    E = eigen(A)
    keep = findall(λ -> imag(λ) > 1.0e-8, E.values)
    o = keep[sortperm(abs.(E.values[keep]))]
    return [(E.values[j],
                E.vectors[1:2, j] ./ E.vectors[1:2, j][argmax(abs.(E.vectors[1:2, j]))])
            for j in o],
    sort(real.(E.values[abs.(imag.(E.values)) .<= 1.0e-8]))
end

function l4_rk4(a, Ω, h, N; m = 32)
    B3i = inv(L4_B3)
    function f(y, r)
        x = y[1:2]
        v = y[3:4]
        w = y[5:6]
        j = B3i * (-L4_B0 * x .- L4_B1 * v .- L4_B2 * w .- [L4_κ * x[1]^3, 0.0] .+
             (L4_g0 .+ L4_A0 * x .+ L4_A2 * w) .* r)
        return vcat(v, w, j)
    end
    y = zeros(6)
    X = zeros(2, N + 1)
    hs = h / m
    for k in 1:N, i in 0:(m - 1)

        t = (k - 1) * h + i * hs
        r(t) = a * sin(Ω * t)
        k1 = f(y, r(t))
        k2 = f(y .+ hs / 2 .* k1, r(t + hs / 2))
        k3 = f(y .+ hs / 2 .* k2, r(t + hs / 2))
        k4 = f(y .+ hs .* k3, r(t + hs))
        y = y .+ hs / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        i == m - 1 && (X[:, k + 1] = y[1:2])
    end
    return X
end

@testset "N4 a third-order model, a load multiplying slices 0 and 2, against RK4" begin
    pairs, reals = l4_pairs()
    (λm, φm), (λk, φk) = pairs[1], pairs[2]
    T1 = 2π / imag(λm)
    h = T1 / 400
    N = round(Int, 4T1 / h)
    Ω = 0.9 * imag(λm)
    a = 0.05
    X = [a * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
    Y = l4_rk4(a, Ω, h, N)
    err(ops) = (
        pc = parametrise(ops, spectral_pair(ops, λm, φm), [spectral_pair(ops, λk, φk)];
            master_order = 5, joint_order = 3,
            max_load_letters = 2);
        y = integrate_product(pc, h, X).obs;
        (norm(y .- Y) / norm(Y), pc))
    e, pc = err(l4_ops())
    e0, _ = err(l4_ops(; state = false))
    @info @sprintf("N4 third order (N = 2): master λ = %s, kernel λ = %s, real slaves %s; chart vs RK4 %.2e (peak %.3e); without the letter's state part in the chart %.2e; atoms %d",
        string(round(λm; sigdigits = 4)), string(round(λk; sigdigits = 4)), string(round.(
            reals; sigdigits = 3)),
        e, maximum(abs, Y), e0,
        pc.counts.atoms)
    @test SPM.model_order(l4_ops()) == 3
    @test e < 1.0e-2
    @test e < e0 / 2                                    # measured e/e0 = 0.38 (was e < e0)
end

end # module
