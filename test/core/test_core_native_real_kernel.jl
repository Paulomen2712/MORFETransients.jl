# The native order-p build with real eigenvalues in the
# kernel. A real kernel entry is one factor, its own conjugate.
#   N3   O1 and O3 of test_core_morfe_order.jl (the same models and records: a sine at 0.9 of the master frequency from rest,
#        4 T₁ at T₁/400, against RK4 with 32 sub-steps) with their slaves in the kernel: O1 its real slave (λ = −α), the error
#        must fall 3× below the kernel-free chart's (3.6e-3); O3 the lag oscillator's complex pair and its real root: exact on
#        the linear model with a load on x₁ (only with the real root), 30× better where x₂² drives the lag oscillator, and, with
#        x₂ẍ₂ too, the load's direct part in ẍ₂ (see below).
#   N3b  the structure: the real entry is its own conjugate (one kernel entry, real rates on self-conjugate elements), and a
#        kernel of complex pairs only builds the same chart as before (kconj, depth and levels by the old formula).
module CoreNativeRealKernel

using Test, LinearAlgebra, SparseArrays, Printf
using MORFE
using MORFETransients
using MORFETransients: NthOrderModelOperators
const SPM = MORFETransients.StochasticParametrisationMethod

function rk_rk4(f, y0, a, Ω, h, N; m = 32)
    y = copy(y0)
    Y = zeros(length(y0), N + 1)
    Y[:, 1] = y
    hs = h / m
    for k in 1:N, j in 0:(m - 1)

        t = (k - 1) * h + j * hs
        r(t) = a * sin(Ω * t)
        k1 = f(y, r(t))
        k2 = f(y .+ hs / 2 .* k1, r(t + hs / 2))
        k3 = f(y .+ hs / 2 .* k2, r(t + hs / 2))
        k4 = f(y .+ hs .* k3, r(t + hs))
        y = y .+ hs / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        j == m - 1 && (Y[:, k + 1] = y)
    end
    return Y
end
function rk_chart(ops, master, kernel, a, h, N; p = 5)
    pc = parametrise(
        ops, master, kernel; master_order = p, joint_order = 3, max_load_letters = 2)
    Ω = 0.9 * imag(master.λ)
    X = [a * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
    return integrate_product(pc, h, X).obs, Ω, pc
end

# O1 (test_core_morfe_order.jl): ẋ = A x + F(x) + e₂ X(t); the real slave x₃ (λ = −α)
function rk_first(a, with_kernel::Bool)
    ω, c, b, α, κ2, κ3, κs = 1.0, 0.02, 0.3, 0.7, 0.3, 0.5, 0.4
    A = [0.0 1.0 0.0; -ω^2 -c b; 0.0 0.0 -α]
    t2 = MultilinearMap(
        (r, u, v) -> (
            r[2] -= κ2 * u[1] * v[1]; r[3] += κs * u[1] * v[1]; r), (2,))
    t3 = MultilinearMap((r, u, v, w) -> (r[2] -= κ3 * u[1] * v[1] * w[1]; r), (3,))
    model = NthOrderModel((sparse(-A), sparse(1.0I, 3, 3)), (t2, t3))
    ops = NthOrderModelOperators(model; load = [0.0, 1.0, 0.0], sensors = Matrix(1.0I, 3, 3))
    E = eigen(A)
    i = argmin([imag(x) > 0 ? abs(x) : Inf for x in E.values])
    master = spectral_pair(ops, E.values[i], E.vectors[:, i])
    ir = argmin(abs.(E.values .+ α))
    kernel = with_kernel ?
             SpectralPair[spectral_pair(ops, real(E.values[ir]), E.vectors[:, ir])] :
             SpectralPair[]
    T1 = 2π / imag(master.λ)
    h = T1 / 400
    N = round(Int, 4T1 / h)
    y, Ω, pc = rk_chart(ops, master, kernel, a, h, N)
    f(x, r) = A * x .+ [0.0, -κ2 * x[1]^2 - κ3 * x[1]^3 + r, κs * x[1]^2]
    Y = rk_rk4(f, zeros(3), a, Ω, h, N)
    return norm(y .- Y) / norm(Y), pc, kernel
end

# O3 (test_core_morfe_order.jl): τx⃛₁ + b₂ẍ₁ + b₁ẋ₁ + ω₁²x₁ = −κₐx₂² − κ_b x₂ẍ₂;  ẍ₂ + 2ζ₂ω₂ẋ₂ + ω₂²x₂ + c₂₁x₁ = −κ₃x₂³ + X(t)
function rk_third(a, which::Symbol; κa = 0.5, κb = 0.3, κ3 = 0.4, g1 = 0.0)
    ω1, ζ1, τ, ω2, ζ2, c21 = 2.3, 0.03, 0.2, 1.0, 0.02, 0.4
    b2, b1 = 1 + 2ζ1 * ω1 * τ, 2ζ1 * ω1 + ω1^2 * τ
    B0 = [ω1^2 0.0; c21 ω2^2]
    B1 = diagm([b1, 2ζ2 * ω2])
    B2 = diagm([b2, 1.0])
    B3 = diagm([τ, 0.0])
    t2 = MultilinearMap((r, u, v) -> (r[1] -= κa * u[2] * v[2]; r), (2, 0, 0))
    tv = MultilinearMap((r, u, w) -> (r[1] -= κb * u[2] * w[2]; r), (1, 0, 1))
    t3 = MultilinearMap((r, u, v, w) -> (r[2] -= κ3 * u[2] * v[2] * w[2]; r), (3, 0, 0))
    model = NthOrderModel((sparse(B0), sparse(B1), sparse(B2), sparse(B3)), (t2, tv, t3))
    ops = NthOrderModelOperators(model; load = [g1, 1.0], sensors = Matrix(1.0I, 2, 2))
    λm = complex(-ζ2 * ω2, ω2 * sqrt(1 - ζ2^2))
    master = spectral_pair(ops, λm, ComplexF64[0, 1])
    r3 = eigvals([0.0 1.0 0.0; 0.0 0.0 1.0; -ω1^2 / τ -b1 / τ -b2 / τ])             # x₁'s cubic: a complex pair and a real root
    φ1(s) = ComplexF64[1, -c21 / (s ^ 2 + 2ζ2 * ω2 * s + ω2 ^ 2)]
    λk = r3[findfirst(x -> imag(x) > 0, r3)]
    λr = real(r3[findfirst(x -> abs(imag(x)) < 1.0e-12, r3)])
    kp = spectral_pair(ops, λk, φ1(λk))
    kr = spectral_pair(ops, λr, φ1(λr))
    kernel = which === :none ? SpectralPair[] : which === :pair ? [kp] : [kp, kr]
    T1 = 2π / imag(λm)
    h = T1 / 400
    N = round(Int, 4T1 / h)
    y, Ω, pc = rk_chart(ops, master, kernel, a, h, N)
    function f(s, r)                                                         # s = (x₁, ẋ₁, ẍ₁, x₂, ẋ₂)
        x1, v1, w1, x2, v2 = s
        w2 = -κ3 * x2^3 + r - 2ζ2 * ω2 * v2 - ω2^2 * x2 - c21 * x1
        j1 = (-κa * x2^2 - κb * x2 * w2 + g1 * r - b2 * w1 - b1 * v1 - ω1^2 * x1) / τ
        return [v1, w1, j1, v2, w2]
    end
    Y = rk_rk4(f, zeros(5), a, Ω, h, N)[[1, 4], :]
    return norm(y .- Y) / norm(Y), pc, kernel
end

@testset "N3 O1: the real slave in the kernel" begin
    e0, _, _ = rk_first(0.02, false)
    e1, pc, kern = rk_first(0.02, true)
    @info @sprintf("N3 O1: chart against RK4, no kernel %.3e, the real slave (λ = %.3f) in the kernel %.3e (%.1f×); atoms %d",
        e0, real(kern[1].λ), e1, e0 / e1, pc.counts.atoms)
    @test imag(kern[1].λ) == 0 && all(x -> imag(x) == 0, kern[1].φ)
    @test e1 < e0 / 3
end

# O3: x₂'s row has no B₃ entry, so x₂'s slice 2 (ẍ₂) is x₂'s top derivative and carries the
# letter's load directly (ẍ₂ = Ẋ − …, as RK4's w2). `DirectPart.jl` adds that direct part; without it a term that
# reads ẍ₂ (κ_b x₂ẍ₂) misses κ_b x₂Ẋ, a letter × master term: a floor of 1.6e-3 with any kernel. Without a
# kernel the κₐ and κ_b errors are the missing slave's and nearly cancel, so each is asserted alone in test_core_morfe_order.jl.
@testset "N3 O3: the lag oscillator's pair and its real root in the kernel" begin
    lin = (κa = 0.0, κb = 0.0, κ3 = 0.0, g1 = 1.0)                  # linear, a load on x₁ too: the real root carries a share
    eN, _, _ = rk_third(0.02, :none; lin...)
    eP, _, _ = rk_third(0.02, :pair; lin...)
    eB, pcB, kern = rk_third(0.02, :both; lin...)
    @info @sprintf("N3 O3 linear, load on x₁ and x₂: no kernel %.2e, the pair %.2e, the pair and the real root (λ = %.3f) %.2e (atoms %d)",
        eN, eP, real(kern[2].λ), eB, pcB.counts.atoms)
    @test eB < 1.0e-7 && eP > 1.0e3 * eB                             # exact only with the real root in the kernel
    sq = (κa = 0.5, κb = 0.0, κ3 = 0.0, g1 = 0.0)                    # x₂² drives the lag oscillator
    qN, _, _ = rk_third(0.02, :none; sq...)
    qB, _, _ = rk_third(0.02, :both; sq...)
    @info @sprintf("N3 O3 x₂² only: no kernel %.2e, the full kernel %.2e (%.0f×)", qN, qB,
        qN / qB)
    @test qB < qN / 30
    e0, _, _ = rk_third(0.02, :none)
    e1, _, _ = rk_third(0.02, :both)
    @info @sprintf("N3 O3 all terms, load on x₂ (the 17 Nov model): no kernel %.2e, the full kernel %.2e (with the letter's direct part in ẍ₂)",
        e0, e1)
    @test e1 < e0 / 3
    @test e1 < 1.0e-4
end

@testset "N3b a real kernel entry is its own conjugate; pairs build as before" begin
    _, pc, kern = rk_first(0.02, true)
    # the atoms of the self-conjugate elements (γ = conj γ) on the real entry have real rates
    selfc = [a
             for a in eachindex(pc.rates)
             if (e = pc.atom_element[a]; e[2:end] == reverse(e[2:end]))]
    @test !isempty(selfc) && all(a -> imag(pc.rates[a]) == 0, selfc)
    @test_throws ArgumentError parametrise(
        NthOrderModelOperators(
            NthOrderModel((sparse([1.0 0; 0 2]), sparse(1.0I, 2, 2)),
                (MultilinearMap((r, u, v) -> (r[1] -= u[1] * v[1]; r), (2,)),));
            load = [1.0, 0.0],
            sensors = Matrix(1.0I, 2, 2)),
        SpectralPair(-1.0, ComplexF64[1, 0]), SpectralPair[]; master_order = 3, joint_order = 1, max_load_letters = 0)
end

end # module
