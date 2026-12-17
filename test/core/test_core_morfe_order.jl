# MORFE.jl models of order 1 and 3, through NthOrderModelOperators in
# second-order form (order 1: K = B₀, C = B₁, M = 0; order 3: the augmented coordinates (x, ẋ)). One additive letter, a sine
# at 0.9 of the master frequency, from rest, placed where it loads no slave (the slaves' left modes are orthogonal to it), so
# the chart needs no kernel; the master the slowest complex pair. Against RK4 of the model in its own first-order state
# (32 sub-steps per chart step), over 4 T₁ at T₁/400, to 1e-2 (the bound of test_core_nonsymmetric.jl's L3).
#   O1  three unknowns, first order: an oscillator (x₁, x₂) and a real slave x₃ that x₁² drives and that feeds back on x₂;
#   O3  two unknowns, third order: an oscillator with a first-order lag (x₁), driven by x₂² and x₂ẍ₂ (a slot that reads ẍ,
#       the velocity of the second-order form), coupled linearly into the second-order oscillator x₂, the master.
module CoreMorfeOrder

using Test, LinearAlgebra, SparseArrays
using MORFE
using MORFETransients
using MORFETransients: NthOrderModelOperators, lift_mode   # not exported

function mo_rk4(f, y0, a, Ω, h, N; m = 32)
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

function mo_chart(ops, λ, φ, a, h, N; p = 5, kernel = SpectralPair[])
    master = spectral_pair(ops, λ, lift_mode(ops, λ, φ))
    pc = parametrise(
        ops, master, kernel; master_order = p, joint_order = 3, max_load_letters = 2)
    Ω = 0.9 * imag(λ)
    X = [a * sin(Ω * (j - 1) * h / 2) for j in 1:(2N + 1)]
    return integrate_product(pc, h, X).obs, Ω
end

# O1: ẋ = A x + F(x) + e₂ X(t), F₂ = −κ₂x₁² − κ₃x₁³, F₃ = κₛx₁²; as MORFE.jl's (B₀, B₁) = (−A, I)
function mo_first(a)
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
    λ = E.values[i]
    φ = E.vectors[:, i]
    T1 = 2π / imag(λ)
    h = T1 / 400
    N = round(Int, 4T1 / h)
    y, Ω = mo_chart(ops, λ, φ, a, h, N)
    f(x, r) = A * x .+ [0.0, -κ2 * x[1]^2 - κ3 * x[1]^3 + r, κs * x[1]^2]
    Y = mo_rk4(f, zeros(3), a, Ω, h, N)
    return norm(y .- Y) / norm(Y), maximum(abs, Y),
    MORFETransients.StochasticParametrisationMethod.model_dofs(ops.sp)
end

# O3: τx⃛₁ + (1 + 2ζ₁ω₁τ)ẍ₁ + (2ζ₁ω₁ + ω₁²τ)ẋ₁ + ω₁²x₁ = −κₐx₂² − κ_b x₂ẍ₂;  ẍ₂ + 2ζ₂ω₂ẋ₂ + ω₂²x₂ + c₂₁x₁ = −κ₃x₂³ + X(t)
function mo_third(a; κa = 0.5, κb = 0.3, κ3 = 0.4, with_kernel = false,
        sensors = Matrix(1.0I, 2, 2), kinds = nothing, residual_order = 0)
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
    ops = NthOrderModelOperators(model; load = [0.0, 1.0], sensors, sensor_kinds = kinds)
    λ = complex(-ζ2 * ω2, ω2 * sqrt(1 - ζ2^2))
    φ = ComplexF64[0, 1]          # the second oscillator's pair: φ = e₂
    kernel = SpectralPair[]                                                  # x₁'s cubic: a complex pair and a real root
    if with_kernel
        r3 = eigvals([0.0 1.0 0.0; 0.0 0.0 1.0; -ω1^2 / τ -b1 / τ -b2 / τ])
        for s in (r3[findfirst(x -> imag(x) > 0, r3)],
            complex(real(r3[findfirst(x -> abs(imag(x)) < 1.0e-12, r3)])))
            push!(kernel, spectral_pair(ops, s, ComplexF64[1, -c21 / (s ^ 2 + 2ζ2 * ω2 * s + ω2 ^ 2)]))
        end
    end
    T1 = 2π / imag(λ)
    h = T1 / 400
    N = round(Int, 4T1 / h)
    if residual_order > 0                                                    # the rms of the invariance residual, T₁/100
        pc = parametrise(ops, spectral_pair(ops, λ, φ), kernel;
            master_order = residual_order, joint_order = residual_order,
            max_load_letters = residual_order, fields = true)
        return invariance_error_residual(pc, ops, 4h, [a * sin(0.9 * imag(λ) * (j - 1) * 2h)
                                                 for j in 1:(N ÷ 2 + 1)]).rms
    end
    y, Ω = mo_chart(ops, λ, φ, a, h, N; kernel)
    function f(s, r)                                                         # s = (x₁, ẋ₁, ẍ₁, x₂, ẋ₂)
        x1, v1, w1, x2, v2 = s
        w2 = -κ3 * x2^3 + r - 2ζ2 * ω2 * v2 - ω2^2 * x2 - c21 * x1
        j1 = (-κa * x2^2 - κb * x2 * w2 - b2 * w1 - b1 * v1 - ω1^2 * x1) / τ
        return [v1, w1, j1, v2, w2]
    end
    S = mo_rk4(f, zeros(5), a, Ω, h, N)
    Y = kinds === nothing ? S[[1, 4], :] :
        reshape([f(S[:, k + 1], a * sin(Ω * k * h))[5] for k in 0:N], 1, :)    # or ẍ₂
    return norm(y .- Y) / norm(Y), maximum(abs, Y),
    MORFETransients.StochasticParametrisationMethod.model_dofs(ops.sp)
end

@testset "O1 a first-order model of three unknowns" begin
    e, peak, N = mo_first(0.02)
    @info "order 1: chart against RK4 $e; peak $peak; operators of size $N (M = 0)"
    @test N == 3
    @test e < 1.0e-2
end

@testset "O3 a third-order model of two unknowns" begin
    e, peak, N = mo_third(0.02)
    @info "order 3: chart against RK4 $e; peak $peak; operators of size $N (native: the model's own unknowns)"
    @test N == 2                                                     # native order: no augmented unknowns
    @test e < 1.0e-2
end

# The error above is 1.3e-3 because two errors of the missing slaves cancel: κₐx₂² and κ_b x₂ẍ₂ drive x₁ with opposite signs
# (ẍ₂ ≈ −x₂). Here each alone, and with the slaves kept. A missing term with one letter and one master gives an error that falls by
# 2 when the load is halved (as κ_b alone does without the load's direct part in ẍ₂, `DirectPart.jl`: 1.8e-3, 8.3e-4);
# what the orders cut here falls by about 7.
@testset "O3, κₐ alone and κ_b alone" begin
    for (tag, kw) in (("κₐ alone", (; κb = 0.0)), ("κ_b alone", (; κa = 0.0)))
        e0, _, _ = mo_third(0.02; kw...)
        e1, _, _ = mo_third(0.02; kw..., with_kernel = true)
        e2, _, _ = mo_third(0.01; kw..., with_kernel = true)
        @info "order 3, $tag: no slave kept $e0, the slaves kept $e1, at half the load $e2 (ratio $(e1 / e2))"
        @test e0 < 1.0e-2
        @test e1 < e0 / 30
        @test e1 / e2 > 5
    end
end

# a reading of ẍ₂ itself: the rows of x₂ hold no x₂⃛, so ẍ₂ contains the load's rate
@testset "O3, a sensor on ẍ₂ reads the load's direct part" begin
    e, peak, _ = mo_third(0.02; with_kernel = true,
        sensors = reshape([0.0, 1.0], 2, 1), kinds = [:acceleration])
    @info "order 3, ẍ₂ read: $e (peak $peak)"
    @test e < 1.0e-4
end

# the invariance residual along the loaded record, every slave kept: joint order 2 falls as the load's cube (with the direct part missing it
# fell as its square)
@testset "O3, the residual under the load falls at the joint order" begin
    r(a) = mo_third(a; with_kernel = true, residual_order = 2)
    e = r.((0.04, 0.02))
    @info "order 3, joint order 2: residual $e, slope $(log2(e[1] / e[2]))"
    @test log2(e[1] / e[2]) > 2.8
end

# what has no meaning is refused: a product of two load rates, and a load on a row two orders below the model's
@testset "O3, refusals" begin
    B = (sparse([5.0 0.0; 0.4 1.0]), sparse([0.5 0.0; 0.0 0.04]),
        sparse([1.0 0.0; 0.0 1.0]), sparse([0.2 0.0; 0.0 0.0]))
    sq = MultilinearMap((r, u, v) -> (r[1] -= u[2] * v[2]; r), (0, 0, 2))
    λ = complex(-0.02, sqrt(1 - 0.02^2))
    build(Bs, t, load) = (
        ops = NthOrderModelOperators(NthOrderModel(Bs, (t,)); load, sensors = Matrix(1.0I, 2, 2));
        parametrise(ops, spectral_pair(ops, λ, ComplexF64[0, 1]), SpectralPair[];
            master_order = 3, joint_order = 2, max_load_letters = 1))
    @test_throws ArgumentError build(B, sq, [0.0, 1.0])
    @test build(B, sq, [1.0, 0.0]) isa ProductParametrisation                # the load on x₁'s row reaches no second derivative
    low = (B[1], B[2], sparse([1.0 0.0; 0.0 0.0]), B[4])                     # x₂'s row of first order in a model of third order
    dp = MORFETransients.StochasticParametrisationMethod._direct_part
    @test_throws ArgumentError dp(NthOrderModelOperators(
        NthOrderModel(low, (sq,)); load = [0.0, 1.0], sensors = Matrix(1.0I, 2, 2)))
    full = (B[1], B[2], B[3], sparse([0.2 0.0; 0.1 0.3]))                    # an invertible leading matrix: nothing is added
    @test dp(NthOrderModelOperators(
        NthOrderModel(full, (sq,)); load = [0.0, 1.0], sensors = Matrix(1.0I, 2, 2))) ===
          nothing
end

end # module
