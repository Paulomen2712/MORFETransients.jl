# Where a sharp hit sits in the full model and in the reduced model, on the two masses of
# Example 3.1 (m = 1, k_g = 10, k_c = 5, c = 0.06, κ = 55 on mass 1), one hit of size I on mass 1 at the step boundary t₀ = k₀h.
#   The truth: the two masses by RK4 at h/64 with the exact velocity jump I at t₀ (and, for the reading, at t₀ ± h/2).
#   H1  the reduced model's hit (ImpactTrain at step k₀) sits at t₀: its error against the truth at t₀ is the model's own error, far
#       below its error against the truth at t₀ ± h/2;
#   H2  the full model by the implicit midpoint rule (NewtonMidpoint) with the hit given as a force I/h over one step puts the
#       hit at that step's MIDDLE (t₀ + h/2 for the step after t₀): half a step from the reduced model's;
#   H3  the full model with the hit as a kick at the step's start (`kick`, the fix) puts it at t₀, the reduced model's instant.
module CoreHitInstant

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients
using MORFETransients: NewtonMidpoint, newton_midpoint_step!   # not exported
using MORFETransients.FullOrderReference: NewtonMidpoint, newton_midpoint_step!

const K = [15.0 -5.0; -5.0 15.0]
const M = Matrix(1.0I, 2, 2)
const C = 0.06 .* M
fnl(x, κ) = [-κ * x[1]^3, 0.0]                                           # right-hand side force (F(x) of NewtonMidpoint)
function truth(T, h, t0, I, κ; sub = 64)
    hs = h / sub
    n = round(Int, T / hs)
    y = zeros(4)
    out = zeros(round(Int, T / h) + 1)
    out[1] = 0.0
    f(y) = (x = y[1:2]; v = y[3:4]; vcat(v, M \ (fnl(x, κ) .- K * x .- C * v)))
    kh = round(Int, t0 / hs)
    for j in 1:n
        (j - 1) == kh && (y[3] += I)                                         # the jump at t₀ (a multiple of hs)
        k1 = f(y)
        k2 = f(y .+ hs / 2 .* k1)
        k3 = f(y .+ hs / 2 .* k2)
        k4 = f(y .+ hs .* k3)
        y .+= hs / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
        j % sub == 0 && (out[j ÷ sub + 1] = y[1])
    end
    return out
end
rel(a, b) = norm(a .- b) / norm(b)

function instants(κ)
    T1 = 2π / sqrt(10)
    h = T1 / 400
    N = 1600
    k0 = 200
    t0 = k0 * h
    I = 0.3
    T = N * h
    y0 = truth(T, h, t0, I, κ)
    ym = truth(T, h, t0 - h / 2, I, κ)
    yp = truth(T, h, t0 + h / 2, I, κ)
    # the reduced model: the order-5 parametrisation, the slave pair in the kernel, the letter on mass 1
    ops = SparseModelOperators(
        sparse(M), sparse(C), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2),
        force3 = (u, v, w) -> (y = zeros(ComplexF64, 2); y[1] = κ * u[1] * v[1] * w[1]; y), load = [
            1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])];
        master_order = 5, joint_order = 3, max_load_letters = 2)
    yr = real.(integrate_product(pc, h, zeros(2N + 1), ImpactTrain([k0], [1], [I])).obs[1, :])
    force!(f, x) = (f .= fnl(x, κ))
    tangent(x) = sparse(K .- [-3κ * x[1]^2 0.0; 0.0 0.0])
    function full(mode)
        W = NewtonMidpoint(sparse(M), sparse(C), sparse(K); force!, tangent, h, tol = 1e-12)
        x = zeros(2)
        v = zeros(2)
        out = zeros(N + 1)
        for k in 1:N                                                         # step k: t_{k-1} → t_k
            if mode === :force && k == k0 + 1
                newton_midpoint_step!(x, v, W; fext = [I / h, 0.0])             # the hit as a force over the step after t₀
            elseif mode === :kick && k == k0 + 1
                newton_midpoint_step!(x, v, W; kick = [I, 0.0])                 # the hit as a kick at the step's start, t₀
            else
                newton_midpoint_step!(x, v, W)
            end
            out[k + 1] = x[1]
        end
        return out
    end
    yf = full(:force)
    yk = full(:kick)
    w = (k0 + 1):(N + 1)                                                    # three master periods after the hit
    e(y) = (rel(y[w], y0[w]), rel(y[w], ym[w]), rel(y[w], yp[w]))
    er, ef, ek = e(yr), e(yf), e(yk)
    println(@sprintf("C4 κ = %g: against the truth with the jump at t0 / t0 - h/2 / t0 + h/2: reduced %.2e / %.2e / %.2e; full (force over a step) %.2e / %.2e / %.2e; full (kick) %.2e / %.2e / %.2e; full(kick) vs reduced %.2e, full(force) vs reduced %.2e",
        κ, er..., ef..., ek..., rel(yk[w], yr[w]), rel(yf[w], yr[w])))
    return er, ef, ek, rel(yk[w], yr[w]), rel(yf[w], yr[w])
end

@testset "a sharp hit: the same instant in the full and the reduced model" begin
    en, efn, ekn, _, _ = instants(55.0)                                    # the nonlinear case (the reduced model's own error is of the offset's size)
    er, ef, ek, dk, df = instants(0.0)                                     # the linear case: the reduced model exact up to its stepping
    @testset "H1 reduced at t0" begin
        @test er[1] < er[2] / 3 && er[1] < er[3] / 3
    end
    @testset "H2 full (force over the step) at the step's middle" begin
        @test ef[3] < ef[1] / 3                                             # it sits at t₀ + h/2, not at t₀
    end
    @testset "H3 full (kick) at t0" begin
        @test ek[1] < ek[2] / 3 && ek[1] < ek[3] / 3
        @test dk < df / 3                                                   # the two models now agree to their own errors
    end
    @testset "H4 the nonlinear case (κ = 55): the same instants" begin       # (step 0: 5.96e-3 / 1.35e-2 / 7.50e-3; 9.55e-3 / 4.69e-4; 4.65e-4 / 9.55e-3 / 8.81e-3)
        @test en[1] < en[2] / 2 && en[1] < en[3]                            # the reduced model at t0
        @test efn[3] < efn[1] / 3                                           # the full model, force over the step, at t0 + h/2
        @test ekn[1] < ekn[2] / 3 && ekn[1] < ekn[3] / 3                    # the full model, kick, at t0
    end
end

end # module
