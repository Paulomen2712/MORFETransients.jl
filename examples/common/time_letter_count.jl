# time_letter_count.jl: how many time letters the unsummed series of Chapter 4 would need on the thesis's meshes.
# Arithmetic on the assembled operators, no reduced model: omega_max = sqrt of the largest eigenvalue of K x = omega^2 M x,
# rho = omega_max T over one step of the full model's reference and over one master period, the letters needed about e rho. Beside it
# lambda_max, the largest |lambda_j| with the example's damping (the omega_max of an earlier draft's Appendix A, not in the thesis:
# max_j |lambda_j|), and nu_K, the largest |lambda_j - lambda_gamma| over the kept slaves and the monomials |gamma| <= joint order - 1.
#
#   julia --project="$EX" time_letter_count.jl example=arch|tower|blade out=<folder>     one row: <out>/time_letter_count_<example>.csv
using LinearAlgebra, SparseArrays, Printf, Arpack
const ARG = Dict(String(split(a, "=")[1]) => String(split(a, "="; limit = 2)[2])
for a in ARGS)
const EXAMPLE = ARG["example"];
const OUTC = ARG["out"]
module FigureMetrics end                                                   # the blade's set-up loads its logging file unless this exists
include(joinpath(@__DIR__, "..", EXAMPLE, "model.jl"))
logline(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))

# mass, stiffness, damping (alpha, beta), frequencies of the needed modes, masters, kept slaves, period, reference steps per period
function pieces()
    if EXAMPLE == "arch"
        A = arch_model()
        α = A.S["alpha"][1]
        ω3, ω4 = A.omega[3], A.omega[4]
        β = 2α / (ω4^2 - ω3^2)
        return (; K = A.model.K, M = A.model.M, α = α - β * ω3^2, β, ω = A.omega,
            masters = [3, 4, 8], kept = [12, 15, 21, 25, 29, 30],
            T = T1, unit = "ms", npt = 1600,
            step = "T1/1600, the reference of the thesis's table (Rayleigh damping)")
    elseif EXAMPLE == "tower"
        S = ball_setup()
        return (; S.K, S.M, S.α, S.β, ω = S.ωs, masters = [1, 3],
            kept = [6, 9, 12, 14, 18, 19, 23, 8, 15, 24],
            T = S.T1, unit = "ms", npt = 1600,
            step = "T1/1600, the reference of the thesis's table")
    else
        S = nm_setup(; neig = 28)
        ω = [sqrt(dot(S.Φ[:, j], S.K * S.Φ[:, j]) / dot(S.Φ[:, j], S.M * S.Φ[:, j]))
             for j in 1:28]
        return (; S.K, S.M, S.α, β = 0.0, ω, masters = [1, 3, 2],
            kept = [5, 6, 7, 8, 23, 26], T = S.T1, unit = "s", npt = 800,
            step = "T1/800, the reference of the thesis's table (T1/3200 on the shortest pulse)")
    end
end

function largest(K, M)                                                      # (omega_max, method)
    Ks = Symmetric((K + K') / 2)
    Ms = Symmetric((M + M') / 2)
    t = time()
    n = size(K, 1)
    v0 = collect(range(1.0, 2.0; length = n)) .* (-1) .^ (1:n)
    F = try
        cholesky(Ms)
    catch
        logline("the mass matrix is NOT positive definite: LU")
        lu(sparse(Ms))
    end
    x = v0
    r = 0.0
    for k in 1:60
        x = F \ (Ks * x)
        x ./= sqrt(abs(dot(x, Ms * x)))
        r = dot(x, Ks * x)
    end
    logline(@sprintf("power iteration, 60 steps: omega >= %.8g (%.1f s)", sqrt(abs(r)),
        time() - t))
    power = sqrt(abs(r))
    try
        λ, _, nconv = eigs(sparse(Ks), sparse(Ms); nev = 1, which = :LM,
            v0, ncv = 40, tol = 1e-8, maxiter = 2000)
        nconv >= 1 || error("no convergence")
        w = sqrt(abs(real(λ[1])))
        logline(@sprintf("Arpack: lambda = %.8g, omega_max = %.8g (%.1f s)", real(λ[1]), w,
            time() - t))
        return w, power, "Arpack"
    catch e
        logline("Arpack: ", e, "; the power iteration's value is a lower bound")
        return power, power, "power iteration (lower bound)"
    end
end
eig(ω, α, β) = (c = α + β * ω^2; s = sqrt(complex(c^2 / 4 - ω^2)); (-c / 2 + s, -c / 2 - s))
function exponents(n, d)
    n == 0 ? [Int[]] : [vcat(k, r) for k in 0:d for r in exponents(n - 1, d - k)]
end

t0 = time();
P = pieces();
logline(@sprintf("%s: %d unknowns, T = %.8g %s; loaded in %.0f s",
    EXAMPLE, size(P.K, 1), P.T, P.unit, time() - t0))
wmax, wpow, how = largest(P.K, P.M)
lmax = maximum(abs, eig(wmax, P.α, P.β))
lm = reduce(vcat, [collect(eig(P.ω[i], P.α, P.β)) for i in P.masters])
best = (0.0, 0, Int[])
for j in P.kept, l in eig(P.ω[j], P.α, P.β), g in exponents(length(lm), 2)
    r = abs(l - sum(g .* lm))
    r > best[1] && (global best = (r, j, g))
end
nu = best[1];
h = P.T / P.npt
logline(@sprintf("omega_max %.6g, lambda_max %.6g, nu_K %.6g per %s at slave FE %d, gamma %s",
    wmax, lmax, nu, P.unit, best[2], join(best[3], " ")))
open(joinpath(OUTC, "time_letter_count_$(EXAMPLE).csv"), "w") do io
    println(io,
        "example,unknowns,unit,omega_max,omega_max_method,omega_max_power_iteration,alpha,beta,lambda_max,nu_K,nu_K_slave_fe,master_period,reference_steps_per_period,reference_step,rho_step,rho_period,e_rho_step,e_rho_period,rho_step_lambda_max,rho_period_lambda_max,nuK_step,nuK_period,e_nuK_step,e_nuK_period,note")
    println(io,
        join(
            [EXAMPLE, size(P.K, 1), P.unit, wmax, how, wpow, P.α, P.β, lmax, nu,
                best[2], P.T, P.npt, h, wmax * h, wmax * P.T, ℯ * wmax * h, ℯ * wmax * P.T,
                lmax * h, lmax * P.T, nu * h, nu * P.T, ℯ * nu * h,
                ℯ * nu * P.T, "\"" * P.step * "\""],
            ","))
end
logline("done")
