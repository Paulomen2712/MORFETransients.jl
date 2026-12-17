# brownian_step.jl (chains): one step of the one-letter convolutions under a Brownian driver. The six-mass
# chain of chain_blocks.jl (masters the lowest pair, the five others kept; master and joint order 3, two letters). Over one step h from
# rest the increment of the driver and of each one-letter convolution, dY = mu Y dt + b dB, are jointly Gaussian with the covariance
# Q = int_0^h e^{As} b b' e^{A's} ds, A the diagonal of the rates and 0 for the driver, written as a real system (real and imaginary
# parts). Q is computed here by Gauss-Legendre quadrature, not with the package's closed form; the sample is `draws` calls of the
# package's integrate_product_noise with one step each. Also printed: the variance a step would give with the driver's rate held
# constant at dB/h, over the exact one (no draw).
#   julia --project="$EX" brownian_step.jl out=<folder> draws=100000     writes brownian_step.csv (per step size, every entry of Q)
module Blocks
include(joinpath(@__DIR__, "chain_blocks.jl"))
end
using MORFETransients, LinearAlgebra, SparseArrays, Printf, Random
using MORFETransients.OnlineIntegration: BrownianSampler, integrate_product_noise
kwb = Dict(split(a, "="; limit = 2) for a in ARGS)

function gauss(n)                                                  # nodes and weights on [0, 1] (Golub-Welsch)
    b = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
    E = eigen(SymTridiagonal(zeros(n), b))
    return (E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2
end
function step_check(draws, out)
    M, C, K, κ3 = Blocks.chain_matrices()
    n = 6
    g = zeros(n)
    g[n] = 1.0
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = κ3 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(
        sparse(M), sparse(C), sparse(K); force2 = (u, v) -> zeros(ComplexF64, n),
        force3 = f3, load = g, sensors = Matrix{Float64}(I, n, n))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    master = spectral_pair(ops, Φ[:, 1])
    kernel = [spectral_pair(ops, Φ[:, j]) for j in 2:n]
    pc = parametrise(
        ops, master, kernel; master_order = 3, joint_order = 3, max_load_letters = 2)
    T = 2π / abs(imag(master.λ))
    open(joinpath(out, "brownian_step.csv"), "w") do io
        println(io,
            "# six-mass chain, one Brownian step from rest: covariance of (dB, Re and Im of each one-letter convolution), sampled with the package ($draws draws, MersenneTwister(20261209)) and by quadrature; brownian_step.jl")
        println(io, "steps_per_period,i,j,name_i,name_j,exact,sample,deviation_over_std_product")
        for div in (400, 50)
            h = T / div
            s = BrownianSampler(pc, h)
            ia = s.ia
            m = length(ia)
            μ = pc.rates[ia]
            b = [pc.drive[1][1, a] for a in ia]
            names = vcat("dB", vec([("Re Z$i", "Im Z$i")[c] for c in 1:2, i in 1:m]))
            d = 1 + 2m
            x, w = gauss(30)
            Q = zeros(d, d)
            for (xk, wk) in zip(x, w)
                v = [1.0;
                     vec([(real, imag)[c](b[i] * exp(μ[i] * h * xk)) for c in 1:2, i in 1:m])]
                Q .+= (wk * h) .* (v * v')
            end
            rng = MersenneTwister(20261209)
            S = zeros(d, d)
            mean_ = zeros(d)
            t = @elapsed for k in 1:draws
                o = integrate_product_noise(pc, h, 1, rng; sampler = s)
                Y = o.Y
                v = [o.dB[1, 1]; vec([(real, imag)[c](Y[ia[i]]) for c in 1:2, i in 1:m])]
                mean_ .+= v ./ draws
                S .+= (v * v') ./ draws
            end
            sd = sqrt.(diag(Q))
            Δ = (S .- Q) ./ (sd * sd')
            k = argmax(abs.(Δ))
            dd = argmax(abs.(diag(Δ)))
            expect = [sqrt(1 + (Q[i, j] / (sd[i] * sd[j]))^2) / sqrt(draws)
                      for i in 1:d, j in 1:d]
            say(@sprintf("T/%d: %d one-letter convolutions, |mu h| up to %.3f; %d draws in %.0f s",
                div, m, maximum(abs, μ) * h, draws, t))
            say(@sprintf("  largest deviation of the covariance over the standard deviations %.3e at (%s, %s); largest of a variance %.3e at %s; largest of a mean %.3e standard deviations",
                abs(Δ[k]), names[k[1]], names[k[2]], abs(Δ[dd, dd]),
                names[dd], maximum(abs, mean_ ./ sd)))
            say(@sprintf("  expected sampling error 1/sqrt(draws) = %.3e, up to sqrt(2) times that for a variance; largest deviation over its own sampling error %.2f of %d entries",
                1 / sqrt(draws), maximum(abs.(Δ) ./ expect), d * (d + 1) ÷ 2))
            φ(z) = (exp(z * h) - 1) / z
            ρ = [abs2(φ(μ[i])) / h / real(φ(2real(μ[i]) + 0im)) for i in 1:m]
            say(@sprintf("  with the driver's rate held over the step the variance of a convolution, |.|^2, would be %.6f to %.6f of the exact one",
                minimum(ρ), maximum(ρ)))
            for i in 1:d, j in i:d

                println(io, "$div,$i,$j,$(names[i]),$(names[j]),$(Q[i, j]),$(S[i, j]),$(Δ[i, j])")
            end
        end
    end
    say("done")
end
say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
BLAS.set_num_threads(1);
step_check(parse(Int, get(kwb, "draws", "100000")), mkpath(kwb["out"]))
