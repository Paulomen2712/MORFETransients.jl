# test_fit_rejected_step.jl — a trial step the records cannot be fitted at is a rejected step, not an error.
# At a real rate of −1e5 and a sample step of 0.0145 a one-letter word of the midpoint rule shrinks by e^(−725) ≈ 1e−315: its column
# is finite, but one over its norm is not, and `solve_least_squares` refuses the design (as it should). Guards: (a) `solve_least_squares` still throws;
# (b) the trial evaluation returns `nothing`; (c) a fit that is made to try that rate rejects the step and ends at the model's rates;
# (d) a residual that is not finite is rejected in a step and in the Jacobian's differences alike.
@testset "Rejected trial steps" begin
    h = 0.0145
    n = 1500
    rng = MersenneTwister(1211)
    f = repeat(randn(rng, n ÷ 30), inner = 30)                          # held over 30 samples, so the two pairs (rates ~1 and ~1.7) move
    r = [fs_tm_linear_record(f, h)]
    S = FP.sensor_weights(r)
    λt = fs_tm_eigs()
    far = complex(-1e5, 0.0)
    Z = FP._word_values([FP.WordSpec(:one, 1, far)], r[1].path, h, :midpoint)
    @test all(isfinite, Z) && norm(real.(Z)) > 0 && !isfinite(1 / norm(real.(Z)))      # the case: finite, not zero, not scalable
    @test_throws ArgumentError FP._vp(vcat(λt, far), r, S, h, :midpoint)                                     # (a)
    @test FP._vp(vcat(λt, far), r, S, h, :midpoint; trial = true) === nothing                                # (b)
    @test FP._vp(λt, r, S, h, :midpoint; trial = true)[2] ==
          FP._vp(λt, r, S, h, :midpoint)[2]               # a solvable design: the same
    # (c) from rates 3 % off, the first step after the Jacobian is replaced by one to the far real rate
    θ0 = [1.03 .* [real(λt[1]), imag(λt[1]), real(λt[2]), imag(λt[2])]; -2.0]
    calls = Ref(0)
    tried = Ref(false)
    function res(θ)
        calls[] += 1
        θ = copy(θ)
        calls[] == length(θ0) + 2 && (θ[5] = -1e5)                       # 1 start + 5 differences, then the step
        λ = [complex(θ[1], θ[2]), complex(θ[3], θ[4]), complex(θ[5], 0.0)]
        any(x -> real(x) >= 0, λ) && return nothing
        v = FP._vp(λ, r, S, h, :midpoint; trial = true)
        calls[] == length(θ0) + 2 && (tried[] = v === nothing)
        return v === nothing ? nothing : v[2]
    end
    sol = FP._lm(res, θ0)
    @test tried[] && sol.cost < 1e-12
    @test abs(complex(sol.θ[1], sol.θ[2]) - λt[1]) < 1e-5 &&
          abs(complex(sol.θ[3], sol.θ[4]) - λt[2]) < 1e-5
    # (d) (x − 1)² from 3 with a residual that is NaN below 2.5 at the first try, and a forward difference that is not finite at 3
    k = Ref(0)
    g(θ) = (k[] += 1; k[] == 2 ? [Inf, 0.0] : k[] == 4 ? [NaN, 0.0] : [θ[1] - 1, 0.0])
    s = FP._lm(g, [3.0])
    @test abs(s.θ[1] - 1) < 1e-8 && k[] > 4
end
