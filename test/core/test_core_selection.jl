# The two selection rules, R1 and R2, on the two masses of Example 3.1 (m = 1, k_g = 10,
# k_c = 5, c = 0.06, κ = 55 on mass 1, one letter on mass 1), a sine load near the master over ten master periods.
#   S1  R1: the ratio equals the hand computation from product_range_ratios' sensor groups (running rms over one period, max);
#       the choice follows the threshold (a threshold above / below r flips it);
#   S2  R2: the residuals are the candidates' own invariance_error_residual rel_rms; the choice is the smallest; a candidate without
#       fields cannot be picked; without ops the residual is missing.
module CoreSelection

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients.OnlineIntegration: selection_rules, product_range_ratios

function tm(letters; fields = true)
    K = [15.0 -5.0; -5.0 15.0]
    M = Matrix(1.0I, 2, 2)
    C = 0.06 .* M
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    kernel = letters == 0 ? SpectralPair[] : [spectral_pair(ops, Φ[:, 2])]
    return ops,
    parametrise(ops, spectral_pair(ops, Φ[:, 1]), kernel; master_order = 3,
        joint_order = 3, max_load_letters = letters,
        fields)
end

@testset "selection rules R1 and R2 on the two masses" begin
    ops, p2 = tm(2)
    _, p1 = tm(1)
    _, p0 = tm(0)
    T = 2π / sqrt(10)
    h = T / 200
    N = 2000
    X = [0.3 * sin(1.1 * (j - 1) * h / 2) for j in 1:(2N + 1)]
    S = selection_rules((; two = p2, one = p1, projected = p0), h, X; ops, every = 4)
    @testset "S1 R1" begin
        R = product_range_ratios(p2, h, X; sensors = [1])
        n1 = R.norms.letter_sensor[:, 2]
        n2 = R.norms.letter_sensor[:, 3]
        w = round(Int, S.letters.period / h)
        rr = [sqrt(sum(abs2, n2[(k - w + 1):k]) / w) /
              sqrt(sum(abs2, n1[(k - w + 1):k]) / w) for k in w:length(n1)]
        @info "R1: r = $(S.letters.r) at t = $(S.letters.at) (period $(S.letters.period), window $w); choice $(S.letters.choice)"
        @test isapprox(S.letters.r, maximum(rr); rtol = 1e-10)
        @test isapprox(S.letters.period, T; rtol = 0.05)                     # the damped master's period
        @test S.letters.choice == (S.letters.r <= 0.31 ? :two : :one)
        @test selection_rules((; two = p2), h, X; threshold = 2S.letters.r).choices.R1 ==
              :two
        @test selection_rules((; two = p2), h, X; threshold = S.letters.r / 2).choices.R1 ==
              :one
    end
    @testset "S2 R2" begin
        rel = S.residual.rel_rms
        @info "R2: rel_rms two $(rel.two), one $(rel.one), projected $(rel.projected); choice $(S.residual.choice)"
        @test rel.two ≈ invariance_error_residual(p2, ops, h, X; every = 4).rel_rms
        @test S.residual.choice ==
              (:two, :one, :projected)[argmin([rel.two, rel.one, rel.projected])]
        _, q1 = tm(1; fields = false)
        Sb = selection_rules((; two = p2, one = q1), h, X; ops, every = 4)
        @test Sb.residual.rel_rms.one == Inf && Sb.residual.choice == :two &&
              !isempty(Sb.residual.notes)
        @test selection_rules((; two = p2), h, X).residual === missing
    end
end

end # module
