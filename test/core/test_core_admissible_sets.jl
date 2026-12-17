# The set condition as the screen's function: the horizon, the admissible sets, the pair test as an option.
#   A1  the arch's control: FE 3 / 3,8 / 3,12 / 3,15 give 0, 12, 24, 36; the horizon of the three is 1 / worst rate in master periods;
#   A2  the blade, Rayleigh by the arch's rule, q 3: {1} and {1,2,3} admissible, no two-master set; admissible_sets lists exactly them;
#   A3  admissible_sets agrees with decay_condition on every prefix of a random damped family, q 2..5, one and two letters;
#   A4  master_rule: decay = :pair is the default and flags as before; decay = :set adds no pair by (c), keeps the ranking unsorted by
#       flags, and returns set_condition and admissible; the pre-build screen carries the same condition and its warning the horizon.
module CoreAdmissibleSets

using Test, LinearAlgebra, SparseArrays, Logging, Random
using MORFETransients
using MORFETransients: admissible_sets, decay_condition, master_rule, resonance_screen   # not exported

@testset "admissible master sets" begin
    κ = (3, 1.0, 1.0),
    (4, 3.0, 1.6311), (8, 19.0737, 3.997), (12, 66.22, 7.398), (15, 170.1, 11.771),
    (21, 363.8, 17.0), (25, 687.8, 22.9), (29, 1032.7, 27.4), (30, 1189.4, 29.1)
    λ = Dict(f => complex(-0.0178 * k, 1.78 * w) for (f, k, w) in κ)
    ids = [f for (f, _, _) in κ if f != 3]
    for (Ms, n) in (([3], 0), ([3, 8], 12), ([3, 12], 24), ([3, 15], 36))
        S = [f for f in ids if !(f in Ms)]
        d = decay_condition([λ[f] for f in Ms], [λ[f] for f in S]; joint_order = 3)
        @test d.admissible == (n == 0)                   # (the count n itself: D3 of test_core_decay_condition.jl, same calls)
        n == 0 ? (@test d.horizon == Inf) :
        (@test isapprox(d.horizon_periods, 1 / d.worst_rate * 1.78 / 2π; rtol = 1e-12) &&
               S[d.worst_slave] == 4)
        n == 0 || @test occursin("z2", d.worst_text)
    end
    sets = admissible_sets(λ[3], [λ[f] for f in ids]; joint_order = 3)
    @test [ids[s] for s in sets][1:4] == [Int[], [4], [4, 8], [4, 8, 12]]
    # the blade by the arch's rule: κ_j = 1 + 2 (ω_j² − ω_1²)/(ω_2² − ω_1²)
    w = [2.82202, 3.4846, 12.8876, 16.4717, 23.301, 27.3749, 35.1341]
    k = [1 + 2 * (x^2 - 1) / (w[1]^2 - 1) for x in w]
    c = [complex(-0.03629 * kk, 72.586 * ww) for (kk, ww) in zip(k, w)]
    f1 = complex(-0.03629, 72.586)
    @test admissible_sets(f1, c; joint_order = 3, max_added = 2) == [Int[], [1, 2]]
    for a in 1:7
        @test !decay_condition([f1, c[a]], [c[j] for j in 1:7 if j != a]; joint_order = 3).admissible
    end
    rng = MersenneTwister(3)
    for t in 1:12
        cc = [complex(-exp(4rand(rng)) * 0.01, 1 + j) for j in 1:5]
        ff = complex(-0.01, 1.0)
        for q in 2:5, L in 1:2

            got = admissible_sets(ff, cc; joint_order = q, max_load_letters = L)
            o = sortperm(cc; by = real, rev = true)
            for kk in 0:5
                add = o[1:kk]
                rest = [i for i in 1:5 if !(i in add)]
                @test (add in got) ==
                      decay_condition(vcat(ff, cc[add]), cc[rest]; joint_order = q, max_load_letters = L).admissible
            end
        end
    end
    @test admissible_sets(f1, [f1 + 1im, f1 + 2im]; joint_order = 3, max_added = 1) == []            # equal rates: never admissible
    # levels: a slave outside the level of every letter carries no word
    d = decay_condition([λ[3], λ[8]], [λ[4], λ[12]]; joint_order = 3, levels = [[2], [2]])
    @test d.count == 0
end

@testset "the rule and the screen" begin
    n = 5
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 10.0
        i < n && (K[i, i] += 10.0; K[i, i + 1] -= 10.0; K[i + 1, i] -= 10.0)
    end
    M = Matrix(1.0I, n, n)
    C = 0.06 .* M
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 30.0 * u[1] * v[1] * w[1]; y)
    f2(u, v) = (y = zeros(ComplexF64, n); y[1] = u[1] * v[1]; y)
    load = zeros(n)
    load[1] = 1.0
    S = zeros(n, 1)
    S[n, 1] = 1.0
    ops = SparseModelOperators(
        sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3, load, sensors = S)
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    P = [spectral_pair(ops, Φ[:, j]) for j in 1:n]
    r = master_rule(ops, P[1], P[2:end]; master_order = 3, joint_order = 3)
    @test r.all_flagged && isempty(r.added)
    @test !r.set_condition.admissible && r.set_condition.horizon < Inf
    @test length(r.admissible) == 1 && length(only(r.admissible)) == n - 1      # equal rates: only the set without any slave left
    rs = master_rule(ops, P[1], P[2:end]; master_order = 3, joint_order = 3, decay = :set)
    @test isempty(rs.added) && rs.ranking == r.ranking && rs.admissible == r.admissible
    @test_throws ArgumentError master_rule(
        ops, P[1], P[2:end]; master_order = 3, joint_order = 3, decay = :other)
    sc = resonance_screen(
        ops, P[1], P[2:3]; master_order = 3, joint_order = 3, max_load_letters = 2)
    @test sc.decay.count == length(sc.growing) && sc.decay.horizon_periods < Inf
    # mass damping: the slowest word's rate is (q − 2) times the master's: the horizon is 1 / 0.03 s at α = 0.06 and q = 3
    @test isapprox(sc.decay.horizon, 1 / 0.03; rtol = 1e-6)
    l = Test.TestLogger(; min_level = Logging.Warn)
    Logging.with_logger(l) do
        parametrise(ops, P[1], P[2:3]; max_load_letters = 2, master_order = 3, joint_order = 3)
    end
    @test any(occursin("horizon", string(x.message)) for x in l.logs)
end

end # module
