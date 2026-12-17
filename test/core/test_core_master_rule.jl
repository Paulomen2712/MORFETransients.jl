# The master rule: resonance (b), decay (c) and the readout ranking (d), no build.
#   R1  mass-proportional damping (the same Re λ for every pair) flags every pair; the rule says so and adds none;
#   R2  an exact outer resonance (λ₂ = 3λ₁, a cubic force) is an obligation: the pair joins the masters; the divisor is 0 at z₁³;
#   R3  a model with only cubic forces lets odd master degrees enter only (z₁²z̄₁⁰ cannot meet a pair at 2λ₁);
#   R4  the ranking by the linear readout response to a record (Rayleigh chain): sorted by the response, flagged pairs first, no
#       pair added without (b) or (c); swapping the followed pair and a candidate inverts their ratio (one response each).
module CoreMasterRule

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients: master_rule   # not exported

function chain(n = 6; C = nothing)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 10.0
        i < n && (K[i, i] += 10.0; K[i, i + 1] -= 10.0; K[i + 1, i] -= 10.0)
    end
    M = Matrix(1.0I, n, n)
    Cm = C === nothing ? 0.06 .* M : C(M, K)
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 30.0 * u[1] * v[1] * w[1]; y)
    load = zeros(n)
    load[1] = 1.0
    S = zeros(n, 1)
    S[n, 1] = 1.0
    ops = SparseModelOperators(sparse(M), sparse(Cm), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, n), force3 = f3,
        load, sensors = S)
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    return ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, j]) for j in 2:n]
end

# two uncoupled oscillators with λ₂ = 3λ₁ exactly (modal damping), coupled by a cubic force
function twin(; quadratic = false, ratio = 3)
    λ1 = complex(-0.01, 1.0)
    λ2 = ratio * λ1
    c = [-2real(λ1), -2real(λ2)]
    k = [abs2(λ1), abs2(λ2)]
    M = sparse(1.0I, 2, 2)
    C = sparse(Diagonal(c))
    K = sparse(Diagonal(k))
    f2(u, v) = quadratic ? ComplexF64[u[1] * v[2] + u[2] * v[1], u[1] * v[1]] :
               zeros(ComplexF64, 2)
    f3(u, v, w) = ComplexF64[u[1] * v[1] * w[2], u[1] * v[1] * w[1]]
    ops = SparseModelOperators(M, C, K; force2 = f2, force3 = f3, load = [1.0, 0.0],
        sensors = reshape([0.0, 1.0], 2, 1))
    return ops, spectral_pair(ops, λ1, ComplexF64[1, 0]),
    [spectral_pair(ops, λ2, ComplexF64[0, 1])]
end

@testset "master rule" begin
    @testset "R1 mass-proportional damping flags every pair" begin
        ops, m, cand = chain()
        r = master_rule(ops, m, cand; master_order = 3, joint_order = 3, max_load_letters = 1)
        @test r.all_flagged && isempty(r.added) && length(r.masters) == 1
        @test all(x -> x.flagged && isapprox(x.kappa, 1.0; rtol = 1e-8), r.table)
        @test any(occursin("promotion cannot cure", n) for n in r.notes)
    end
    @testset "R2 an exact resonance is an obligation" begin
        ops, m, cand = twin()
        r = master_rule(ops, m, cand; master_order = 3, joint_order = 3, max_load_letters = 1)
        x = only(r.table)
        @test x.exact && x.divisor < 1e-12 && r.added == [1] && length(r.masters) == 2
        @test x.divisor_monomial == "z1^3"
        @test !x.flagged                                     # κ = 3 > the word degree 2
    end
    @testset "R3 only cubic forces: odd degrees only" begin
        ops, m, cand = twin(; ratio = 2)
        r = master_rule(ops, m, cand; master_order = 3, joint_order = 3, max_load_letters = 1)
        x = only(r.table)
        @test !x.exact && x.divisor > 0.1                    # z₁² cannot enter: the nearest is z₁ or z₁³
        opsq, mq, candq = twin(; ratio = 2, quadratic = true)
        rq = master_rule(
            opsq, mq, candq; master_order = 3, joint_order = 3, max_load_letters = 1)
        @test only(rq.table).exact && only(rq.table).divisor_monomial == "z1^2"
    end
    @testset "R4 the readout ranking on a record" begin
        ops, m, cand = chain(; C = (M, K) -> 0.002 .* K .+ 0.01 .* M)   # Rayleigh: higher pairs decay faster
        h = 0.05
        N = 4000
        X = reshape(sqrt(h) .* sin.(0.37 .* (1:N)) .* cos.(0.011 .* (1:N)), N, 1)
        r = master_rule(ops, m, cand; master_order = 3, joint_order = 3,
            max_load_letters = 1, increments = X, h)
        @test r.settings.measure === :record && !r.all_flagged
        rest = [x for x in r.table if !(x.index in r.added)]
        @test sort([x.rank for x in rest]) == collect(1:length(rest))
        byrank = sort(rest; by = x -> x.rank)
        nf = count(x -> x.flagged, byrank)
        @test all(x -> x.flagged, byrank[1:nf])
        @test issorted([x.response for x in byrank[(nf + 1):end]]; rev = true)
        @test all(x -> x.exact || x.flagged, [x for x in r.table if x.index in r.added])
        # swap the followed pair and pair 2: the ratio inverts
        r1 = master_rule(ops, cand[1], vcat([m], cand[2:end]); master_order = 3,
            joint_order = 3, max_load_letters = 1, increments = X, h)
        x1 = first(x for x in r1.table if x.index == 1)                 # the old master, read against pair 2
        x2 = first(x for x in r.table if x.index == 1)                  # pair 2 read against the old master
        @test isapprox(x1.response * x2.response, 1.0; rtol = 1e-10)    # the two ratios are inverse: one response each
        rs = master_rule(ops, m, cand; master_order = 3, joint_order = 3, max_load_letters = 1)
        @test rs.settings.measure === :static && all(x -> isfinite(x.static), rs.table)
    end
end

end # module
