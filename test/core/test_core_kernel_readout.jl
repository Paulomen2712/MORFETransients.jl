# The readout rule of the kernel on a six-mass chain (unit masses, springs 10, mass-
# proportional damping 0.06 M, a cubic spring on mass 1), one letter on mass 1, the readout on mass 6 (the far end).
#   K1  off (the default): the rule returns what it returned before (no `rules` field; the same kernel);
#   K2  on: the kernel is the union, the compliance rule's pairs first; every added pair comes from the readout rule;
#   K3  completeness: with every slave pair a candidate, the candidates cover the readout's static slave response to round-off
#       (sᵀK⁻¹f = Σ over all pairs of sᵀv_j); every reached pattern covers at least the threshold.
module CoreKernelReadout

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients: ProductOptions   # not exported

function chain(n = 6)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 10.0
        i < n && (K[i, i] += 10.0; K[i, i + 1] -= 10.0; K[i + 1, i] -= 10.0)
    end
    M = Matrix(1.0I, n, n)
    C = 0.06 .* M
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 30.0 * u[1] * v[1] * w[1]; y)
    load = zeros(n)
    load[1] = 1.0
    S = zeros(n, 1)
    S[n, 1] = 1.0
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, n), force3 = f3,
        load, sensors = S)
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    return ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, j]) for j in 2:n]
end

@testset "kernel readout rule (R3)" begin
    ops, m, cand = chain()
    k0 = kept_slaves(ops, m, cand)
    k0b = kept_slaves(ops, m, cand; readout = nothing)
    @testset "K1 off" begin
        @test k0b.index == k0.index && !haskey(k0, :rules) && !haskey(k0b, :rules)
    end
    k1 = kept_slaves(ops, m, cand; readout = :all)
    @info "compliance rule: $(k0.index); readout rule: $(k1.rules.readout); added: $(k1.rules.added)"
    @testset "K2 union" begin
        @test k1.index[1:length(k0.index)] == k0.index
        @test Set(k1.index) == union(Set(k0.index), Set(k1.rules.readout))
        @test all(j -> j in k1.rules.readout, k1.rules.added) &&
              isempty(intersect(k1.rules.added, k0.index))
    end
    @testset "K3 completeness" begin
        for p in k1.rules.readout_patterns
            isnan(p.candidates_cover) && continue
            @test isapprox(p.candidates_cover, 1.0; atol = 1e-8)
            p.reached && @test p.covered >= 0.95 - 1e-12
        end
        # a hand check of one pattern: the readout's static slave response
        Kd = Matrix(10.0 *
                    (diagm(0 => fill(2.0, 6)) - diagm(1 => ones(5)) - diagm(-1 => ones(5))))
        Kd[6, 6] = 10.0
        f = zeros(6)
        f[1] = 1.0
        u = Kd \ f
        φ1 = eigen(Symmetric(Kd)).vectors[:, 1]
        v1 = φ1 * (φ1' * f) / (φ1' * Kd * φ1)   # the master's static modal part (unit masses)
        g0 = first(p for p in k1.rules.readout_patterns if occursin("g⁰", p.label))
        @test isapprox(g0.response, u[6] - v1[6]; rtol = 1e-8)
    end
    @testset "parametrise passes the option" begin
        pc0 = parametrise(
            ops, m; candidates = cand, max_load_letters = 1, master_order = 3, joint_order = 3)
        pc1 = parametrise(
            ops, m; candidates = cand, max_load_letters = 1, master_order = 3, joint_order = 3,
            options = ProductOptions(kernel_readout = :all))
        @test pc0.truncation.kernel_index == k0.index &&
              !haskey(pc0.truncation, :kernel_rules)
        @test pc1.truncation.kernel_index == k1.index &&
              pc1.truncation.kernel_rules.added == k1.rules.added
    end
end

end # module
