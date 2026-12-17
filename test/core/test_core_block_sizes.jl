# The size of each block of a build on the two masses of Example 3.1 (two letters, p 5, q 3,
# fields kept):
#   B1  every term of the sensor rows, the master rows (with the state letters) and the kept fields is in exactly one block;
#   B2  the letter-free sensor blocks' coefficient norm is the plain norm of their stored coefficients (word weight 1);
#   B3  the bound of a block scales as level^letters and master^degree (the design-level bounds of product_bounds).
module CoreBlockSizes

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients.OnlineIntegration: block_sizes

@testset "block sizes" begin
    K = [15.0 -5.0; -5.0 15.0]
    M = Matrix(1.0I, 2, 2)
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(M), sparse(0.06M), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])];
        master_order = 5, joint_order = 3,
        max_load_letters = 2, fields = true)
    B = block_sizes(pc)
    for b in B
        @info "block $(b.part) row $(b.row) degree $(b.degree) letters $(b.letters): $(b.terms) terms, coefficient $(round(b.coefficient; sigdigits = 3)), bound $(round(b.bound; sigdigits = 3))"
    end
    @testset "B1 every term once" begin
        @test sum(b.terms for b in B if b.part === :sensor) == nnz(pc.obs)
        @test sum(b.terms for b in B if b.part === :master) ==
              nnz(pc.rows) + sum(nnz, pc.grows; init = 0)
        @test sum(b.terms for b in B if b.part === :field) == length(pc.fields.cols)
    end
    @testset "B2 letter-free coefficients" begin
        nz = size(pc.exponents, 1)
        deg = [sum(pc.exponents[i, :]) for i in 1:nz]
        for b in B
            (b.part === :sensor && b.letters == 0) || continue
            s2 = 0.0
            for col in axes(pc.obs, 2), q in nzrange(pc.obs, col)

                i = (col - 1) ÷ pc.p + 1
                m = rowvals(pc.obs)[q]
                (deg[i] == b.degree && pc.mono_letters[m] == 0) &&
                    (s2 += abs2(nonzeros(pc.obs)[q]))
            end
            @test b.coefficient ≈ sqrt(s2)
        end
    end
    @testset "B3 scaling" begin
        B2 = block_sizes(pc; level = 2.0)
        B3 = block_sizes(pc; master = 2.0)
        key(b) = (b.part, b.row, b.degree, b.letters)
        d2 = Dict(key(b) => b for b in B2)
        d3 = Dict(key(b) => b for b in B3)
        for b in B
            (b.part === :sensor && b.bound > 0) || continue
            @test d2[key(b)].bound ≈ b.bound * 2.0^b.letters rtol = 1e-10
            @test d3[key(b)].bound ≈ b.bound * 2.0^b.degree rtol = 1e-10
            @test d2[key(b)].coefficient == b.coefficient
        end
    end
end

end # module
