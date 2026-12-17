# The outer-resonance test as an option: ProductOptions(outer_tol) reaches the build's
# resonance test; the default stays 1e-8 and gives the build of before.
#   O1  the default is 1e-8;  O2  the build at the explicit default is bit-identical to the default build;
#   O3  a kernel pair 1e-6 off 3λ₁ (cubic coupling): not resonant at 1e-8, an outer resonance at 1e-5 (the build stops).
module CoreOuterOption

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients: ProductOptions   # not exported

function near_three()
    λ1 = complex(-0.01, 1.0)
    λ2 = 3λ1 * (1 + 1.0e-6)
    c = [-2real(λ1), -2real(λ2)]
    k = [abs2(λ1), abs2(λ2)]
    f3(u, v, w) = ComplexF64[u[1] * v[1] * w[2], u[1] * v[1] * w[1]]
    ops = SparseModelOperators(
        sparse(1.0I, 2, 2), sparse(Diagonal(c)), sparse(Diagonal(k));
        force2 = (u, v) -> zeros(ComplexF64, 2),
        force3 = f3, load = [1.0, 0.5], sensors = Matrix(1.0I, 2, 2))
    return ops, spectral_pair(ops, λ1, ComplexF64[1, 0]),
    [spectral_pair(ops, λ2, ComplexF64[0, 1])]
end

@testset "outer-resonance option" begin
    @test ProductOptions().outer_tol == 1.0e-8
    ops, m, kern = near_three()
    kw = (; master_order = 3, joint_order = 3, max_load_letters = 1)
    a = parametrise(ops, m, kern; kw...)
    b = parametrise(ops, m, kern; kw..., options = ProductOptions(outer_tol = 1.0e-8))
    @test a.rows == b.rows && a.obs == b.obs && a.rates == b.rates &&
          a.counts.resonant == b.counts.resonant
    err = try
        parametrise(ops, m, kern; kw..., options = ProductOptions(outer_tol = 1.0e-5))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("outer resonance", err.msg) &&
          occursin("Add the slave pair to the masters", err.msg)
end

end # module
