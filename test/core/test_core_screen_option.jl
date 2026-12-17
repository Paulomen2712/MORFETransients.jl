# The pre-build screen's window as an option: ProductOptions(screen_tol) reaches the
# screen; the default stays 0.02; the screen only warns, so the parametrisation is identical for any window.
#   S1  the default is 0.02;  S2  a near 2:1 pair (ratio 2.01) is warned at the default window;  S3  the build is bit-identical with
#   the window at 0 (no warning possible) and at the default.
module CoreScreenOption

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients: ProductOptions   # not exported

function near_twin()
    λ1 = complex(-0.01, 1.0)
    λ2 = complex(-0.02, 2.01)
    c = [-2real(λ1), -2real(λ2)]
    k = [abs2(λ1), abs2(λ2)]
    f2(u, v) = ComplexF64[u[1] * v[2] + u[2] * v[1], u[1] * v[1]]
    f3(u, v, w) = ComplexF64[u[1] * v[1] * w[1], u[1] * v[1] * w[2]]
    ops = SparseModelOperators(sparse(1.0I, 2, 2), sparse(Diagonal(c)),
        sparse(Diagonal(k)); force2 = f2, force3 = f3,
        load = [1.0, 0.5], sensors = Matrix(1.0I, 2, 2))
    return ops, spectral_pair(ops, λ1, ComplexF64[1, 0]),
    [spectral_pair(ops, λ2, ComplexF64[0, 1])]
end

@testset "screen window option" begin
    @test ProductOptions().screen_tol == 0.02
    ops, m, kern = near_twin()
    a = @test_logs (:warn, r"pre-build screen") match_mode = :any parametrise(
        ops, m, kern; master_order = 3, joint_order = 3, max_load_letters = 1)
    b = parametrise(ops, m, kern; master_order = 3, joint_order = 3,
        max_load_letters = 1, options = ProductOptions(screen_tol = 0.0))
    @test a.rows == b.rows && a.obs == b.obs && a.rates == b.rates &&
          a.exponents == b.exponents
end

end # module
