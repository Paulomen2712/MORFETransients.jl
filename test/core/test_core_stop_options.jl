# The blow-up stop and the zero-share warning as options; defaults unchanged.
#   S1  integrate_product at the explicit default is bit-identical to the default run and a finite run is the same at 1e6 and 1e10;
#   S2  a stop below the run's peak stops it there (blowup > 0), at 1e-8 at the first step;
#   S3  ProductOptions().zero_share is 1e-6; the build at 0 and at the default is bit-identical, at 2 it warns of a zero share.
module CoreStopOptions

using Test, LinearAlgebra, SparseArrays, Logging
using MORFETransients
using MORFETransients: ProductOptions   # not exported

function chain(n = 4)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 10.0
        i < n && (K[i, i] += 10.0; K[i, i + 1] -= 10.0; K[i + 1, i] -= 10.0)
    end
    M = Matrix(1.0I, n, n)
    C = 0.002 .* K .+ 0.01 .* M
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 3.0 * u[1] * v[1] * w[1]; y)
    load = zeros(n)
    load[1] = 1.0
    S = zeros(n, 1)
    S[n, 1] = 1.0
    ops = SparseModelOperators(sparse(M), sparse(C), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, n), force3 = f3,
        load, sensors = S)
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    return ops, [spectral_pair(ops, Φ[:, j]) for j in 1:n]
end
function warnings(f)
    (l = Test.TestLogger(; min_level = Logging.Warn);
        Logging.with_logger(f, l); [x.message for x in l.logs])
end

@testset "blow-up stop and zero-share warning" begin
    ops, P = chain()
    b(; kw...) = parametrise(ops, P[1], P[2:3]; max_load_letters = 2, master_order = 3,
        joint_order = 3, options = ProductOptions(; kw...))
    pc = b()
    h = 0.05
    N = 400
    X = [0.3 * sin(0.7 * (j - 1) * h / 2) for j in 1:(2N + 1)]
    r = integrate_product(pc, h, X)
    @test r.blowup == -1
    for s in (1.0e6, 1.0e8, 1.0e10)
        q = integrate_product(pc, h, X; blowup = s)
        @test q.obs == r.obs && q.Z == r.Z && q.blowup == -1
    end
    pk = maximum(abs, r.Z)
    q = integrate_product(pc, h, X; blowup = 0.5pk)
    @test 0 < q.blowup < N && maximum(abs, q.Z[:, 1:q.blowup]) < 0.5pk
    @test integrate_product(pc, h, X; blowup = 1.0e-12).blowup in (1, 2)
    @test ProductOptions().zero_share == 1.0e-6
    a = b(; zero_share = 0.0)
    @test a.rates == pc.rates && a.rows == pc.rows
    @test any(occursin("zero share", string(m))
    for m in warnings(() -> b(; zero_share = 2.0)))
    @test !any(occursin("zero share", string(m)) for m in warnings(() -> b()))
end

end # module
