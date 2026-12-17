# The decay condition on a whole master set, from eigenvalues only:
#   D1  the count equals the build's own dry run (product_parametrisation_count(...).growing) on master sets of a Rayleigh chain with
#       quadratic and cubic forces, in order and out of order, at joint degrees 3 and 4, one and two letters;
#   D2  admissible exactly when every slave decays faster than q − 1 times the fastest master (the stated equivalence);
#   D3  the counts on the Rayleigh arch, master sets FE 3 / 3,8 / 3,12 / 3,15: 0, 12, 24, 36 (the counts in the builds' warnings).
module CoreDecayCondition

using Test, LinearAlgebra, SparseArrays
using MORFETransients
using MORFETransients: decay_condition   # not exported

function chain(n = 5)
    K = zeros(n, n)
    for i in 1:n
        K[i, i] += 10.0
        i < n && (K[i, i] += 10.0; K[i, i + 1] -= 10.0; K[i + 1, i] -= 10.0)
    end
    M = Matrix(1.0I, n, n)
    C = 0.002 .* K .+ 0.001 .* M
    f2(u, v) = (y = zeros(ComplexF64, n); y[1] = u[1] * v[1];
        y[2] = 0.5 * (u[1] * v[2] + u[2] * v[1]); y)
    f3(u, v, w) = (y = zeros(ComplexF64, n); y[1] = 30.0 * u[1] * v[1] * w[1]; y)
    load = zeros(n)
    load[1] = 1.0
    S = zeros(n, 1)
    S[n, 1] = 1.0
    ops = SparseModelOperators(
        sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3, load, sensors = S)
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    return ops, [spectral_pair(ops, Φ[:, j]) for j in 1:n]
end

@testset "decay condition of a master set" begin
    ops, P = chain()
    for Ms in ([1], [1, 2], [2, 1], [1, 3], [1, 5], [1, 2, 4]),
        (q, L) in ((3, 2), (3, 1), (4, 2))

        S = [j for j in 1:5 if !(j in Ms)]
        c = decay_condition(P[Ms], P[S]; joint_order = q, max_load_letters = L)
        d = product_parametrisation_count(ops, length(Ms) == 1 ? P[Ms[1]] : P[Ms], P[S];
            joint_order = q, master_order = q, max_load_letters = L)
        @test c.count == length(d.growing)
        fastest = minimum(real(p.λ) for p in P[Ms])
        @test c.admissible == all(real(P[j].λ) < (q - 1) * fastest for j in S)
        c.admissible || @test c.worst_rate > 0
    end
    κ = (3, 1.0, 1.0),
    (4, 3.0, 1.6311), (8, 19.0737, 3.997), (12, 66.22, 7.398), (15, 170.1, 11.771),
    (21, 363.8, 17.0), (25, 687.8, 22.9), (29, 1032.7, 27.4), (30, 1189.4, 29.1)
    λ = Dict(f => complex(-0.0178 * k, 1.78 * w) for (f, k, w) in κ)
    for (Ms, n) in (([3], 0), ([3, 4], 0), ([3, 8], 12), ([3, 12], 24), ([3, 15], 36))
        S = [f for (f, _, _) in κ if !(f in Ms)]
        @test decay_condition([λ[f] for f in Ms], [λ[f] for f in S]; joint_order = 3).count ==
              n
    end
end

end # module
