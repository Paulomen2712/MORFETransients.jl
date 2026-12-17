# test_review_1214.jl — the findings of the review of 14 December 2026 (code_review_1214/FINDINGS.csv) in the online run, the
# operators and the full-order reference: in candidate_1213b each gave a wrong result without an error; each test fails there.
#   S07-23  integrate_product_piecewise left out the letters' direct part of an acceleration sensor;
#   S07-14  integrate_product_noise did the same (now refused: a Brownian letter has no rate to read);
#   S07-31  integrate_product_inside took an X with fewer columns than the chart's letters;
#   S08-01  a cache made for another chart with the same atom rates passed the guard;
#   S10-02  spectral_pair(ops, φ) took the Rayleigh quotients of a φ that is not a mode of the damped pencil;
#   S02-01  the midpoint step past the runaway bound kept the new velocity with the old position, on a model no force reads;
#   S05-01  evolve_external = true dropped the coupling of a triangular external drift;
#   S06-01  word_moments read H and T as symmetric without making them so;
#   S01-20  swimmer_full_rhs took the regime of T = 1 whatever the model;
#   S12-30  master_order_rule on a first sensor that does not see the master ran into a misleading error.
module CoreReview1214

using Test, LinearAlgebra, SparseArrays, Random
using MORFE
using MORFETransients
include(joinpath(@__DIR__, "..", "CorePreamble.jl"))
include(joinpath(@__DIR__, "..", "FullOrderReference", "fixtures.jl"))
const OI = MORFETransients.OnlineIntegration

const K2 = [15.0 -5.0; -5.0 15.0]
const M2 = Matrix(1.0I, 2, 2)
f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
f2(u, v) = zeros(ComplexF64, 2)
const Φ2 = eigen(Symmetric(K2), Symmetric(M2)).vectors
const H = 2π / sqrt(10) / 64
const NSTEP = 256

@testset "S07-23, S07-14: the letters' direct part of an acceleration sensor" begin
    ops = SparseModelOperators(sparse(M2), sparse(0.06M2), sparse(K2); force2 = f2, force3 = f3,
        load = [1.0, 0.0], sensors = [1.0 1.0; 0.0 0.0], sensor_kinds = [:displacement, :acceleration])
    pc = parametrise(ops, spectral_pair(ops, Φ2[:, 1]), [spectral_pair(ops, Φ2[:, 2])]; master_order = 5, joint_order = 3,
        max_load_letters = 2)
    @test !isempty(pc.feed0)
    x = 0.3
    a = integrate_product(pc, H, fill(x, 2NSTEP + 1))
    b = OI.integrate_product_piecewise(pc, H, [(0.0, [x])], NSTEP * H)
    tg = (0:NSTEP) .* H
    dd, da = Float64[], Float64[]
    for (j, t) in enumerate(b.t)
        k = findfirst(s -> abs(s - t) < 1.0e-9 * H, tg)
        k === nothing && continue
        push!(dd, abs(a.obs[1, k] - b.obs[1, j]))
        push!(da, abs(a.obs[2, k] - b.obs[2, j]))
    end
    @test length(da) == NSTEP + 1
    # the two runs differ by the piecewise run's exact factors (fourth order against the sampled run's): far below the direct
    # part x (M⁻¹b)[1] = 0.3 that was missing
    @test maximum(da) <= 1.0e-3 * maximum(abs, a.obs[2, :])
    @test maximum(dd) <= 1.0e-3 * maximum(abs, a.obs[1, :])
    @test_throws ArgumentError integrate_product_noise(pc, H, 10, MersenneTwister(1))
end

@testset "S07-31: integrate_product_inside checks the letters" begin
    ops = SparseModelOperators(sparse(M2), sparse(0.06M2), sparse(K2); force2 = f2, force3 = f3,
        load = [Load([1.0, 0.0]), Load([0.0, 1.0])], sensors = reshape([1.0, 0.0], 2, 1))
    pc = parametrise(ops, spectral_pair(ops, Φ2[:, 1]), [spectral_pair(ops, Φ2[:, 2])]; master_order = 3, joint_order = 2,
        max_load_letters = 2)
    @test length(pc.drive) == 2
    @test_throws DimensionMismatch OI.integrate_product_inside(pc, H, fill(0.3, 2NSTEP + 1); inside = fill(false, length(pc.rates)))
end

@testset "S08-01: a cache serves only its own chart" begin
    ops = SparseModelOperators(sparse(M2), sparse(0.06M2), sparse(K2); force2 = f2, force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    m, k = spectral_pair(ops, Φ2[:, 1]), [spectral_pair(ops, Φ2[:, 2])]
    big = parametrise(ops, m, k; master_order = 5, joint_order = 3, max_load_letters = 2)
    small = parametrise(ops, m, k; master_order = 3, joint_order = 3, max_load_letters = 2)
    # the old guard compared only the atom rates, which the two charts share; their master monomials differ
    @test big.rates == small.rates
    @test size(big.exponents, 1) != size(small.exponents, 1)
    X = fill(0.3, 2 * 16 + 1, 1)
    @test_throws ArgumentError OI._pc_run!(zeros(1, 17), zeros(ComplexF64, 2, 17), small, OI.ProductIntegrationCache(big), H, X,
        nothing, nothing)
    OI._pc_run!(zeros(1, 17), zeros(ComplexF64, 2, 17), small, OI.ProductIntegrationCache(small), H, X, nothing, nothing)
    @test true
end

@testset "S10-02: spectral_pair(ops, φ) checks that φ is a mode of the damped pencil" begin
    K = [2.0 -1.0; -1.0 2.0]
    φ = eigen(Symmetric(K)).vectors[:, 1]
    bad = SparseModelOperators(sparse(Matrix(1.0I, 2, 2)), sparse([0.1 0.0; 0.0 0.0]), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = (u, v, w) -> zeros(ComplexF64, 2),
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    @test_throws ArgumentError spectral_pair(bad, φ)
    C = 0.02 .* Matrix(1.0I, 2, 2) .+ 0.01 .* K
    good = SparseModelOperators(sparse(Matrix(1.0I, 2, 2)), sparse(C), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = (u, v, w) -> zeros(ComplexF64, 2),
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    sp = spectral_pair(good, φ)
    @test norm((sp.λ^2 .* I + sp.λ .* C + K) * φ) <= 1.0e-12 * norm(K * φ)
end

@testset "S02-01: the midpoint step past the runaway bound on a model no force reads" begin
    model = two_dof_additive()
    dt = 1.0e-3
    y = integrate_full_order(model, zeros(ComplexF64, 2, 2), reshape([dt, 1.0e5], 2, 1); external_state = ComplexF64[0.7])
    x1, v1 = y[:, 1, end], y[:, 2, end]
    @test maximum(abs, v1) / 2 > 1000                       # past the bound
    @test x1 ≈ dt .* v1 ./ 2 rtol = 1.0e-10                 # the midpoint rule from rest
end

@testset "S05-01: evolve_external refuses a drift it would drop" begin
    tau, q, k = 0.5, 0.3, 1.0
    diag_system = external_sde((-1 / tau + 0im,), [0.0 q])
    d0 = external_drift(diag_system)
    poly = typeof(d0.first_order_dynamics).name.wrapper(ComplexF64[-1/tau 0.7; 0.0 0.0], d0.first_order_dynamics.multiindex_set)
    drift = typeof(d0).name.wrapper(poly)                   # θ' = −θ/τ + 0.7σ: upper triangular, kept in its own basis
    @test drift.basis === nothing
    system = MORFETransients.StochasticExternalSystem(drift, ComplexF64[0.0 q; 0.0 0.0]; scale_coordinate = 2)
    coupling = MLM.MultilinearMap((result, u, ext) -> (result[1] -= k * ext[1] * u[1]; result);
        multiindex = (1, 0), multiplicity_external = 1)
    base = NthOrderModel((fill(ComplexF64(k), 1, 1), fill(ComplexF64(0.05), 1, 1), fill(ComplexF64(1.0), 1, 1)), (coupling,),
        external_drift(system))
    gust = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1.0]; order = 2, coordinate = 2),))
    model = StochasticFullOrderModel(base, (gust,); external_diffusion = system)
    inc = vcat(fill(0.01, 1, 20), 0.1 .* randn(MersenneTwister(2), 2, 20))
    @test_throws ArgumentError integrate_full_order(model, ComplexF64[0.1 0.0], inc; external_state = ComplexF64[0.0, 0.2],
        evolve_external = true)
    # without evolve_external the model runs as before (the external state is held)
    @test all(isfinite, integrate_full_order(model, ComplexF64[0.1 0.0], inc; external_state = ComplexF64[0.0, 0.2]))
end

@testset "S06-01: word_moments symmetrises the drift's tensors" begin
    A = [-1.0 0.3; 0.0 -2.0]
    Hs = zeros(2, 2, 2)
    Hs[1, 1, 2] = Hs[1, 2, 1] = 0.5                         # ½H[x, x]₁ = ½ x₁x₂, written symmetric
    Hn = zeros(2, 2, 2)
    Hn[1, 1, 2] = 1.0                                       # the same drift, written on one side
    run(H) = MORFETransients.ResponseStatistics.word_moments(A, [1.0, 0.5], zeros(2, 2), [0.1, 0.2], 0.1, 1.0, 50;
        H, readouts = Matrix(1.0I, 2, 2))
    a, b = run(Hs), run(Hn)
    @test b.variance ≈ a.variance rtol = 1.0e-12
    @test b.mean_shift ≈ a.mean_shift rtol = 1.0e-12
end

@testset "S01-20: swimmer_full_rhs takes the regime of the model's T" begin
    EM = MORFETransients.ExampleModels
    r2 = EM._sw_regime(; T = 2.0)
    s, τ = [0.0, 0.0, 0.1, 0.1, -0.05], [0.2, 0.1]
    @test EM.swimmer_full_rhs(s, τ; T = 2.0) ≈ EM.swimmer_full_rhs(s, τ; c = r2.c, k = r2.k)
    @test EM.swimmer_full_rhs(s, τ) == EM.swimmer_full_rhs(s, τ; T = 1.0)
end

@testset "S12-30: master_order_rule refuses a first sensor that does not see the master" begin
    ops = SparseModelOperators(sparse(M2), sparse(0.06M2), sparse(K2); force2 = f2, force3 = f3,
        load = [1.0, 0.0], sensors = reshape(Φ2[:, 2], 2, 1))              # the second mode's shape: blind to the first
    @test_throws r"does not see the master" MORFETransients.StochasticParametrisationMethod.master_order_rule(ops, spectral_pair(ops, Φ2[:, 1]); amplitude = 0.01)
end

end # module
