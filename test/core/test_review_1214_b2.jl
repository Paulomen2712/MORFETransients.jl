# test_review_1214_b2.jl: the review's findings added after 04:36 on 14 December 2026 and the audit's of 13 December
# (addendum 2 of the code work order). Each testset fails on candidate_1214 before its repair. Included by core/runtests.jl.
module CoreReview1214B2

using Test, LinearAlgebra, SparseArrays, Random, MORFETransients

# the object called `name` in MORFETransients or one of its submodules
function _b2_lookup(name::Symbol, root::Module = MORFETransients, seen = Set{Module}())
    isdefined(root, name) && return getfield(root, name)
    push!(seen, root)
    for n in names(root; all = true)
        isdefined(root, n) || continue
        v = getfield(root, n)
        if v isa Module && parentmodule(v) === root && v !== root && !(v in seen)
            r = _b2_lookup(name, v, seen)
            r === nothing || return r
        end
    end
    return nothing
end

@testset "S01-31: the invariance residual's direct part stops where its fixed point diverges" begin
    # a first-order model with a singular leading matrix B1 = diag(1, 0) and the force f(x)₂ = x1 x2: on the kernel (x2) the
    # iteration's ratio is −x1. At x1 = 0.3 it converges to the direct solve; at x1 = 3 it diverged to 5e23 with no error.
    _ir_direct, _ir_force = _b2_lookup(:_ir_direct), _b2_lookup(:_ir_force)
    _direct_part, _direct_mul = _b2_lookup(:_direct_part), _b2_lookup(:_direct_mul)
    unitv(j) = ComplexF64[k == j for k in 1:2]
    f2(u, v) = ComplexF64[0, (u[1] * v[2] + u[2] * v[1]) / 2]
    f3(u, v, w) = zeros(ComplexF64, 2)
    ops = SparseModelOperators([[1.0 0.0; 0.0 1.0], [1.0 0.0; 0.0 0.0]]; force2 = f2, force3 = f3, load = [0.0, 1.0],
        sensors = [1.0, 0.0])
    Z = _direct_part(ops)
    @test Z !== nothing
    g = ComplexF64[0.0, 1.0]
    Zm = reduce(hcat, [_direct_mul(Z, unitv(j)) for j in 1:2])
    xs = [ComplexF64[0.3, 0.2]]
    f0 = _ir_force(ops, xs)
    Jm = reduce(hcat, [_ir_force(ops, [xs[1] .+ unitv(j)]) .- f0 for j in 1:2])
    @test _ir_direct(ops, Z, xs, [1.0]) ≈ (I + Zm * Jm) \ (Zm * g) rtol = 1e-10
    @test_throws ArgumentError _ir_direct(ops, Z, [ComplexF64[3.0, 0.2]], [1.0])
end

@testset "SR1-01: a letter's linear part on a slice the model never reads is refused" begin
    K = [15.0 -5.0; -5.0 15.0]; M = Matrix(1.0I, 2, 2); C = 0.06M
    A0 = [0.3 0.0; 0.0 0.0]; A2 = [0.0 0.0; 0.0 0.5]
    mk(Bk, load) = SparseModelOperators(Bk; force2 = (u, v) -> zeros(ComplexF64, 2),
        force3 = (u, v, w) -> zeros(ComplexF64, 2), load, sensors = Matrix(1.0I, 2, 2))
    # order 2 reads x and ẋ: the acceleration's part A2 was stored and dropped
    @test_throws ArgumentError mk([K, C, M], Load([1.0, 0.0]; G1s = [A0, nothing, A2]))
    @test mk([K, C, M], Load([1.0, 0.0]; G1s = [A0, A2])) isa SparseModelOperators
    # order 1 reads x only: a part on ẋ is refused
    @test_throws ArgumentError mk([K, M], Load([1.0, 0.0]; G1v = A2))
    @test mk([K, M], Load([1.0, 0.0]; G1 = A0)) isa SparseModelOperators
    # order 3 reads x, ẋ, ẍ
    @test mk([K, C, M, M], Load([1.0, 0.0]; G1s = [A0, nothing, A2])) isa SparseModelOperators
end

@testset "audit package 10: a diffusion's load channel reads the external SDE's frozen scale" begin
    MLM = MORFETransients.MORFE.MultilinearMaps
    system = external_sde((-2.0 + 0im,), [0.0 0.3])                 # θ driven, σ frozen: the scale is coordinate 2
    @test MORFETransients.load_scale_coordinate(system) == 2
    coupling = MLM.MultilinearMap((result, u, ext) -> (result[1] -= ext[1] * u[1]; result);
        multiindex = (1, 0), multiplicity_external = 1)
    base = MORFETransients.MORFE.FullOrderModel.NthOrderModel((fill(ComplexF64(1.0), 1, 1), fill(ComplexF64(0.05), 1, 1),
        fill(ComplexF64(1.0), 1, 1)), (coupling,), external_drift(system))
    wrong = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1.0]; order = 2),))
    @test_throws ArgumentError StochasticFullOrderModel(base, (wrong,); external_diffusion = system)
    right = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64[1.0], system; order = 2),))
    @test StochasticFullOrderModel(base, (right,); external_diffusion = system) isa StochasticFullOrderModel
    # without an external diffusion nothing changes: the default reads coordinate 1
    @test load_scale_channel(ComplexF64[1.0]; order = 2).f!(zeros(ComplexF64, 1), [0.5]) == ComplexF64[0.5]
end

@testset "audit package 22: which master the master-order rule reads" begin
    K2 = [15.0 -5.0; -5.0 15.0]; M2 = Matrix(1.0I, 2, 2)
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    ops = SparseModelOperators(sparse(M2), sparse(0.06M2), sparse(K2); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = [1.0, 0.0])
    Φ = eigen(Symmetric(K2), Symmetric(M2)).vectors
    ps = [spectral_pair(ops, Φ[:, 1]), spectral_pair(ops, Φ[:, 2])]
    rule(k) = MORFETransients.StochasticParametrisationMethod.master_order_rule(ops, ps[k]; amplitude = 0.3).order
    build(om) = parametrise(ops, ps, SpectralPair[]; amplitude = 0.3, joint_order = 3, max_load_letters = 1,
        options = MORFETransients.ProductOptions(order_master = om)).truncation.master_order
    @test build(1) == max(rule(1), 3)                       # the default: the first master
    @test build(2) == max(rule(2), 3)
    @test build(:all) == max(rule(1), rule(2), 3)
    @test_throws ArgumentError build(3)
end

@testset "audit package 29: a path whose columns do not divide into the sample intervals is refused" begin
    ID = MORFETransients.Identification
    t = collect(0.0:0.1:1.0)                                         # ten intervals
    good = (; t, Y = zeros(2, 11), path = vcat(fill(0.05, 1, 20), zeros(1, 20)))
    bad = (; t, Y = zeros(2, 11), path = vcat(fill(0.05, 1, 21), zeros(1, 21)))
    @test _b2_lookup(:_record_step)([good]) ≈ 0.1
    @test_throws DimensionMismatch _b2_lookup(:_record_step)([bad])
end

@testset "audit package 35: the step at which an identified model's free run blows up, on request" begin
    IM, IB, WS = _b2_lookup(:IdentifiedModel), _b2_lookup(:IdentificationBlock), _b2_lookup(:WordSpec)
    pred = MORFETransients.Identification.predict
    h, n = 0.05, 200
    path = vcat(fill(h, 1, n), fill(0.1h, 1, n), zeros(1, n))       # two letters, as test_fit_1_records.jl's model
    mk(λ) = IM(h, [λ], ComplexF64[1.0 0.0], fill(complex(1 / sqrt(2)), 1, 1), zeros(ComplexF64, 1, 1), ComplexF64[],
        zeros(ComplexF64, 1, 0, 2), IB[], Vector{ComplexF64}[], WS[], 1, 4, :midpoint)
    Y, step = pred(mk(complex(5.0)), path; report = true)        # z grows as e^{5t}: past 1e8 near t = 3.7
    @test all(isnan, Y) && step isa Integer && 60 <= step <= 90
    @test all(isnan, pred(mk(complex(5.0)), path))                 # the default is unchanged
    Y2, step2 = pred(mk(complex(-1.0, 3.0)), path; report = true)
    @test step2 === nothing && Y2 == pred(mk(complex(-1.0, 3.0)), path)
end

@testset "SR2-06: impact_jump! checks the lengths of the master and the atoms" begin
    K = [15.0 -5.0; -5.0 15.0]; M = Matrix(1.0I, 2, 2)
    f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
    o = SparseModelOperators(sparse(M), sparse(0.06M), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    Φ = eigen(Symmetric(K), Symmetric(M)).vectors
    c = parametrise(o, spectral_pair(o, Φ[:, 1]), [spectral_pair(o, Φ[:, 2])]; master_order = 3, joint_order = 3,
        max_load_letters = 2)
    n = length(c.rates)
    cache = MORFETransients.ProductIntegrationCache(c)
    jump!(z, Y) = MORFETransients.impact_jump!(z, Y, c, 0.5, cache)
    @test jump!(zeros(ComplexF64, length(c.lm)), fill(0.1 + 0.0im, n)) !== nothing
    @test_throws DimensionMismatch jump!(zeros(ComplexF64, length(c.lm)), fill(0.1 + 0.0im, n - 1))
    @test_throws DimensionMismatch jump!(zeros(ComplexF64, length(c.lm)), fill(0.1 + 0.0im, n + 1))
    @test_throws DimensionMismatch jump!(zeros(ComplexF64, length(c.lm) + 1), fill(0.1 + 0.0im, n))
end

@testset "SR4-01: identify refuses an unknown `returned` or `stage2`" begin
    identify = MORFETransients.Identification.identify
    @test_throws r"returned = :best_validation or :last" identify([]; returned = :best)
    @test_throws r"stage2 = :all or :high" identify([]; stage2 = :All)
end

@testset "SR4-19: the master-order rule falls back when a high order's free run diverges" begin
    # the review's check_SR4_19.jl: the README's two masses with a softening cubic; at 1.5, 2.0 and 3.0 the rule threw
    # "no full turn" where its docstring promises the fallback
    rule = MORFETransients.StochasticParametrisationMethod.master_order_rule
    M = sparse(1.0I, 2, 2); C = sparse([0.06 -0.04; -0.04 0.06]); K = sparse([2.0 -1.0; -1.0 2.0])
    S = SparseModelOperators(M, C, K; force2 = (u, v) -> zeros(ComplexF64, 2),
        force3 = (u, v, w) -> ComplexF64[-u[1] * v[1] * w[1], 0], load = [Load([1.0, 0.0])], sensors = Matrix(1.0I, 2, 2))
    master = spectral_pair(S, eigen(Symmetric(Matrix(K))).vectors[:, 1])
    r1 = rule(S, master; amplitude = 1.0)
    @test r1.divergent === nothing                           # unchanged where it read every order
    for a in (1.5, 2.0)
        r = try
            rule(S, master; amplitude = a)
        catch e
            e
        end
        if r isa Exception                                    # the order 3 itself diverged: refused with its own message
            @test occursin("order-3", sprint(showerror, r))
        else
            @test !r.converged && r.divergent !== nothing && r.order in r.orders
        end
    end
end

@testset "S09-27: the master rule's force probe takes only an absent degree as absent" begin
    degrees = _b2_lookup(:_mr_force_degrees)
    K = [15.0 -5.0; -5.0 15.0]; M = Matrix(1.0I, 2, 2)
    mk(f3) = SparseModelOperators(sparse(M), sparse(0.06M), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
    @test degrees(mk((u, v, w) -> ComplexF64[u[1] * v[1] * w[1], 0])) == [3]
    # a user's force with a bug: it was read as "degree 3 absent", changing the reachable degrees with no error
    buggy = mk((u, v, w) -> throw(DimensionMismatch("a user's force with a bug")))
    @test_throws DimensionMismatch degrees(buggy)
end

end # module
