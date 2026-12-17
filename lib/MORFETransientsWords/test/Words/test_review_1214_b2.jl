# test_review_1214_b2.jl: further repaired faults of the library. Each testset fails on the version before its repair.
using Test, LinearAlgebra, MORFE, MORFETransients, MORFETransientsWords
using StaticArrays: SVector
using MORFE.FullOrderModel: NthOrderModel

const _B2W = MORFETransientsWords
const _B2MLM = MORFE.MultilinearMaps

# the one-master fixture: two noise letters, a quadratic force
function _b2_l05_args()
    A = ComplexF64[-0.2 0.0; 0.0 -1.0]; B = Matrix{ComplexF64}(I, 2, 2)
    quad = _B2MLM.MultilinearMap((res, a, b) -> (res[1] += 0.3 * a[1] * b[1]; res[2] += 0.5 * a[1] * b[1]);
        multiindex = (2,), order = 1, multiplicity_external = 0, fully_asymmetric = false)
    base = NthOrderModel((-A, B), (quad,))
    noise1 = LoadContribution(base; linear_terms = (ComplexF64[0.1 0.0; 0.4 -0.05],))
    noise2 = LoadContribution(base; linear_terms = (ComplexF64[0.2 0.3; 0.5 0.1],))
    model = StochasticFullOrderModel(base, (noise1, noise2))
    mset = all_multiindices_up_to(1, 2; min_degree = 1)
    rset = empty_resonance_set(mset, 1)
    MORFE.Resonance.set_resonance!(rset, 1, MORFE.Multiindices.find_in_set(mset, SVector(1)), true)
    modes = reshape(ComplexF64[1, 0], 2, 1)
    return (model, mset, SVector{1, ComplexF64}(-0.2), modes, copy(modes), rset)
end

@testset "L05-08: a supplied word set must be closed under subsequences" begin
    Word, WordSet = _B2W.Words.Word, _B2W.Words.WordSet
    args = _b2_l05_args()
    open_set = WordSet([Word(), Word(0), Word(1), Word(1, 2)]; noise_count = 2)              # (2) missing
    closed = WordSet([Word(), Word(0), Word(1), Word(2), Word(1, 2)]; noise_count = 2)
    @test_throws ArgumentError solve_cohomological_problem(args...; word_set = open_set, show_progress = false)
    r = solve_cohomological_problem(args...; word_set = closed, show_progress = false)
    r3 = solve_cohomological_problem(args...; max_word_degree = 2, show_progress = false)
    find = _B2W.Words.find_in_set
    W(r) = r[1].poly.coefficients[:, :, :, find(r[1].poly.word_set, Word(1, 2))]
    @test W(r) ≈ W(r3) atol = 1e-10
end

@testset "L06-17: a kept monomial whose conjugate partner is truncated is solved, not filled with zero" begin
    # a damped oscillator and a decaying third state under one multiplicative letter; the
    # master pair z, z̄ capped at word degrees 1 and 2. The slot above the partner's cap was filled with conj(0) = 0.
    A = [0.0 1.0 0.0; -1.0 -0.1 0.4; 0.0 0.0 -3.0]
    base = NthOrderModel((ComplexF64.(-A), Matrix{ComplexF64}(I, 3, 3)))
    Nmat = ComplexF64[0.0 0.0 0.2; 0.3 0.0 0.5; 0.4 0.1 0.0]
    model = StochasticFullOrderModel(base, (LoadContribution(base; linear_terms = (Nmat,)),))
    F = eigen(A); k = findfirst(l -> imag(l) > 0, F.values)
    λ = F.values[k]; v = F.vectors[:, k]; u = inv(F.vectors)'[:, k]
    modes = hcat(v, conj(v)); left_modes = hcat(u, conj(u))
    mset = all_multiindices_up_to(2, 1; min_degree = 1)
    rset = resonance_set_from_complex_normal_form_style(mset, ComplexF64[λ, conj(λ)], 1.0e-10)
    i1 = MORFE.Multiindices.find_in_set(mset, SVector(1, 0)); i2 = MORFE.Multiindices.find_in_set(mset, SVector(0, 1))
    partner, dest = minmax(i1, i2)
    caps = zeros(Int, 2); caps[partner] = 1; caps[dest] = 2
    solve(perm) = solve_cohomological_problem(model, mset, SVector{2, ComplexF64}(λ, conj(λ)), modes, left_modes, rset;
        max_word_degree = 2, word_degree_caps = caps, conjugate_permutation = perm, show_progress = false)
    W, _ = solve([2, 1]); Wn, _ = solve(nothing)
    w11 = _B2W.Words.find_in_set(W.poly.word_set, _B2W.Words.Word(1, 1))
    ref = W.poly.coefficients[:, :, dest, w11]
    @test norm(Wn.poly.coefficients[:, :, dest, w11]) > 1e-8
    @test W.poly.coefficients[:, :, dest, w11] ≈ Wn.poly.coefficients[:, :, dest, w11] rtol = 1e-10
end

@testset "audit library 2: a term not declared fully asymmetric must be symmetric in its same-order slots" begin
    # the fixture of L05-08 with the quadratic force a₁b₂ (not symmetric in its two displacement slots)
    model0, mset, λ, modes, left, rset = _b2_l05_args()
    base(flag) = NthOrderModel((ComplexF64[0.2 0.0; 0.0 1.0], Matrix{ComplexF64}(I, 2, 2)),
        (_B2MLM.MultilinearMap((res, a, b) -> (res[2] += 0.5 * a[1] * b[2]); multiindex = (2,), order = 1,
            multiplicity_external = 0, fully_asymmetric = flag),))
    mk(flag) = (b = base(flag); StochasticFullOrderModel(b,
        (LoadContribution(b; linear_terms = (ComplexF64[0.1 0.0; 0.4 -0.05],)),)))
    solve(m) = solve_cohomological_problem(m, mset, λ, modes, left, rset; max_word_degree = 1, show_progress = false)
    @test_throws ArgumentError solve(mk(false))
    @test solve(mk(true)) isa Tuple
    @test solve(model0) isa Tuple                     # the symmetric term of the fixture passes the probe
end

@testset "L06-11: the mesh path keeps a shuffle count past Int in Float64, as the dense path" begin
    # the FEM term needs a mesh (test/FEM runs only with FEM_GATES = 1); what changed is the stored multiplier: an Int that
    # stopped the solve with an OverflowError (checked_mul) is now the dense path's `_multiplicity`, kept as a Float64
    WS = _B2W.WordParametrisationMethod.StochasticFEMWorkspace{ComplexF64}
    @test fieldtype(WS, :active_factorisations) == Vector{Tuple{Int, Int, Float64}}
    mult = _B2W.WordParametrisationMethod._multiplicity
    @test Float64(mult(2, big(typemax(Int)), 3)) ≈ 6.0 * typemax(Int)
    @test Float64(mult(2, 5, 3)) === 30.0
end

@testset "L08-11: a secondary rate with one point above its floor is NaN; the total still throws" begin
    lss = _B2W.ExperimentControls._least_squares_slope
    amps = [0.1, 0.01, 0.001]
    @test_throws ArgumentError lss(amps, [1e-3, 1e-20, 1e-21], 1e-15, "the total")
    r = lss(amps, [1e-3, 1e-20, 1e-21], 1e-15, "a channel"; secondary = true)
    @test isnan(r.slope) && r.points == 1
    @test lss(amps, [1e-3, 1e-5, 1e-21], 1e-15, "a channel"; secondary = true).slope ≈ 2.0
end

@testset "L08-14: log_slope keeps the smallest amplitudes whatever the order" begin
    x = [0.0625, 0.125, 0.25, 0.5, 1.0]
    y = 1e-3 .* x .^ 3
    y[4:5] .= 2e-3 .* x[4:5] .^ 2                             # pre-asymptotic at the large end (the old rule fits about 3.5)
    up = log_slope(x, y; floor = 0.0, ceiling = Inf, keep = 3)
    down = log_slope(reverse(x), reverse(y); floor = 0.0, ceiling = Inf, keep = 3)
    @test up.slope ≈ 3.0 atol = 1e-12
    @test up.slope == down.slope
end
