module LongWordMultiplicityTests

# The L₂ ≥ 72 overflow. The solver's shuffle plans are built with `Int` counters and
# rebuilt with `Int128`/`BigInt` (`shuffle_counter_type`) when a count overflows (`_solver_shuffle_plan`). The
# lower-order coupling decode (`_decode_coupling_entries!`) and the dense nonlinear assembly then converted each count
# with `Int(…)`, which threw `InexactError` at b(64, 72) = A(72, 2) on the six-mass chain (the
# L₂ ladder). A shuffle count only ever scales a floating coefficient, so beyond `Int64` it is carried as `Float64`
# (the same number below 2^53).
#
#   T-M1  `_multiplicity`: `Int` when the product fits, `Float64` for a wide count or an `Int` overflow;
#   T-M2  the decode on an `Int128` plan whose counts exceed `Int64`: no throw, the counts as `Float64`;
#   T-M3  A(72, 2) on the two-DOF bridge (page 11's model): its solver plan is the `Int128` one (the path that threw),
#         the solve is finite, and on the words of A(64, 2) (an `Int` plan) its coefficients equal A(64, 2)'s.

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using MORFE.MultilinearMaps: MultilinearMap

const SPM = MORFETransientsWords.WordParametrisationMethod
const LOC = SPM
const WD = MORFETransientsWords.Words
const MI = MORFE.Multiindices

@testset "T-M1: the multiplicity is Int when it fits, Float64 otherwise" begin
    @test SPM._multiplicity(3, 5, 2) === 30
    @test SPM._multiplicity(3, Int128(5), 2) === 30
    @test SPM._multiplicity(3, Int128(2)^70, 2) === 6.0 * 2.0^70
    @test SPM._multiplicity(1, BigInt(10)^30, 1) === 1.0e30
    @test SPM._multiplicity(typemax(Int) ÷ 2, 3, 1) isa Float64          # the Int product would wrap
    @test SPM._multiplicity(typemax(Int) ÷ 2, 3, 1) ≈ 3.0 * (typemax(Int) ÷ 2)
end

# the two-DOF bridge with mass 2's ground spring modulated (page 11; the re-cut probe's re-cut 1)
const N = 2
const K = [18.5 -17.5; -17.5 18.5]
const C = (3 / 175) .* Matrix{Float64}(I, N, N) .+ (1 / 350) .* K
const B1 = ComplexF64[I(N) zeros(N, N); zeros(N, N) I(N)]
const A = ComplexF64[zeros(N, N) I(N); -K -C]
const BASE = NthOrderModel((-A, B1),
    (MultilinearMap((r, a, b, c) -> (r[N + 1] -= 7.7 * a[1] * b[1] * c[1]), (3,); fully_asymmetric = false),))
const MODEL = StochasticFullOrderModel(BASE,
    (LoadContribution(BASE;
        linear_terms = (ComplexF64[zeros(N, N) zeros(N, N);
                                   -0.5 .* [0.0 0.0; 0.0 1.0] zeros(N, N)],)),))
const VALUES, RIGHT = let
    vals, right = eigen(Matrix(A), Matrix(B1))
    o = sortperm(abs.(vals))
    vals = vals[o]
    right = right[:, o]
    V = zeros(ComplexF64, 2N)
    Rm = zeros(ComplexF64, 2N, 2N)
    for p in 1:N
        i, k = 2p - 1, 2p
        imag(vals[i]) < 0 && ((i, k) = (k, i))
        y = right[:, i]
        piv = argmax(abs.(y))
        y = y * (conj(y[piv]) / abs(y[piv]))
        V[2p - 1] = vals[i]
        V[2p] = conj(vals[i])
        Rm[:, 2p - 1] = y
        Rm[:, 2p] = conj.(y)
    end
    V, Rm
end
const LEFT = Matrix{ComplexF64}(inv(Matrix(B1) * RIGHT)')
const LAM = VALUES[1:2]
const MSET = MI.all_multiindices_up_to(2, 3; min_degree = 1)
const RES = resonance_set_from_graph_style(MSET, LAM, ComplexF64[], ComplexF64[], 1e-10)
const WEIGHTS = [2, 2]
function capped_words(L, r = 2)
    out = WD.Word[WD.Word(())]
    function grow(v, nd, n0)
        for ℓ in (0, 1)
            (ℓ == 0 && n0 >= L) && continue
            (ℓ == 1 && nd >= r) && continue
            u = vcat(v, ℓ)
            push!(out, WD.Word(Tuple(u)))
            grow(u, nd + (ℓ == 1), n0 + (ℓ == 0))
        end
    end
    grow(Int[], 0, 0)
    return out
end
function theorem_a_set(L)
    drop_time_leading_words(WordSet(capped_words(L); noise_count = 1, letter_weights = WEIGHTS))
end
function solve_on(ws)
    max_degree = maximum(sum(WEIGHTS[Int(l) + 1] for l in w.letters; init = 0)
    for w in ws.words)
    W0, R0 = SPM._deterministic_seed(MODEL, MSET, LAM, RIGHT[:, 1:2], LEFT[:, 1:2], RES;
        conjugate_permutation = [2, 1], show_progress = false)
    W, R = SPM.create_parametrisation_method_objects(W0, R0, ws; external_diffusion = external_diffusion(MODEL))
    caps = SPM._monomial_word_degree_caps(W.poly.multiindex_set, max_degree, nothing)
    cache = SPM._build_stochastic_solve_cache(
        MODEL, W, R, LEFT[:, 1:2], nothing, RES; word_degree_caps = nothing,
        max_word_degree = max_degree, resolved_word_degree_caps = caps)
    return SPM.solve_stochastic_coefficients!(
        W, R, MODEL, cache; max_word_degree = max_degree, conjugate_permutation = [2, 1],
        show_progress = false, truncation_report = false)
end

const SET64, SET72 = theorem_a_set(64), theorem_a_set(72)

@testset "T-M2: the decode accepts counts beyond Int64" begin
    plan = SPM._solver_shuffle_plan(SET72, Val(2))
    @test plan isa WD.ShufflePlan{2, Int128}                       # the plan the overflow came through
    @test maximum(e.multiplier for e in plan.entries) > typemax(Int)
    target = findfirst(
        t -> any(e -> e.multiplier > typemax(Int), WD.entries_for(plan, Int(WD.differentiate(SET72, t)[1]))),
        2:length(SET72)) + 1
    decoded = LOC._decode_coupling_entries!(
        LOC.DecodedCouplingEntry[], SET72, plan, LOC._target_word(SET72, target))
    @test !isempty(decoded)
    @test all(d -> d.multiplier isa Float64 && isfinite(d.multiplier), decoded)
    @test maximum(d.multiplier for d in decoded) > Float64(typemax(Int))
    @test SPM._solver_shuffle_plan(SET64, Val(2)) isa WD.ShufflePlan{2, Int}
end

@testset "T-M3: A(72, 2) solves, and agrees with A(64, 2) on A(64, 2)'s words" begin
    W64, R64 = solve_on(SET64)
    W72, R72 = solve_on(SET72)
    @test length(SET72) == 73 * 75 && length(SET64) == 65 * 67
    @test all(isfinite, coefficients(W72)) && all(isfinite, coefficients(R72))
    found = [WD.find_in_set(SET72, w) for w in SET64.words]
    @test all(!isnothing, found)
    ids = Int[something(i, 1) for i in found]
    @test isapprox(coefficients(W72)[:, :, :, ids], coefficients(W64);
        rtol = 1e-12, atol = 1e-14 * maximum(abs, coefficients(W64)))
    @test isapprox(coefficients(R72)[:, :, ids], coefficients(R64);
        rtol = 1e-12, atol = 1e-14 * maximum(abs, coefficients(R64)))
end

end
