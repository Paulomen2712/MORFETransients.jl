# test_fit_review_1214.jl — findings S04-03 and S04-18 of the review of 14 December 2026 (code_review_1214/FINDINGS.csv), each a
# wrong result without an error in candidate_1213b:
#   S04-03  backbone_rows read sensor row 1 for the trained amplitude, whatever the model's gauge row;
#   S04-18  the identified model's constructor took odd substeps under :midpoint (the kick off the midpoint), a gauge row that is
#           not a sensor, sizes that do not agree, and words that read later words.
@testset "review 14 Dec 2026: the gauge row and the identified model's invariants" begin
    h = 0.05
    n = 200
    path = vcat(fill(h, 1, n), 0.1 .* randn(MersenneTwister(5), 1, n))
    λ = [complex(-0.05, 1.3)]
    B = reshape(ComplexF64[0.8 + 0.1im], 1, 1)
    Φ = reshape(ComplexF64[0.3, 1 / sqrt(2)], 2, 1)     # the gauge row is sensor 2 (Φ[2, 1] = 1/√2); sensor 1 reads 0.3
    mk(; gauge = 2, substeps = 4, sampling = :midpoint, B = B, words = FP.WordSpec[]) = FP.IdentifiedModel(h, λ, B, Φ,
        zeros(ComplexF64, 1, 1), ComplexF64[], zeros(ComplexF64, 2, 0, 1), FP.IdentificationBlock[], Vector{ComplexF64}[],
        words, gauge, substeps, sampling)
    m = mk()
    Y = FP.simulate(m, path)
    rows = FP.backbone_rows(m, [(; path, Y)])
    # S04-03: the trained amplitude is the largest reading of the gauge row in the master's free run (row 2 here)
    @test rows[1][5] ≈ maximum(abs, Y[2, :]) rtol = 1.0e-12
    # S04-18: each broken invariant refused with a sentence
    @test_throws ArgumentError mk(; substeps = 3)
    @test_throws ArgumentError mk(; substeps = 5, sampling = :strang)
    @test mk(; substeps = 3, sampling = :hit).substeps == 3          # odd substeps are fine where the kick is at the sample
    @test_throws ArgumentError mk(; gauge = 3)
    @test_throws DimensionMismatch mk(; B = zeros(ComplexF64, 2, 1))
    @test_throws ArgumentError mk(; words = [FP.WordSpec(:product, 1, 2)])
    @test_throws ArgumentError mk(; words = [FP.WordSpec(:one, 1, -0.5), FP.WordSpec(:nest, 3, 1, -0.5)])
    @test mk(; words = [FP.WordSpec(:one, 1, -0.5), FP.WordSpec(:nest, 1, 1, -0.5)]).words[2].a == 1
end
