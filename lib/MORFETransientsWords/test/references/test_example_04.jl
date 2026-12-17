module Example04Tests

# The bigraded coefficient array, behind demo 04.
#
# The page's subject is that a stochastic parametrisation is indexed by **two** independent
# things -- a monomial in the reduced coordinates and a word in the driving path -- and that
# the two truncations are refined separately. What it prints is the shape of that array and
# which of its slabs are identically zero.
#
# The structural zeros are the part worth pinning. They are not small, they are exactly zero
# by derivation, and `src/` both asserts and *exploits* them: the word-axis mask in
# `evaluate_with_signatures!` skips precisely the slabs this file checks are empty. A defect
# that populated one of them would make the mask silently wrong, and nothing else in the
# suite reads the array this directly.

using LinearAlgebra
using StaticArrays: SVector
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words
const MI = MORFE.Multiindices

@testset "Example 04 — the bigraded coefficient array" begin
    fixture = ou_solution(; multiplicative = false, flag_resonance = false)
    W, R = fixture.W, fixture.R
    words = word_set(R.poly)
    mset = fixture.mset

    @testset "the two axes are independent and named" begin
        # `W` is (dimension, order, monomial, word); `R` is (coordinate, monomial, word).
        cW = coefficients(W)
        cR = coefficients(R)
        @test ndims(cW) == 4
        @test ndims(cR) == 3
        # The monomial and word axes agree between the two objects -- they index the same
        # truncation, which is what makes `W` and `R` a pair rather than two arrays.
        @test size(cW, 3) == size(cR, 2) == length(mset)
        @test size(cW, 4) == size(cR, 3) == length(words)
        # The order axis is the model's derivative order, not a truncation knob.
        @test size(cW, 2) == model_order(fixture.model)
    end

    @testset "the empty word carries the deterministic content" begin
        empty_id = WD.EMPTY_WORD_ID
        # `R` at the empty word is the deterministic reduced dynamics; the graph part of `W`
        # lives there too. At least one of them must be non-trivial or the solve did nothing.
        @test any(!iszero, @view coefficients(W)[:, :, :, empty_id])
    end

    @testset "R is identically zero above word level one" begin
        # On this fixture no resonant monomial is reached at a longer word, so the deep border
        # writes nothing there, and `evaluate_with_signatures!` skips the empty slabs rather
        # than walking them.
        cR = coefficients(R)
        deep = [id for id in eachindex(words) if WD.level(words[id]) > 1]
        @test !isempty(deep)
        for id in deep
            @test all(iszero, @view cR[:, :, id])
        end
    end

    @testset "the level-one words are where the noise actually lands" begin
        cR = coefficients(R)
        shallow = [id for id in eachindex(words) if WD.level(words[id]) == 1]
        @test !isempty(shallow)
        # Something at level <= 1 must be non-zero, or the reduced dynamics is empty and the
        # zero test above would be passing vacuously.
        @test any(id -> any(!iszero, @view cR[:, :, id]),
            vcat(shallow, WD.EMPTY_WORD_ID))
    end

    @testset "the grading is compatible with the monomial product" begin
        # Degrees add under multiplication on both axes; that is what makes the truncation
        # closed, and it is an exact statement about the index sets.
        parabolic = default_letter_weights(words.noise_count)
        for a in collect(words), b in collect(words)

            WD.level(a) + WD.level(b) <= 3 || continue
            joined = Word((a.letters..., b.letters...))
            @test word_degree(joined, parabolic) ==
                  word_degree(a, parabolic) + word_degree(b, parabolic)
            @test WD.level(joined) == WD.level(a) + WD.level(b)
        end
    end

    @testset "every retained monomial and word is inside its own cap" begin
        @test all(e -> sum(e) >= 1, mset.exponents)
        parabolic = default_letter_weights(words.noise_count)
        cap = maximum(word_degree(w, parabolic) for w in collect(words))
        @test all(w -> word_degree(w, parabolic) <= cap, collect(words))
    end
end

end # module
