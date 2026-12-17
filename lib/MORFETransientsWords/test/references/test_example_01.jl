module Example01Tests

# The combinatorics behind demo 01 — the level/degree distinction, asserted.
#
# Demo 01 exists to establish that a word's **level** (its letter count) and its **degree**
# (its weighted count) are different numbers, and every later page's truncation is stated in
# one or the other. Until `results/` became a tracked artefact nothing checked it, and the
# page's whole content is a set of exact counts, so it is the cheapest thing in the
# repository to pin.
#
# **No tolerances appear below.** Every claim here is a combinatorial identity or an integer
# count, so a tolerance would be a place for a defect to hide rather than a concession to
# floating point.

using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words

@testset "Example 01 — words, level and grading" begin
    @testset "level counts letters and the empty word has none" begin
        @test WD.level(empty_word()) == 0
        @test WD.level(Word(0)) == 1
        @test WD.level(Word(1)) == 1
        @test WD.level(Word(1, 0)) == 2
        @test WD.level(Word(1, 0, 1)) == 3
        # Drift and noise letters partition the level.
        for w in (empty_word(), Word(0), Word(1), Word(1, 0), Word(0, 1), Word(1, 0, 1))
            @test WD.time_letter_count(w) + WD.load_letter_count(w) == WD.level(w)
        end
    end

    @testset "a word is a sequence, not a multiset" begin
        # The page's sharpest single line: order matters, so these name different integrals.
        @test Word(1, 2) != Word(2, 1)
        @test Word(1, 0) != Word(0, 1)
    end

    @testset "prefix and last_letter invert append_letter" begin
        w = Word(1, 0, 1)
        @test WD.prefix(w) == Word(1, 0)
        @test Int(WD.last_letter(w)) == 1
        @test WD.append_letter(WD.prefix(w), WD.last_letter(w)) == w
    end

    @testset "the two gradings, and where they disagree" begin
        parabolic = default_letter_weights(1)
        bv = bounded_variation_letter_weights(1)
        @test parabolic == [2, 1]
        @test bv == [2, 2]

        # Under the parabolic grading a drift letter costs 2 and a noise letter 1, so degree
        # is neither the level nor a multiple of it.
        @test word_degree(Word(1), parabolic) == 1
        @test word_degree(Word(0), parabolic) == 2
        @test word_degree(Word(1, 1), parabolic) == 2
        @test word_degree(Word(1, 0), parabolic) == 3
        @test word_degree(Word(0, 0), parabolic) == 4

        # Under the bounded-variation grading degree is exactly twice the level, which is
        # what makes truncating by degree and truncating by level the same truncation there.
        for w in (Word(1), Word(0), Word(1, 1), Word(1, 0), Word(0, 0), Word(1, 0, 1))
            @test word_degree(w, bv) == 2 * WD.level(w)
        end
    end

    @testset "capping by level and capping by degree are different sets" begin
        # Over one channel there are two letters, so words of level <= L number 2^(L+1) - 1.
        for cap in 1:6
            @test length(words_up_to_level(1, cap)) == 2^(cap + 1) - 1
        end
        # The degree cap admits strictly fewer, and the gap widens: this is the page's figure.
        for cap in 4:9
            by_level = length(words_up_to_level(1, cap))
            by_degree = length(words_up_to_degree(1, cap))
            @test by_degree < by_level
        end
        # Both are monotone in the cap, and neither refines the other.
        @test issorted([length(words_up_to_level(1, c)) for c in 1:8])
        @test issorted([length(words_up_to_degree(1, c)) for c in 1:8])
    end

    @testset "every retained word respects the cap it was generated under" begin
        parabolic = default_letter_weights(1)
        for cap in 1:9
            set = words_up_to_degree(1, cap)
            @test all(w -> word_degree(w, parabolic) <= cap, collect(set))
            level_set = words_up_to_level(1, cap)
            @test all(w -> WD.level(w) <= cap, collect(level_set))
        end
    end
end

end # module
