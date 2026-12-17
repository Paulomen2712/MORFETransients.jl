# test_review_1214.jl — two repaired faults: in an earlier version word_degree read past the grading's end under @inbounds, and the 4-argument WordSet took an index that gives a
# word another word's position (find_in_set then answered with the wrong word).
using Test, MORFETransientsWords
@testset "review 14 Dec 2026: word_degree and the WordSet index" begin
    @test word_degree(Word(1), [2, 1]) == 1
    @test_throws ArgumentError word_degree(Word(3), [2, 1])
    words = [Word(), Word(1), Word(2)]
    @test_throws ArgumentError WordSet(words, Dict(Word() => 1, Word(1) => 3, Word(2) => 2), [0, 1, 3], 2)
    @test_throws ArgumentError WordSet(words, Dict(Word() => 1, Word(1) => 2), [0, 1, 3], 2)
    s = WordSet(words, Dict(Word() => 1, Word(1) => 2, Word(2) => 3), [0, 1, 3], 2)
    @test s.words[MORFETransientsWords.Words.find_in_set(s, Word(1))] == Word(1)
end
