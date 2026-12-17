module ShuffleCounterTests
# The shuffle plans' multiplicity counters.
#
# The solver built every plan with `MT = Int` (`SolveCache.jl`), and `advance!` accumulates through `checked_add`, so the
# cubic plan of a word set holding the pure-drift word 0^44 threw `OverflowError` (page 41's box solve at
# K = 44: 5319103103659409400 + 5673709977236703360, the step 43 → 44 on 0^44). `shuffle_counter_type(set, Val(Q))`
# picks the width from the largest multiplicity the set can produce — the balanced multinomial of its longest word —
# `Int` where that fits (every set below the old overflow point: the plans, and so every solve, are unchanged bit for
# bit) and `Int128` / `BigInt` above.

using Test
import MORFETransients
import MORFETransientsWords
using MORFETransientsWords.Words
const WD = MORFETransientsWords.Words

tower(n) = Word(ntuple(_ -> 0, n)...)
"""The drift tower 0^0 … 0^nmax and the driver letter (noise_count 1, BV weights)."""
function tower_set(nmax)
    WordSet(Word[empty_word(); [tower(n) for n in 1:nmax]; Word(1)]; noise_count = 1, letter_weights = [
        2, 2])
end
multinomial(parts) = factorial(big(sum(parts))) ÷ prod(factorial(big(p)) for p in parts)

@testset "shuffle counters: the width is the set's (S2)" begin
    small = tower_set(20)
    big_ = tower_set(44)
    @testset "below the old overflow point: Int, plans unchanged" begin
        for Q in (2, 3)
            @test WD.shuffle_counter_type(small, Val(Q)) === Int
            a = WD.build_shuffle_plan(small, Val(Q); MT = WD.shuffle_counter_type(small, Val(Q)))
            b = WD.build_shuffle_plan(small, Val(Q); MT = Int)
            @test a.starts == b.starts && a.lengths == b.lengths && a.entries == b.entries
        end
        # the transport plan of a 44-letter set still fits Int (Q = 2 first overflows at length 67)
        @test WD.shuffle_counter_type(big_, Val(2)) === Int
    end
    @testset "the cubic plan of 0^44: the old width overflows, the chosen one is exact" begin
        @test_throws OverflowError WD.build_shuffle_plan(big_, Val(3); MT = Int)
        T = WD.shuffle_counter_type(big_, Val(3))
        @test T === Int128
        plan = WD.build_shuffle_plan(big_, Val(3); MT = T)
        id44 = big_.index[tower(44)]
        entries = collect(WD.entries_for(plan, id44))
        @test length(entries) == binomial(46, 2)              # every (a, b, c) with a + b + c = 44
        @test all(entries) do e
            parts = [length(big_.words[i]) for i in e.factor_indices]
            BigInt(e.multiplier) == multinomial(parts)
        end
        @test maximum(e -> BigInt(e.multiplier), entries) == multinomial([15, 15, 14]) >
              typemax(Int)
    end
    @testset "thresholds" begin
        @test WD.shuffle_counter_type(tower_set(43), Val(3)) === Int        # 43!/(15!14!14!) = 6.1e18 fits
        @test WD.shuffle_counter_type(tower_set(66), Val(2)) === Int        # C(66, 33) = 7.2e18 fits
        @test WD.shuffle_counter_type(tower_set(67), Val(2)) === Int128     # C(67, 33) = 1.4e19 does not
    end
end

end # module
