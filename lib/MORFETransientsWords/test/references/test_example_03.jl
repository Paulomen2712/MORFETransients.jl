module Example03Tests

# The shuffle identity, behind demo 03.
#
# `J_u · J_v = Σ_{w ∈ u ⧢ v} J_w` is the algebraic fact the whole polynomial machinery rests
# on: it is what lets a product of two parametrisation terms be re-expressed in the same
# basis of words, and it is the reason the package's integrals are Stratonovich rather than
# Itô. It holds exactly, so it is asserted to roundoff.
#
# Two channels, because that is where the identity stops being trivial: `J₁₂` and `J₂₁` are
# distinct integrals whose sum is `J₁J₂`, and a one-channel test cannot see the difference.

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const WD = MORFETransientsWords.Words
const SEED = 20250815

@testset "Example 03 — the shuffle product" begin
    dt, n_steps = 0.01, 100
    rng = MersenneTwister(SEED)
    inc = zeros(3, n_steps)
    inc[1, :] .= dt
    inc[2, :] .= sqrt(dt) .* randn(rng, n_steps)
    inc[3, :] .= 0.08 / n_steps          # a bounded-variation second channel

    words = WD.words_up_to_level(2, 4)
    plan = SignaturePlan(words)
    history = window_signatures(inc, plan; restart_steps = n_steps)
    J(w) = real(history[WD.find_in_set(words, w), end])

    @testset "both channels are live" begin
        # A dead channel would make every identity below hold trivially.
        @test abs(J(Word(1))) > 1e-6
        @test abs(J(Word(2))) > 1e-6
    end

    @testset "the identities the page prints" begin
        # Square of a single letter: the only interleaving is the doubled word, twice.
        @test J(Word(1)) * J(Word(1))≈2 * J(Word(1, 1)) rtol=1e-10
        # Two distinct letters: two interleavings, each once.
        @test J(Word(1)) * J(Word(0))≈J(Word(1, 0)) + J(Word(0, 1)) rtol=1e-10
        @test J(Word(1)) * J(Word(2))≈J(Word(1, 2)) + J(Word(2, 1)) rtol=1e-10
        # Letter against a two-letter word: three interleavings, one of them doubled.
        @test J(Word(1)) * J(Word(1, 0))≈2 * J(Word(1, 1, 0)) + J(Word(1, 0, 1)) rtol=1e-10
        @test J(Word(1, 2)) * J(Word(1))≈2 * J(Word(1, 1, 2)) + J(Word(1, 2, 1)) rtol=1e-10
    end

    @testset "order matters, and the two orderings still sum correctly" begin
        @test Word(1, 2) != Word(2, 1)
        @test J(Word(1, 2)) != J(Word(2, 1))
        @test J(Word(1)) * J(Word(2))≈J(Word(1, 2)) + J(Word(2, 1)) rtol=1e-10
    end

    @testset "the identity holds for every pair the word set can express" begin
        # The interleavings are enumerated here, recursively and independently of the
        # package: either the last letter of the shuffle came from `u` or from `v`. Writing
        # the oracle out is the point -- checking `src/`'s factorisation against `src/`'s
        # own plan would assert only that it is self-consistent.
        function shuffles(u::Vector{Int}, v::Vector{Int})
            isempty(u) && return [v]
            isempty(v) && return [u]
            from_u = [vcat(w, u[end]) for w in shuffles(u[1:(end - 1)], v)]
            from_v = [vcat(w, v[end]) for w in shuffles(u, v[1:(end - 1)])]
            return vcat(from_u, from_v)
        end
        letters_of(w) = Int.(collect(WD.letters(w)))

        singles = [Word(0), Word(1), Word(2)]
        doubles = [Word(1, 1), Word(1, 2), Word(2, 1), Word(1, 0), Word(0, 1)]
        checked = 0
        for u in singles, v in vcat(singles, doubles)

            interleavings = shuffles(letters_of(u), letters_of(v))
            # Only pairs whose every interleaving is retained can be checked: a truncated
            # set would drop a term and the identity would fail for a reason that is not a
            # defect.
            all(l -> WD.find_in_set(words, Word(l...)) !== nothing, interleavings) ||
                continue
            predicted = sum(J(Word(l...)) for l in interleavings)
            @test J(u) * J(v)≈predicted rtol=1e-9
            checked += 1
        end
        # A vacuous loop would pass silently.
        @test checked >= 20
    end

    @testset "the precomputed plan is the one-off query" begin
        # The plan caches the same enumeration the query performs. If the two ever drift the
        # solve silently uses a wrong factorisation, and no figure would reveal it.
        for target in (Word(1, 1), Word(1, 2), Word(1, 1, 0))
            prefix_word = WD.prefix(target)
            prefix_id = WD.find_in_set(words, prefix_word)
            cached = WD.entries_for(WD.build_shuffle_plan(words, Val(2); MT = Int), prefix_id)
            queried = shuffle_factorisations_asymmetric(words, prefix_word, 2)
            @test Set((e.factor_indices, e.multiplier) for e in cached) ==
                  Set((e.factor_indices, e.multiplier) for e in queried)
        end
    end
end

end # module
