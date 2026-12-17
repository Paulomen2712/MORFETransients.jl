"""
Module `Words` -- immutable word utilities for iterated Stratonovich integrals.

A `Word` stores a tuple of unsigned integer letters. The letter `0` denotes
the drift increment `dt`; positive letters denote noise increments `dW_k`.

The algebra follows the Stratonovich signature rules:

- deconcatenation: `dJ_I = J_prefix(I) o dW_last(I)`
- shuffle: `J_I * J_J = sum_K J_K`
- concatenation: `integral J_I o dW_i = J_{I*i}`

# File layout

| File | Contents |
|:-----|:---------|
| `Words.jl` | this file: `Word`, letters/prefix/differentiate |
| `WordSet.jl` | `WordSet`, index/prefix/child tables, iteration |
| `WordGeneration.jl` | graded word generation, and the word-set rules that restrict it |
| `ShuffleFactorisation.jl` | `ShufflePlan`, `shuffle_factorisations_asymmetric` |

`Word` sits in this file rather than in one of its own because it fixes `Letter` and
`WordID`, the storage widths the other three build their tables out of: whatever holds it
has to be read first anyway.
"""
module Words

import MORFE.Multiindices: find_in_set

export Word, empty_word, time_word,
       level, load_letter_count, time_letter_count, degree,
       word_degree, default_letter_weights, bounded_variation_letter_weights,
       regularity_letter_weights,
       letters, prefix, last_letter, differentiate, append_letter,
       WordSet,
       child_id, foreach_child, word_ids_at_degree,
       truncation_boundary, truncation_boundary_report,
       words_up_to_level, words_up_to_degree,
       is_input_admissible, is_time_leading, drop_time_leading_words,
       find_in_set,
       shuffle_factorisations_asymmetric

# One word, and the storage widths the rest of the module builds its tables out of --
# as against `WordSet.jl`'s how a whole collection of them is stored and indexed.
#
# A letter is an unsigned integer: `0` is the drift increment `dt`, and `k > 0` is the
# noise increment `dW_k`. Two different sizes are attached to every word and they are
# easy to confuse:
#
#   level  = number of letters                      -- how many integrations
#   degree = sum of the per-letter weights          -- what truncation counts
#
# A `Word` carries neither. It is its letters and nothing else, because degree is not a
# property of a word: it is a property of a word *under a grading*, and the grading is
# a per-channel weight vector owned by the `WordSet`. For a Wiener channel the weight
# is 1 and for the drift letter it is 2 -- the Wiener scaling, where over a step `h` one
# has `dt ~ h` and `dW ~ sqrt(h)` -- but a bounded-variation channel weighs 2 like the
# drift letter, and a set may mix the two. `level` is what the signature recurrence
# divides by and is grading-independent.

# The two storage widths, fixed rather than parameterised.
#
# They were type parameters, `Word{Letter}` and `WordSet{Letter, IDT}`, and outside
# `test/` no value but these two ever reached them. `Letter` in particular is not merely
# unused generality but unreachable: `_validate_generation_arguments` rejects
# `noise_count > typemax(Letter)`, so no generator can emit a word needing a wider letter,
# and a hand-built wider `Word` could not be put in a set the solver would accept.
#
# `WordID` bounds the number of words a set may hold, and `WordGeneration` checks the
# count against `typemax(WordID)` before it builds anything. Widening either is a source
# change, which is the honest description of what it always was.
const Letter = UInt8
const WordID = UInt32

"""
    Word(letters...)

An immutable word of increment labels, indexing one iterated Stratonovich integral.

Letter `0` is the drift increment `dt`; letter `k > 0` is the noise increment `dW_k`.
`Word(1, 0, 2)` is therefore the integral against `dW_1 dt dW_2`, read left to right.

Equality and hashing forward to the letter tuple, so words compare structurally and
are usable as dictionary keys.

A word has no degree of its own — see [`word_degree`](@ref), which takes the grading
as an argument, and [`WordSet`](@ref), which owns one grading and tabulates the degree
of every word it stores under it.
"""
struct Word
    letters::Tuple{Vararg{Letter}}

    Word(xs::Tuple{Vararg{Letter}}) = new(xs)
end

# Build a word from integer letter labels, normalizing to the internal letter type.
Word(xs::Integer...) = Word(xs)
function Word(xs::Union{Tuple{Vararg{Integer}}, AbstractVector{<:Integer}})
    Word(Tuple(Letter(x) for x in xs))
end

"""
    default_letter_weights(noise_count) -> Vector{Int}

The **parabolic grading**: the drift letter weighs 2, every noise channel weighs 1.
Indexed by `letter + 1`, so entry 1 is the drift letter's weight. This is what every
constructor here assumes when no grading is supplied.

It is the Kloeden–Platen hierarchical set: over a step `h` one has `dt ~ h` and
`dW ~ sqrt(h)`, so a word's degree is the power of `sqrt(h)` its integral carries and a
degree cap of `2n` is what a strong order `n` truncation needs.

# The name, and the name it must not have

Call it **parabolic** — the standard term for this weighting in the rough-path and SPDE
literature, where it is the homogeneous grading at `p = 2`;
[`bounded_variation_letter_weights`](@ref) is the same grading at `p = 1`. "Wiener
grading" is also correct and says what the letters *are* rather than what they *cost*.

It is not the "Itô grading": the weighting counts half-powers of `dt` and is the same in
Itô and Stratonovich calculus — a statement about path regularity, not about the integral.

The public identifier remains `default_letter_weights` for compatibility; ``parabolic''
is the mathematical name of the grading, not a pending API rename.
"""
function default_letter_weights(noise_count::Integer)
    regularity_letter_weights(fill(0.5, Int(noise_count)))
end

"""
    bounded_variation_letter_weights(noise_count) -> Vector{Int}

The grading in which every channel is of bounded variation: all weights are 2, so a
degree cap of `2n` admits exactly the words of level at most `n`. Truncating by degree
under this grading and truncating by level are the same truncation.
"""
function bounded_variation_letter_weights(noise_count::Integer)
    regularity_letter_weights(fill(1.0, Int(noise_count)))
end

"""
    regularity_letter_weights(α::AbstractVector{<:Real}) -> Vector{Int}

The **regularity grading**: one Hölder regularity `α_ℓ` per input letter —
a Wiener letter `½`, a bounded-variation letter `1`, a fractional Brownian letter `H` — and the
letter's weight `round(Int, 2α_ℓ)`, the power of `√h` its increment carries over a step `h`. The
drift letter is regularity 1 (weight 2). Indexed by `letter + 1`, as every grading here.

[`default_letter_weights`](@ref) is `regularity_letter_weights(fill(½, m))` (`[2, 1, …, 1]`) and
[`bounded_variation_letter_weights`](@ref) is `regularity_letter_weights(fill(1, m))`
(`[2, 2, …, 2]`); both are kept as thin wrappers, bit-identical to what they returned before. A
mixed channel set — a Wiener gust beside a recorded (BV) load — is `regularity_letter_weights([½, 1])`
= `[2, 1, 2]`. A regularity whose doubled value is not an integer is rounded (`H = 0.3` → weight 1);
the grading is integer by construction of the word sets.
"""
function regularity_letter_weights(α::AbstractVector{<:Real})
    all(a -> 0 < a <= 1, α) || throw(ArgumentError(
        "regularity_letter_weights: every input letter's regularity must lie in (0, 1]; got $α."))
    return vcat(2, Int[max(1, round(Int, 2 * a)) for a in α])
end

"""
    word_degree(w::Word, weights) -> Int

The degree of `w` under the grading `weights`, which costs letter `k` at
`weights[k + 1]`. This is the size truncation is expressed in, and it is **not**
[`level`](@ref): under the default grading `Word(0)` has degree 2 and level 1.

The grading is an argument rather than a property of `w` because the same letters mean
different truncation orders in different driving-path regimes -- see
[`default_letter_weights`](@ref) and [`bounded_variation_letter_weights`](@ref). A
[`WordSet`](@ref) fixes one grading and tabulates this for every word it holds, which
is what the hot paths read.
"""
@inline function word_degree(w::Word, weights::AbstractVector{<:Integer})
    total = 0
    n = length(weights)
    for letter in w.letters
        k = Int(letter) + 1
        # a letter beyond the grading was read past the end of `weights` under @inbounds
        1 <= k <= n || throw(ArgumentError(
            "word_degree: letter $(Int(letter)) of $(w) has no weight; the grading has $n entries (letters 0 to $(n - 1))"))
        total += Int(@inbounds weights[k])
    end
    return total
end

"""
    empty_word() -> Word

The zero-letter word. Its iterated integral is `1`, and it is where the deterministic
solution is stored in a stochastic parametrisation.
"""
empty_word() = Word(())

"""
    time_word() -> Word

The one-letter drift word `dt`, of level 1 and of degree `weights[1]` under any
grading -- 2 under the default one.
"""
time_word() = Word(0)

"""
    letters(w::Word) -> Tuple

The letter tuple, in integration order. `0` is `dt`, `k > 0` is `dW_k`.
"""
letters(w::Word) = w.letters
Base.length(w::Word) = length(w.letters)
Base.isempty(w::Word) = isempty(w.letters)
Base.firstindex(::Word) = 1
Base.lastindex(w::Word) = length(w)
Base.getindex(w::Word, i::Int) = w.letters[i]
function Base.getindex(
        w::Word, indices::AbstractUnitRange{<:Integer}
)
    Word(w.letters[indices])
end

function Base.iterate(w::Word, state = 1)
    state > length(w) ? nothing : (w.letters[state], state + 1)
end

Base.:(==)(a::Word, b::Word) = a.letters == b.letters
Base.isequal(a::Word, b::Word) = a == b
Base.hash(w::Word, h::UInt) = hash(w.letters, h)

function Base.show(io::IO, w::Word)
    if isempty(w)
        print(io, "Word()")
    else
        print(io, "Word(", join(Int.(w.letters), ", "), ")")
    end
end

"""
    level(w::Word) -> Int

Number of letters, i.e. how many nested integrations `w` denotes. Equal to
`length(w)`. This is the divisor in the straight-segment signature recurrence, and it
is **not** [`word_degree`](@ref).
"""
@inline level(w::Word) = length(w)

"""
    time_letter_count(w::Word) -> Int

How many `dt` letters `w` carries. Counted from the letters: no grading enters, since
letter `0` is the drift letter whatever it weighs.
"""
@inline time_letter_count(w::Word) = count(iszero, w.letters)

"""
    load_letter_count(w::Word) -> Int

How many `dW` letters `w` carries, over all channels together.

⚠ Distinct from `WordSet.noise_count`, which is the number of driving *channels* the
set is built over, not a property of one word.
"""
@inline load_letter_count(w::Word) = length(w) - time_letter_count(w)

"""
    word_precede(a, b, weights)

Stochastic graded lexicographic order under the grading `weights`: compare degree
first, then signature level, then lexicographic letter order.

There is deliberately no `isless(::Word, ::Word)`. Two words have no order until a
grading is named, and the one place words are sorted -- [`WordSet`](@ref)
construction -- holds the grading.
"""
@inline function word_precede(
        a::Word, b::Word, weights::AbstractVector{<:Integer})
    wa, wb = word_degree(a, weights), word_degree(b, weights)
    wa != wb && return wa < wb
    la, lb = length(a), length(b)
    la != lb && return la < lb
    return a.letters < b.letters
end

"""
    prefix(w::Word) -> Word

`w` with its last letter removed; the empty word when `w` has at most one letter.

Together with [`last_letter`](@ref) this is the deconcatenation the Stratonovich rules
run on: `dJ_w = J_{prefix(w)} ∘ dW_{last_letter(w)}`.
"""
function prefix(w::Word)
    length(w) <= 1 ? Word(()) : Word(w.letters[1:(end - 1)])
end

"""
    last_letter(w::Word) -> Letter

The final letter, the one the outermost integration is against. Throws on the empty
word, which has none.
"""
@inline function last_letter(w::Word)
    return last(w.letters)
end

"""
    differentiate(w::Word) -> (prefix, last_letter)

Split `w` into everything but its last letter and that letter, in one call. The
`WordSet` method of the same name returns IDs instead and is what the solve uses;
this one is for a `Word` held on its own.
"""
function differentiate(w::Word)
    @assert !isempty(w) "Cannot differentiate an empty word"
    return prefix(w), last_letter(w)
end

"""
    append_letter(w::Word, i) -> Word

`w` extended by one letter `i` on the right, the inverse of [`prefix`](@ref).
"""
function append_letter(w::Word, i::Integer)
    return Word((w.letters..., Letter(i)))
end

include("WordSet.jl")
include("WordGeneration.jl")
include("ShuffleFactorisation.jl")


end # module
