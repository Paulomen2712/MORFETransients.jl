# ---------------------------------------------------------------------------
# Direct graded word generation
# ---------------------------------------------------------------------------
#
# Which words to build, as against `WordSet.jl`'s what a word set is. The two share
# only the constructor call at the boundary.
#
# Every set produced here is closed under taking substrings -- which is what lets
# Chen's identity split a word without a membership test -- and prefix-closed, which is
# what makes the child table a total function.
#
# Generation is direct rather than enumerate-then-filter. The bounds are on level and
# degree at once, and a letter can cost more than one degree, so enumerating by level
# and discarding on degree would build a much larger set to throw most of it away.
#
# The grading is a per-channel weight vector, not a hardcoded 2-for-drift and
# 1-for-noise. Nothing here reads a letter's cost from anywhere but that vector, so a
# bounded-variation channel, or a mix of Wiener and bounded-variation channels, is the
# same code path with a different argument.

# ---------------------------------------------------------------------------
# Word-set rules
# ---------------------------------------------------------------------------
#
# *Which* words a generated set may contain, over and above the level and degree caps
# -- as against the caps themselves, which are arithmetic on the grading. A rule is a
# predicate on words; the generator prunes on it at every slot rather than filtering at
# the leaf, which is sound exactly because a rule is required to be prefix-closed.
#
# The requirement is not a convenience. `WordSet` construction rejects a set that is not
# prefix-closed (`_build_prefix_data`), the child table is a total function only on a
# prefix-closed set, and `SignaturePlan` additionally needs closure under contiguous
# substrings for Chen's identity. A rule that is closed under *subsequences* gives all
# three at once, and both rules shipped here are.
#
# Two rules: `:all` and `:input`.

"""Every word the caps admit; the rule that restricts nothing."""
struct AllWordsRule end

"""
    is_input_admissible(w::Word) -> Bool

The **input word rule**, `word_rule = :input`: `w`
is admissible when it is the empty word, the pure drift word `Word(0)`, or a word over the
**input letters only** — every channel, cross-channel words included, no drift letter
anywhere. So `(g, s)` is admitted and `(g, 0)` is not.

It is the word rule of a chart with kept slaves: the drift letter is never expanded as a word; its
content on the masters and kept slaves is carried exactly by their reduced flow (the `q` pairs integrate
`e^{ΛΔt}`), so no drift tower is ever formed. Words that start with the time letter are left
out as well: their coefficients vanish (Section 4.4 of the thesis; see [`is_time_leading`](@ref)), which is tested
directly on the solved chart and reduced field, so admitting them would buy zeros.

**Closed under subsequences**, hence prefix-, substring- and shuffle-factor-closed: a
subsequence of a drift-free word is drift-free, and `()`, `(0)` have only themselves and `()`.
"""
is_input_admissible(w::Word) = _is_input_admissible(letters(w), length(w))

@inline function _is_input_admissible(source, len::Int)
    len == 0 && return true
    @inbounds begin
        len == 1 && iszero(source[1]) && return true
        for position in 1:len
            iszero(source[position]) && return false
        end
    end
    return true
end

"""[`is_input_admissible`](@ref) as a rule object."""
struct InputWordRule end

"""
    _resolve_word_rule(rule::Symbol) -> rule object

Normalise the `word_rule` keyword: `:all` (the default) or `:input`, and an error naming both
otherwise. Both rules are closed under subsequences, so the generator's prefix pruning is
exact and every set it builds is prefix-, substring- and shuffle-factor-closed.
"""
function _resolve_word_rule(rule::Symbol)
    rule === :all && return AllWordsRule()
    rule === :input && return InputWordRule()
    throw(ArgumentError("unknown word_rule :$rule; expected :all or :input."))
end
_resolve_word_rule(rule::AllWordsRule) = rule
_resolve_word_rule(rule::InputWordRule) = rule

# The scratch-buffer form every rule is asked in: are the first `len` letters of
# `buffer` an admissible word? `AllWordsRule` compiles away; the input rule is a loop over
# the buffer.
@inline _rule_admits(::AllWordsRule, ::Vector{Letter}, ::Int) = true
@inline function _rule_admits(::InputWordRule, buffer::Vector{Letter}, len::Int)
    return _is_input_admissible(buffer, len)
end

# ---------------------------------------------------------------------------
# Theorem A: time-leading words
# ---------------------------------------------------------------------------

@doc raw"""
    is_time_leading(w::Word) -> Bool

True when `w` starts with the time letter `0` and is not the time word `(0)` itself — a
**time-leading** word, `w = (0)·J` with `J ≠ ∅`.

**Words that start with the time letter** (Section 4.4 of the thesis). Every time-leading word carries nothing: `W_{γ,w} = 0` and `R_{γ,w} = 0` at every
monomial `γ`, for any model the solver accepts (drift, diffusion and external fields that do not
depend on `t` explicitly).

*Proof (induction on the degree of `w`).* The slot `(γ, w)`, `w = P·ℓ`, is the bordered
homological equation `L_γ(W_{γ,w}, R_{γ,w}) = q_{γ,w}` with
`q_{γ,w} = [F_ℓ(W)]_{γ,P} − B T_{γ,w}`: `F_ℓ` is the drift (`ℓ = 0`) or channel-`ℓ` diffusion
field on the products of chart coefficients `W_{u₁} ⋯ W_{u_k}` whose words shuffle to `P`, and
`T` collects the transport products `∂W_{u} · R_{v·ℓ}` with `P ∈ u ⧢ v`, the unknown pair
`(u, v) = (∅, P)` excepted. Since `|w| ≥ 2`, `P` starts with `0`, and a word of a shuffle
`u ⧢ v` starts with the first letter of `u` or of `v`. So every product has a factor that
supplies `P`'s first letter: a `W_u` with `u` time-leading of lower degree or `u = (0)`
(`W_{(0)} = 0`: the time word's chart coefficient is zero, the drift lives in `R_{(0)}`), or an
`R_{v·ℓ}` with `v ≠ ∅` starting with `0`, so `v·ℓ` time-leading of lower degree than `w`
(`v = P` forces `u = ∅`, the excepted pair). By induction every such factor is zero, hence
`q_{γ,w} = 0` and the bordered solve returns `(0, 0)`. The base case is the same argument at
`w = (0)·ℓ`, where `P = (0)` and the only factors are `W_{(0)} = 0` and `R_{v·ℓ}` with `v = (0)`,
which is `w` itself. ∎

In words: `S_{(0)·J}(t) = ∫ τ dX_J`-type integrals weigh the time elapsed **before** the first
driver increment, and an autonomous chart cannot depend on that. The rule is exact — it removes
zeros, not content — and it is not a keyword: the solver's truncation [`words_up_to_degree`](@ref)
applies it ([`drop_time_leading_words`](@ref)) and the solver writes the zeros of the time-leading words it
keeps without solving them.
"""
is_time_leading(w::Word) = _is_time_leading(letters(w))
@inline _is_time_leading(source) = length(source) >= 2 && iszero(@inbounds source[1])

# Test-only switch (the equivalence test solves "the old way" with it off); never a keyword.
const _THEOREM_A = Ref(true)

# Which words a Theorem-A reduction keeps: every word that is not time-leading, and a
# time-leading `u` only while some noise letter `x` has `x·u` in the set. That is the
# subsequence closure of the non-time-leading words (plus `∅` and `(0)`): a set closed under
# subsequences and cut by caps that only grow with a letter added (degree, level, letter
# counts) keeps `u` exactly when it is a contiguous substring of a kept word, which is what
# `SignaturePlan`'s Chen identity needs of the set. Kept time-leading words are zero by
# Theorem A all the same; the solver clears them instead of solving them.
function _theorem_a_mask(words::AbstractVector{Word}, index::AbstractDict{Word}, noise_count::Integer)
    keep = trues(length(words))
    for (k, w) in enumerate(words)
        source = letters(w)
        _is_time_leading(source) || continue
        keep[k] = any(x -> haskey(index, Word((Letter(x), source...))), 1:noise_count)
    end
    return keep
end

"""
    drop_time_leading_words(set::WordSet) -> WordSet

`set` without the time-leading words it does not need ([`is_time_leading`](@ref); Section 4.4 of the thesis):
the subsequence closure of its non-time-leading words, `∅` and `(0)`. `set` must be closed under
subsequences (every generated set is; so are the capped families of the investigations), and
the result is again. The coefficients the solver returns on the result are the full set's on
the shared words, bit for bit, and the dropped words' are zero.
[`words_up_to_degree`](@ref) applies it already (`words_up_to_level`, a signature
convenience, does not); this is for sets built by hand.
"""
function drop_time_leading_words(set::WordSet)
    keep = _theorem_a_mask(set.words, set.index, set.noise_count)
    all(keep) && return set
    return WordSet(set.words[keep]; noise_count = set.noise_count, presorted_unique = true,
        letter_weights = set.letter_weights)
end

function _validate_generation_arguments(
        noise_count::Int,
        max_level::Int,
        max_degree::Int
)
    noise_count >= 0 ||
        throw(ArgumentError("noise_count must be non-negative"))
    noise_count <= Int(typemax(Letter)) || throw(ArgumentError(
        "noise_count must not exceed $(Int(typemax(Letter))) " *
        "for the $(Letter) word representation"))
    max_level >= 0 ||
        throw(ArgumentError("max_level must be non-negative"))
    max_degree >= 0 ||
        throw(ArgumentError("max_degree must be non-negative"))
    return nothing
end

"""
    _check_enumeration_fits(alphabet_size, max_level)

Throw if the number of strings of length at most `max_level` over an alphabet of
`alphabet_size` letters does not fit in an `Int`.

The count itself is not returned and no caller wants it: the whole effect is that the
`checked_mul`/`checked_add` below raise `OverflowError` before a traversal nobody outlives
is started. Computing the count is how the check is spelled, not what it is for.
"""
function _check_enumeration_fits(alphabet_size::Int, max_level::Int)
    alphabet_size == 0 && return nothing
    if alphabet_size == 1
        Base.Checked.checked_add(max_level, 1)
        return nothing
    end

    total = 1
    words_at_level = 1
    for _ in 1:max_level
        words_at_level = Base.Checked.checked_mul(
            words_at_level, alphabet_size)
        total = Base.Checked.checked_add(total, words_at_level)
    end
    return nothing
end

"""
    _walk_graded_words(emit, scratch, slot, Val(level), budget, alphabet, weights,
                       wmin, wmax, rule)

Enumerate every word of exactly `level` letters whose weighted degree is exactly the
initial `budget` and which `rule` admits, in ascending letter order, calling
`emit(scratch, Val(level))` on each. `alphabet` is `0:noise_count` or `1:noise_count`,
and `weights[k + 1]` is what letter `k` costs.

Both passes of generation go through this: one counts, one writes. Sharing the
recursion is what makes the count exact for **any** weight vector and **any**
prefix-closed rule without a closed form per case, and what guarantees the counted and
written sets cannot disagree.

The pruning is the whole algorithm. After spending `cost` on this slot, `rest` slots
remain and must absorb exactly `budget`; they can absorb between `rest * wmin` and
`rest * wmax`, so anything outside that is dead and is cut here rather than at the
leaf. Both comparisons are written as divisions so that a large weight cannot
overflow the product.

The rule prunes on the same footing, and for the same reason it is required to be
prefix-closed: `scratch[1:slot]` is a prefix of every word this subtree can reach, so
an inadmissible prefix has no admissible extension and the whole subtree is dead. A
rule that is not prefix-closed silently loses the admissible words below a rejected
prefix — which is why `_resolve_word_rule` documents the requirement and `WordSet`
construction checks the result.
"""
function _walk_graded_words(
        emit::F,
        scratch::Vector{Letter},
        slot::Int,
        target_level::Val{Level},
        budget::Int,
        alphabet::UnitRange{Int},
        weights::Vector{Int},
        wmin::Int,
        wmax::Int,
        rule::R
) where {F, Level, R}
    if slot > Level
        iszero(budget) && emit(scratch, target_level)
        return nothing
    end

    rest = Level - slot
    @inbounds for letter in alphabet
        remaining = budget - weights[letter + 1]
        remaining < 0 && continue
        (rest <= fld(remaining, wmin)) & (cld(remaining, wmax) <= rest) || continue
        scratch[slot] = Letter(letter)
        _rule_admits(rule, scratch, slot) || continue
        _walk_graded_words(
            emit, scratch, slot + 1, target_level, remaining,
            alphabet, weights, wmin, wmax, rule)
    end
    return nothing
end

"""
    _build_graded_word_set(
        noise_count, max_level, max_degree;
        include_dt=true, letter_weights=default_letter_weights(noise_count),
        word_rule=:all)

Build a word set directly in `(degree, level, lexicographic)` order: every word whose
signature level is at most `max_level`, whose degree under `letter_weights` is at
most `max_degree`, and which `word_rule` admits, over the alphabet
`0, 1, ..., noise_count` — or `1, ..., noise_count` when `include_dt` is false.

The emission order is already the storage order, so the words vector goes to the
`WordSet` constructor without a sort. A rule removes words and reorders none, so that
stays true under one.

The two pre-guards below bound the *unrestricted* enumeration. A rule only ever
removes words, so an unrestricted bound is still a bound; they are deliberately not
tightened by the rule, because a guard that depended on the rule would be a second
place the rule has to be right.
"""
function _build_graded_word_set(
        noise_count::Int,
        max_level::Int,
        max_degree::Int;
        include_dt::Bool = true,
        letter_weights::Vector{Int} = default_letter_weights(noise_count),
        word_rule::Symbol = :all,
        theorem_a::Bool = true
)
    _validate_generation_arguments(noise_count, max_level, max_degree)
    _validate_letter_weights(letter_weights, noise_count)

    rule = _resolve_word_rule(word_rule)

    alphabet = include_dt ? (0:noise_count) : (1:noise_count)
    # An empty alphabet admits only the empty word, and the loops below would
    # otherwise run to `max_degree` looking for words that cannot exist.
    if isempty(alphabet)
        return _empty_alphabet_word_set(noise_count, letter_weights)
    end
    wmin = minimum(letter_weights[letter + 1] for letter in alphabet)
    wmax = maximum(letter_weights[letter + 1] for letter in alphabet)

    # The cheapest letter bounds how long a word can be, and the dearest bounds how
    # much degree that many letters can carry. Both caps only trim dead iterations;
    # the pruning inside the recursion is what makes the enumeration exact.
    level_cap = min(max_level, fld(max_degree, wmin))
    degree_cap = level_cap >= cld(max_degree, wmax) ? max_degree : level_cap * wmax

    # Two pre-guards, both before any traversal. The cheapest letter repeated fills
    # every length from zero to `level_cap`, so the set holds at least `level_cap + 1`
    # words; and `_check_enumeration_fits` counts what an alphabet this size admits at that
    # length, which overflows `Int64` long before any real request does. Together they
    # turn an impossible request into an error instead of a traversal nobody outlives.
    level_cap < typemax(WordID) || throw(ArgumentError(
        "A word set admitting words of $level_cap letters cannot use " *
        "$WordID IDs."))
    _check_enumeration_fits(length(alphabet), level_cap)

    scratch = Vector{Letter}(undef, level_cap)
    function walk(emit::F) where {F}
        for target_degree in 0:degree_cap
            minimum_level = cld(target_degree, wmax)
            maximum_level = min(fld(target_degree, wmin), max_level)
            for target_level in minimum_level:maximum_level
                _walk_graded_words(
                    emit, scratch, 1, Val(target_level), target_degree,
                    alphabet, letter_weights, wmin, wmax, rule)
            end
        end
        return nothing
    end

    # First pass counts so the second can size exactly. It allocates nothing, and
    # `push!` growth on a set of this size roughly doubles the transient allocation
    # of construction -- which the generation benchmark measures and asserts against.
    counter = Ref(0)
    walk((_, _) -> (counter[] += 1; nothing))
    total_words = counter[]
    total_words <= typemax(WordID) || throw(ArgumentError(
        "A WordSet with $total_words words cannot use $WordID IDs."))

    result = Vector{Word}()
    sizehint!(result, total_words)
    index = Dict{Word, Int}()
    sizehint!(index, total_words)
    walk(function (buffer, level)
        word = Word(ntuple(i -> buffer[i], level))
        push!(result, word)
        index[word] = length(result)
        return nothing
    end)

    # Theorem A: the time-leading words the set does not need for closure are zeros; drop them.
    if theorem_a && _THEOREM_A[]
        keep = _theorem_a_mask(result, index, noise_count)
        if !all(keep)
            result = result[keep]
            index = _build_index(result)
        end
    end

    return _construct_word_set(
        result,
        index,
        _build_degree_offsets(result, letter_weights),
        noise_count,
        letter_weights
    )
end

function _empty_alphabet_word_set(
        noise_count::Int,
        letter_weights::Vector{Int}
)
    result = [Word(())]
    return _construct_word_set(
        result,
        _build_index(result),
        _build_degree_offsets(result, letter_weights),
        noise_count,
        letter_weights
    )
end

"""
    words_up_to_level(
        noise_count, max_level;
        include_dt=true, letter_weights=default_letter_weights(noise_count),
        word_rule=:all)

Generate all words of signature level at most `max_level` that `word_rule` admits —
level being word length, `level(w) == length(w)`. By default the alphabet is
`0, 1, ..., noise_count`; set `include_dt=false` to omit the drift letter and
use `1, ..., noise_count`.

**This is a generation convenience, not the solver's truncation**, and it keeps every
time-leading word: a set built here may feed signatures alone (the fitting features, the
window API), where `S_{(0)·J}` is data and not a zero coefficient. The solver
truncates by *degree* — see [`words_up_to_degree`](@ref). Level and degree coincide
only when every available letter weighs 1; otherwise this function passes
`max_degree = max_level * maximum(weight)`, which cannot exclude any word of the
requested length, so it returns a *superset* of
`words_up_to_degree(noise_count, max_level)`.
"""
function words_up_to_level(
        noise_count::Int,
        max_level::Int;
        include_dt::Bool = true,
        letter_weights::Vector{Int} = default_letter_weights(noise_count),
        word_rule::Symbol = :all
)
    _validate_generation_arguments(noise_count, max_level, max_level)
    _validate_letter_weights(letter_weights, noise_count)
    alphabet = include_dt ? (0:noise_count) : (1:noise_count)
    # A level cap is a degree cap of `max_level` dearest letters: no word of that
    # length can cost more, so no word of that length is excluded.
    wmax = isempty(alphabet) ? 1 :
           maximum(letter_weights[letter + 1] for letter in alphabet)
    max_degree = Base.Checked.checked_mul(max_level, wmax)
    return _build_graded_word_set(
        noise_count, max_level, max_degree;
        include_dt = include_dt, letter_weights = letter_weights,
        word_rule = word_rule, theorem_a = false)
end

"""
    words_up_to_degree(
        noise_count, max_degree;
        include_dt=true, required_dt=false,
        letter_weights=default_letter_weights(noise_count),
        word_rule=:all)

Generate all words of degree at most `max_degree` under `letter_weights`, which costs
letter `k` at `weights[k + 1]`, and which `word_rule` admits. The default grading costs
the drift letter 2 and every noise channel 1, and the default rule admits everything.

**This is the solver's truncation.** Everything in the parametrisation method truncates by
degree. Use this rather than [`words_up_to_level`](@ref) anywhere the set feeds a solve.

**Theorem A** ([`is_time_leading`](@ref)) applies: a time-leading word is left out unless the
set needs it for closure (some `x·u` is in it), which is [`drop_time_leading_words`](@ref) of the
caps' set. The words removed carry zero coefficients, so the solve's answer is unchanged.

# The rule, and what it does to the truncation

`word_rule` is `:all` (no restriction) or `:input` ([`is_input_admissible`](@ref): the empty
word, `(0)`, and every drift-free word over the input letters — the rule of a chart with kept slaves).

The enumeration stays exact: the counting and writing passes share one recursion and one
rule, so the set is exactly `{w : level(w) ≤ max_degree, degree(w) ≤ max_degree,
rule(w)}` with the empty word always in it, minus the time-leading words that no word of the set needs for closure
(the paragraph above). What a rule *does* change is what
`max_degree` means. An unrestricted set of degree `d` is the strong-order-`d/2`
Kloeden–Platen truncation and a residual fitted against it converges at `D + 1`; a
restricted set is a strict subset of it, so the missing words' forcing does not vanish
with amplitude and no such rate is claimed for one. `:input` is a modelling decision about a
stiff FEM operator (its drift content on the kept band is carried by the masters' flow), not a
cheaper way to compute the same answer.

`required_dt` is the solver's one extra guarantee: the returned set contains `Word(0)`
even when the truncation would drop it, because the solver needs that slot for its
deterministic bookkeeping. The retention is an append after generation, not a case inside
it — `Word(0)` needs forcing exactly when `max_degree < letter_weights[1]`, and the
membership test below asks that question of the built set rather than restating it. The
general `WordSet` constructor re-sorts and re-validates the one-word-longer vector.

`required_dt` outranks `word_rule`: `Word(0)` is appended whether or not the rule admits
it. Both rules admit it — it is the pure-drift seed of the `:input` set too — so the append
only happens under a degree cap below the drift letter's weight.
"""
function words_up_to_degree(
        noise_count::Int,
        max_degree::Int;
        include_dt::Bool = true,
        required_dt::Bool = false,
        letter_weights::Vector{Int} = default_letter_weights(noise_count),
        word_rule::Symbol = :all
)
    required_dt && !include_dt &&
        throw(ArgumentError("required_dt=true requires include_dt=true"))
    set = _build_graded_word_set(
        noise_count, max_degree, max_degree;
        include_dt = include_dt, letter_weights = letter_weights,
        word_rule = word_rule)
    if required_dt && find_in_set(set, time_word()) === nothing
        return WordSet(
            vcat(set.words, [time_word()]);
            noise_count = set.noise_count,
            letter_weights = set.letter_weights)
    end
    return set
end
