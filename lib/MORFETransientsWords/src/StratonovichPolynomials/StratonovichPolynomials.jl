"""
Module `StratonovichPolynomials` -- stochastic-polynomial storage and evaluation.

A `DenseStratonovichPolynomial` stores coefficients of a formal expansion

    sum_{alpha,I} c[alpha, I] z^alpha J_I

where `alpha` belongs to a `MultiindexSet` and `I` belongs to a `WordSet`.

The final two coefficient axes are always `(multiindex, word)`, while leading
axes describe the coefficient shape: scalar, vector, tensor, etc. Per-word
`DensePolynomial` objects are lightweight on-demand views rather than eagerly
stored wrappers.

# File layout

| File | Contents |
|:-----|:---------|
| `StratonovichPolynomials.jl` | this file: the polynomial type and its accessors |
| `SignaturePlan.jl` | `_chen_splits`, `SignaturePlan`, `ChenCache` |
| `Signatures.jl` | `iterated_stratonovich_integrals*` and the finite-window API |
| `PolynomialEvaluation.jl` | `fill_monomials!`, `PolynomialCache`, `evaluate*` |

`PolynomialCache` sits with `PolynomialEvaluation.jl` rather than beside `ChenCache`,
which it neither shares a consumer with nor is sized by: the two are grouped by
what they are for, not by both being caches.
"""
module StratonovichPolynomials

using LinearAlgebra: axpy!
using StaticArrays: SVector

using MORFE.Multiindices: MultiindexSet
using MORFE.Polynomials: DensePolynomial
import MORFE.Polynomials:
                          coefficients, multiindex_set, nmonomials, coeff_shape, evaluate

import ..Words
using ..Words: Word, WordSet

export DenseStratonovichPolynomial,
       coefficients, multiindex_set, word_set, word_polynomial,
       nmonomials, n_words, coeff_shape,
       evaluate, fill_monomials!, contract_words!, word_fields!,
       SignaturePlan, ChenCache, PolynomialCache,
       evaluate_with_signatures, evaluate_with_signatures!,
       iterated_stratonovich_integrals, iterated_stratonovich_integrals!,
       straight_segment_signature!, chen_concatenate!,
       window_signatures, window_signatures!

# ---------------------------------------------------------------------------
# Bi-graded coefficient storage
# ---------------------------------------------------------------------------
#
# What a stochastic polynomial is, as against `PolynomialEvaluation.jl`'s how to
# evaluate one. One contiguous array, with the last two axes always `(multiindex,
# word)` and any leading axes describing the coefficient shape. Per-word
# `DensePolynomial` views are produced on demand rather than stored.

"""
    DenseStratonovichPolynomial(coefficients, mset, wset)

Dense coefficients of a formal expansion

    sum_{alpha, I} c[..., alpha, I] * z^alpha * J_I

over a `MultiindexSet` of monomials and a [`WordSet`](@ref) of iterated Stratonovich
integrals.

`coefficients` has at least two axes; the **last two** are `(multiindex, word)` in
that order, and any leading axes are the coefficient shape — none for a scalar,
`(K,)` for a K-vector, `(FOM, ORD)` for a parametrisation block. Construction checks
both graded axes against the sets and throws `DimensionMismatch` naming the offending
one. The block-view evaluation kernels support zero, one or two leading axes (two to
four axes in the backing array); construction alone does not make a higher-rank array
evaluable.

Use `zero(DenseStratonovichPolynomial{T}, mset, wset)` or its `cshape` form to build
an empty one; [`word_polynomial`](@ref) to view a single word as a `DensePolynomial`.

The words are the iterated Stratonovich integrals ``J_I`` of Chapter 4 of the thesis (Appendix D for Chen's relation).

# Fields
- `coefficients`: the array described above;
- `multiindex_set`, `word_set`: the monomials and the words;
- `max_exponents`: the largest exponent of each variable over `mset`, cached for the evaluation.
"""
struct DenseStratonovichPolynomial{
    T <: Number,
    NVAR,
    N,
    A <: AbstractArray{T, N}
}
    coefficients::A
    multiindex_set::MultiindexSet{NVAR}
    word_set::WordSet
    # Componentwise maximum exponent over the whole multiindex set. Cached here,
    # once per polynomial, because `PolynomialCache` sizes one power buffer per
    # variable from it and `_validate_signature_evaluation` re-checks those sizes
    # on every evaluation -- an O(L*NVAR) scan in both places otherwise. Grlex
    # orders by total degree first, so unlike the degree bound this cannot be read
    # off the last element: the largest exponent of a given variable may sit
    # anywhere in the set.
    max_exponents::SVector{NVAR, Int}

    function DenseStratonovichPolynomial(
            coefficients::A,
            mset::MultiindexSet{NVAR},
            wset::WordSet
    ) where {T <: Number, NVAR, N, A <: AbstractArray{T, N}}
        N >= 2 || throw(ArgumentError(
            "Coefficient array must have at least two axes; got $N."))
        size(coefficients, N - 1) == length(mset) || throw(DimensionMismatch(
            "Penultimate coefficient axis ($(size(coefficients, N - 1))) " *
            "must match the number of multiindices ($(length(mset)))."))
        size(coefficients, N) == length(wset) || throw(DimensionMismatch(
            "Last coefficient axis ($(size(coefficients, N))) must match " *
            "the number of words ($(length(wset)))."))
        new{T, NVAR, N, A}(
            coefficients, mset, wset, _max_exponents(mset))
    end
end

function _max_exponents(mset::MultiindexSet{NVAR}) where {NVAR}
    isempty(mset.exponents) && return zeros(SVector{NVAR, Int})
    return reduce((a, b) -> max.(a, b), mset.exponents)
end

"""
    coefficients(p::DenseStratonovichPolynomial) -> AbstractArray

The backing array itself, not a copy. Writing through it edits `p`. Extends MORFE's
`Polynomials.coefficients`, so the same name works on both polynomial types.
"""
coefficients(p::DenseStratonovichPolynomial) = p.coefficients

"""
    multiindex_set(p::DenseStratonovichPolynomial) -> MultiindexSet

The monomial basis indexing the penultimate coefficient axis.
"""
multiindex_set(p::DenseStratonovichPolynomial) = p.multiindex_set

"""
    word_set(p::DenseStratonovichPolynomial) -> WordSet

The word basis indexing the last coefficient axis.
"""
word_set(p::DenseStratonovichPolynomial) = p.word_set

"""
    nmonomials(p::DenseStratonovichPolynomial) -> Int

Length of the multiindex axis, `size(coefficients(p), ndims - 1)`.
"""
function nmonomials(p::DenseStratonovichPolynomial{T, NVAR, N}) where {T, NVAR, N}
    size(p.coefficients, N - 1)
end

"""
    n_words(p::DenseStratonovichPolynomial) -> Int

Length of the word axis, `size(coefficients(p), ndims)`.
"""
function n_words(p::DenseStratonovichPolynomial{T, NVAR, N}) where {T, NVAR, N}
    size(p.coefficients, N)
end

"""
    coeff_shape(p::DenseStratonovichPolynomial) -> Tuple

The leading axes, i.e. the shape of the value at one `(monomial, word)` slot: `()`
for a scalar polynomial, `(K,)` for a K-vector, `(FOM, ORD)` for a parametrisation.
"""
function coeff_shape(p::DenseStratonovichPolynomial{T, NVAR, N}) where {T, NVAR, N}
    return size(p.coefficients)[1:(N - 2)]
end

# No `Base.length`. For a vector- or tensor-valued polynomial the obvious
# candidate -- `nmonomials(p) * n_words(p)` -- is neither the number of scalar
# coefficients (it omits the leading axes) nor `length(p.coefficients)`, so
# generic code reaching for `length` would get a number wrong in a way that
# does not announce itself. Ask for `nmonomials`, `nwords` or
# `length(coefficients(p))` by name.
Base.eltype(::DenseStratonovichPolynomial{T}) where {T} = T
Base.iszero(p::DenseStratonovichPolynomial) = all(iszero, p.coefficients)

function Base.zero(
        ::Type{DenseStratonovichPolynomial{T}},
        mset::MultiindexSet,
        wset::WordSet
) where {T <: Number}
    return DenseStratonovichPolynomial(zeros(T, length(mset), length(wset)), mset, wset)
end

function Base.zero(
        ::Type{DenseStratonovichPolynomial{T}},
        cshape::NTuple{M, Int},
        mset::MultiindexSet,
        wset::WordSet
) where {T <: Number, M}
    return DenseStratonovichPolynomial(
        zeros(T, cshape..., length(mset), length(wset)), mset, wset)
end

"""
    word_polynomial(p::DenseStratonovichPolynomial, word) -> DensePolynomial or nothing

The slice of `p` at one word, as a MORFE `DensePolynomial` over the same monomial
basis. `word` is a [`Word`](@ref) or a word ID; the `Word` form returns `nothing`
when the word is absent from the set, the ID form assumes it is present.

**A view, not a copy** — writing through the result's `coefficients` writes into `p`.
"""
function word_polynomial(p::DenseStratonovichPolynomial, word::Word)
    wi = Words.find_in_set(p.word_set, word)
    isnothing(wi) && return nothing
    return word_polynomial(p, wi)
end

# `::Integer`, not `::Int`, per the `WordSet` ID convention: `WordID` is a storage
# width and the interface accepts any `Integer`. A caller holding a `WordID` out of a
# `WordSet`'s own tables must land here without a conversion.
#
# The returned `DensePolynomial` wraps a view, not a copy, so writing through its
# `coefficients` writes into `p`. The constructor rescans `mset` for the per-variable
# maxima that `p.max_exponents` already holds; that is deliberate rather than
# overlooked. Nothing in the solve calls this -- it is a slicing convenience for
# inspection and tests -- so it buys the checked constructor over a second, unchecked
# entry point into someone else's type.
function word_polynomial(
        p::DenseStratonovichPolynomial{T, NVAR, N},
        wi::Integer
) where {T, NVAR, N}
    leading = ntuple(_ -> Colon(), Val(N - 1))
    coefficients = @view p.coefficients[leading..., wi]
    return DensePolynomial(coefficients, p.multiindex_set)
end

Base.getindex(p::DenseStratonovichPolynomial, word::Word) = word_polynomial(p, word)
Base.getindex(p::DenseStratonovichPolynomial, wi::Integer) = word_polynomial(p, wi)

include("SignaturePlan.jl")
include("Signatures.jl")
include("PolynomialEvaluation.jl")


end # module
