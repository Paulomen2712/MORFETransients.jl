# =============================================================================
# Seeding a stochastic coefficient pair, and reading a solved one back
# =============================================================================
#
# The two ends of a solve, as against the files between them that do it. Nothing here
# computes a stochastic coefficient: the seeding writes the slots the *deterministic*
# solver has already produced, and the read-back evaluates coefficients someone else
# has written.
#
# They share a convention, which is why they share a file. A coefficient of `R` stored
# at the complete word `M*ell` multiplies the prefix signature `J_M` and belongs to
# channel `ell`, so the channel index is folded into the word axis rather than stored.
# `_seeded_word_ids` names the slots that convention reserves, and both the seeding
# below and `solve_stochastic_coefficients!` derive them from that one definition
# instead of writing them out twice.

"""
    _seeded_word_ids(word_set) -> (empty_word_id, drift_word_id)

The word slots that carry the deterministic solution: `W` at the empty word and
`R` at `Word(0)`.

**Stated once, because two places have to agree about it.**
`create_parametrisation_method_objects` *writes* those slots and
`solve_stochastic_coefficients!` *skips* them, so both sites derive the ids from
this definition.

Skipping is correct because the deterministic solver produces these coefficients
more efficiently than re-deriving them through the stochastic machinery would.
"""
function _seeded_word_ids(word_set::Words.WordSet)
    drift_word_id = Words.child_id(word_set, Words.EMPTY_WORD_ID, 0)
    iszero(drift_word_id) && throw(ArgumentError(
        "The stochastic word set must contain Word(0)."))
    return Int[Int(Words.EMPTY_WORD_ID), Int(drift_word_id)]
end

@doc raw"""
    _seed_external_diffusion!(R_coefficients, external, mset, word_set, ROM)

Write the external SDE's diffusion into the external rows of `R` at the one-letter
noise words:

```math
R_{\mathrm{ROM}+j,\; e_\sigma,\; (\ell)} \;=\; Q_{j,\ell}.
```

**This is the second seeding, and it is a different kind of thing from the first.** The
deterministic seeds are a solution the stochastic solver would otherwise recompute; these
are *inputs* — the model's own external dynamics, which no solve produces. They are
therefore written into rows the traversal never targets (`solve_stochastic_pair!`'s
targets are master rows) and at words the traversal still visits for `W` and for the
master rows, which is why the one-letter words are **not** added to `_seeded_word_ids`.
`SolveTraversal.jl` states the rule those two facts force.

The monomial is `e_σ`, the frozen scale coordinate of the
[`StochasticExternalSystem`](@ref): a constant diffusion has no monomial, and this is how
it acquires one. A word set whose grading dropped a one-letter noise word cannot carry
the input at all, so that is an error rather than a silent zero.
"""
function _seed_external_diffusion!(
        R_coefficients::AbstractArray{<:Number, 3},
        external,
        mset::Multiindices.MultiindexSet{NVAR},
        word_set::Words.WordSet,
        ROM::Int
) where {NVAR}
    external === nothing && return nothing
    n_external = external_system_size(external)
    ROM + n_external == NVAR || throw(DimensionMismatch(
        "The external diffusion has $n_external rows and the reduced dynamics has " *
        "$ROM master rows, which is $(ROM + n_external) variables; the multiindex set " *
        "has $NVAR."))
    # **Each driven row is seeded at ITS OWN frozen scale coordinate**: row `r`'s
    # diffusion becomes the degree-one coefficient `R_{ROM + r, e_{ROM + row_scales[r]}, (ℓ)}`.
    # With the default layout every row names the same σ and this is the seeding as it was.
    row_scales = row_scale_coordinates(external)
    Q = external_diffusion(external)
    scale_monomial_ids = map(1:n_external) do row
        scale = row_scales[row]
        scale == 0 && return 0
        scale_exponent = SVector{NVAR, Int}(
            ntuple(i -> i == ROM + scale ? 1 : 0, Val(NVAR)))
        id = Multiindices.find_in_set(mset, scale_exponent)
        id === nothing && throw(ArgumentError(
            "The multiindex set is missing the noise-scale monomial e_$(ROM + scale) " *
            "that external row $row is seeded at. The external SDE's additive diffusion " *
            "is carried by that degree-one monomial, so a set without it cannot " *
            "represent the model."))
        Int(id)
    end
    for letter in 1:size(Q, 2)
        word_id = Int(Words.child_id(word_set, Words.EMPTY_WORD_ID, letter))
        if iszero(word_id)
            all(iszero, @view(Q[:, letter])) && continue
            throw(ArgumentError(
                "The external SDE diffuses on Brownian channel $letter, but the word " *
                "set has no one-letter word for it -- the grading or the degree " *
                "truncation dropped it. The seeded coefficient is that word's, so " *
                "there is nowhere to put the input."))
        end
        for row in 1:n_external
            iszero(Q[row, letter]) && continue
            R_coefficients[ROM + row, scale_monomial_ids[row], word_id] = Q[row, letter]
        end
    end
    return nothing
end

@doc raw"""
    create_parametrisation_method_objects(Wdet, Rdet, word_set; external_diffusion = nothing)

Create stochastic storage and apply the deterministic seeds

```math
W_{\gamma,\emptyset}=W^{\mathrm{det}}_\gamma,\qquad
R_{\gamma,(0)}=R^{\mathrm{det}}_\gamma,\qquad
W_{\gamma,(0)}=0,
```

then, when the model carries a [`StochasticExternalSystem`](@ref), the external SDE's own
diffusion at the one-letter noise words — see `_seed_external_diffusion!`. The seeds are those of Section 4.4 of the
thesis: the coefficients of the empty word are the deterministic parametrisation's, and `W_{γ,(0)} = 0`.

# Keyword arguments
- `external_diffusion = nothing`: the external system whose diffusion is seeded at the one-letter noise words
  (`nothing`: none).
"""
function create_parametrisation_method_objects(
        deterministic_W::Parametrisation{ORD, NVAR, TW},
        deterministic_R::ReducedDynamics{ROM, NVAR, TR},
        word_set::Words.WordSet;
        external_diffusion = nothing
) where {ORD, NVAR, TW, TR, ROM}
    mset = deterministic_W.poly.multiindex_set
    mset == deterministic_R.poly.multiindex_set ||
        throw(ArgumentError("Deterministic W and R must share a multiindex set."))
    deterministic_W.external_system_size == deterministic_R.external_system_size ||
        throw(ArgumentError("Deterministic W and R have incompatible external systems."))

    empty_word_id, drift_word_id = _seeded_word_ids(word_set)

    deterministic_W_coefficients = deterministic_W.poly.coefficients
    deterministic_R_coefficients = deterministic_R.poly.coefficients
    model_dimension = size(deterministic_W_coefficients, 1)
    n_monomials = length(mset)
    n_words = length(word_set)
    T = promote_type(TW, TR)

    W_coefficients = zeros(T, model_dimension, ORD, n_monomials, n_words)
    # Stochastic storage appends only the word axis to the deterministic
    # (model dimension, order, monomial) coefficient layout.
    @views W_coefficients[:, :, :, empty_word_id] .= deterministic_W_coefficients
    W = StochasticParametrisation(
        DenseStratonovichPolynomial(W_coefficients, mset, word_set),
        deterministic_W.external_system_size
    )

    R_coefficients = zeros(T, NVAR, n_monomials, n_words)
    @views R_coefficients[:, :, drift_word_id] .= deterministic_R_coefficients
    _seed_external_diffusion!(
        R_coefficients, external_diffusion, mset, word_set, ROM)
    R = StochasticReducedDynamics(
        DenseStratonovichPolynomial(R_coefficients, mset, word_set),
        deterministic_R.external_system_size
    )
    return W, R
end

@doc raw"""
    evaluate_with_signatures!(fields, R, z, signatures, cache)
    evaluate_with_signatures(R::StochasticReducedDynamics, z, signatures)

Evaluate complete-word reduced fields. A coefficient stored at `K = M * ell`
multiplies the prefix signature `J_M` and contributes to channel `ell`. The
columns are deterministic drift followed by positive Brownian fields. The
in-place form reuses a `PolynomialCache` constructed from `R.poly`.
"""
function evaluate_with_signatures!(
        fields::AbstractMatrix,
        R::StochasticReducedDynamics{ROM, NVAR, T},
        values::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number},
        cache::StratonovichPolynomials.PolynomialCache
) where {ROM, NVAR, T}
    length(values) == NVAR || throw(DimensionMismatch(
        "Expected $NVAR reduced variables, got $(length(values))."))
    length(signatures) == length(R.poly.word_set) || throw(DimensionMismatch(
        "Expected $(length(R.poly.word_set)) signatures, got $(length(signatures))."))
    expected_size = (NVAR, R.poly.word_set.noise_count + 1)
    size(fields) == expected_size || throw(DimensionMismatch(
        "Expected a reduced-field result of size $expected_size, " *
        "got $(size(fields))."))
    # One kernel for every complete-word field: the monomials from the power
    # cache, the contraction in `StratonovichPolynomials.word_fields!`, which is the same
    # loop the invariance residual reads `W`'s word fields with.
    monomials = fill_monomials!(
        cache.monomials, cache.powers, R.poly.multiindex_set, values)
    return StratonovichPolynomials.word_fields!(fields, R.poly, monomials, signatures)
end

function evaluate_with_signatures(
        R::StochasticReducedDynamics{ROM, NVAR, T},
        values::AbstractVector{<:Number},
        signatures::AbstractVector{<:Number}
) where {ROM, NVAR, T}
    Tout = promote_type(T, eltype(values), eltype(signatures))
    fields = zeros(Tout, NVAR, R.poly.word_set.noise_count + 1)
    cache = StratonovichPolynomials.PolynomialCache(Tout, R.poly)
    return evaluate_with_signatures!(
        fields, R, values, signatures, cache)
end
