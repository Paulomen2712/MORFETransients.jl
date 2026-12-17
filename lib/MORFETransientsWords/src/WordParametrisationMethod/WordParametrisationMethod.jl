"""
Stochastic extension of the deterministic parametrisation method.

The deterministic solution is stored at the empty word and extended in
increasing stochastic degree over finite Stratonovich words. The deterministic coefficient
layout `(model dimension, order, monomial)` is retained verbatim, with only the final word
axis appended.

The module name is long because the short ones are MORFE's: `Parametrisation` is the
deterministic coefficient container this module imports and wraps, and
`StochasticParametrisation` is the type defined below.

# File layout

| File | Contents |
|:-----|:---------|
| `WordParametrisationMethod.jl` | this file: the `W` and `R` containers |
| `CoefficientSeeding.jl` | seeding a stochastic pair, and reading a solved one back |
| `LowerOrderCouplings.jl` | word-aware lower-order coupling transport |
| `SolveCache.jl` | `StochasticSolveCache` and every `_build_*` that populates it |
| `Assembly.jl` | nonlinear-force kernels, and the dense backend |
| `FEMAssembly.jl` | the same kernels' FEM backend: element-major replay |
| `RightHandSide.jl` | drift and noise right-hand side for one coefficient slot |
| `Solve.jl` | the bordered solve of one coefficient slot |
| `SolveTraversal.jl` | conjugate fill, and the traversal over every slot |
| `CohomologicalDriver.jl` | validation and the public `solve_cohomological_problem` |
| `MasterSet.jl` | the multi-master chart `y = (z, q)`: weighted grading, `q`-row gauge, `q`-linear slots |

The word-axis part of the former `StochasticParametrisationMethod` (the module was renamed
`WordParametrisationMethod`). The product chart (`product_chart` and its operators) stays in the core's
`MORFETransients.StochasticParametrisationMethod`.
"""
module WordParametrisationMethod

using LinearAlgebra
using SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, sparse, spzeros, nnz, nzrange,
                    rowvals, nonzeros, dropzeros
import SparseArrays
using StaticArrays: SVector
import Serialization

import MORFE.Multiindices
import MORFE.Resonance
import MORFE.Polynomials: coefficients, multiindex_set
using MORFE.ParametrisationMethod: Parametrisation, ReducedDynamics
import MORFE.ParametrisationMethod: create_parametrisation_method_objects
using MORFE.SpectralDecomposition: SpectralData
using MORFE.FullOrderModel: NthOrderModel
using MORFE.MultilinearMaps: AbstractMultilinearMap, FEMMultilinearMap, MultilinearMap,
                             fem_elements, fem_n_qp, fem_ndofs_per_cell,
                             fem_reinit!, scatter_qp!, accumulate_qp!, assemble_element!,
                             fem_getdetJdV, fem_qp_buffer
# The deterministic solve is MORFE `main`'s `solve_parametrisation` (the
# positional `solve_cohomological_problem` MORFE used to export is gone, and the stochastic
# entry of the same name below is now a function of THIS package, not an extension of a
# MORFE method — plan D-D).
using MORFE.ParametrisationSolver: solve_parametrisation, ParametrisationOptions

# Unexported MORFE internals, reached for by qualification into the submodule that owns
# each one. Nothing here carries a compatibility promise: a MORFE patch release can rename
# or remove any of these names, which is why the `[compat]` bound on MORFE is a tilde.
using MORFE.MultilinearTerms: _derivative_orders, symmetry_type, FullyAsymmetric
using MORFE.ParametrisationSolver: _build_monomial_map,
                                   _make_progress, _progress_tick!, _progress_done!

import ..Words
import ..StratonovichPolynomials
using ..Words: entries_for
using ..StratonovichPolynomials: DenseStratonovichPolynomial, fill_monomials!
import ..StratonovichPolynomials:
                                  evaluate_with_signatures, evaluate_with_signatures!,
                                  word_set
using ..StochasticModel: StochasticFullOrderModel, StochasticExternalSystem,
                         model_order, model_dimension, load_count, deterministic_model,
                         load_contribution,
                         external_system_size, external_diffusion,
                         external_drift, load_scale_coordinate, row_scale_coordinates,
                         stochastic_A!, stochastic_B!, subtract_stochastic_B!,
                         add_force_to_deterministic_rhs!,
                         _stochastic_mass_matrix,
                         _has_nonzero

export StochasticParametrisation, MasterModes, master_modes,
       StochasticReducedDynamics,
       reduced_word_support,
       solve_cohomological_problem,
       joint_truncation,
       tower_decay_report,
       MasterSet, q_rows, weighted_multiindex_set, master_set_multiindex_set,
       master_set_gauge, master_set_coordinate_weights

# The two coefficient containers, as against `SolveCache.jl`'s the machinery that fills
# them. Both wrap a `DenseStratonovichPolynomial` and add the reduced/external split;
# neither knows anything about how a coefficient is computed.

@doc raw"""
    MasterModes(right, left, n_z)

What a solved chart knows about its own spectral split: the state-lifted
right and left modes of its **kept band** (`n·ORD × m`, the chart's masters — `z`, and for a
[`MasterSet`](@ref) chart its `q` pairs — biorthonormal under `B`) and how many of them are the
**master pair** `z` (`n_z`, the first columns). The residual's three projections (full state,
kept band, master pair) are read off it.

# Fields
- `right`, `left`: the kept band's right and left modes (`n·ORD × m`);
- `n_z`: how many of the columns are the master pair `z`.
"""
struct MasterModes{T}
    right::Matrix{T}
    left::Matrix{T}
    n_z::Int
end

@doc raw"""
    StochasticParametrisation(poly, external_system_size, band = nothing)

Coefficients of the parametrisation `W(z, J)` mapping reduced coordinates and
iterated integrals to the full state:

```math
U = W(z, J) = \sum_{\alpha, I} W_{\alpha, I}\, z^\alpha J_I .
```

`poly` is a four-axis [`DenseStratonovichPolynomial`](@ref) whose axes are
`(model dimension, derivative order, monomial, word)` — MORFE's deterministic
`(dimension, order, monomial)` layout with the word axis appended, so the empty word
holds the deterministic solution unchanged.

`external_system_size` is how many of the `NVAR` reduced coordinates are external
(prescribed) rather than master; it must be smaller than `NVAR`. The constructor
checks that, and that both the model dimension and the order are positive. `band` (optional) is the chart's
[`MasterModes`](@ref), which the residual's projections read; `nothing` when the solve did not record it.

# Fields
- `poly`: the coefficients (above);
- `external_system_size`: the number of external coordinates;
- `band`: the [`MasterModes`](@ref) or `nothing`.
"""
struct StochasticParametrisation{
    ORD,
    NVAR,
    T,
    P <: DenseStratonovichPolynomial{T, NVAR, 4}
}
    poly::P
    external_system_size::Int
    band::Union{Nothing, MasterModes{T}}
end

function StochasticParametrisation(
        poly::P,
        external_system_size::Int,
        band::Union{Nothing, MasterModes} = nothing
) where {T, NVAR, P <: DenseStratonovichPolynomial{T, NVAR, 4}}
    model_dimension = size(poly.coefficients, 1)
    model_dimension > 0 || throw(ArgumentError(
        "The model dimension must be positive."))
    external_system_size >= 0 || throw(ArgumentError(
        "external_system_size must be non-negative; got $external_system_size."))
    external_system_size < NVAR || throw(ArgumentError(
        "external_system_size must be smaller than NVAR=$NVAR; " *
        "got $external_system_size."))
    ORD = size(poly.coefficients, 2)
    ORD > 0 || throw(ArgumentError("The model order must be positive."))
    return StochasticParametrisation{ORD, NVAR, T, P}(
        poly, external_system_size,
        band === nothing ? nothing : MasterModes{T}(band.right, band.left, band.n_z))
end

"""
    master_modes(W) -> Union{Nothing, MasterModes}

The chart's kept band and master pair (see [`MasterModes`](@ref)); `nothing` for a
chart built outside the solver.
"""
master_modes(W::StochasticParametrisation) = W.band

Base.size(W::StochasticParametrisation) = size(W.poly.coefficients, 1)
Base.eltype(::StochasticParametrisation{ORD, NVAR, T}) where {ORD, NVAR, T} = T
coefficients(W::StochasticParametrisation) = coefficients(W.poly)
multiindex_set(W::StochasticParametrisation) = multiindex_set(W.poly)
word_set(W::StochasticParametrisation) = word_set(W.poly)

"""Return the model-coordinate `(dimension, order)` coefficient block."""
function _coefficient(
        W::StochasticParametrisation,
        monomial_id::Integer,
        word_id::Integer
)
    return @view W.poly.coefficients[
        :, :, Int(monomial_id), Int(word_id)]
end

"""Return one model-derivative coefficient vector."""
function _coefficient(
        W::StochasticParametrisation,
        derivative_order::Integer,
        monomial_id::Integer,
        word_id::Integer
)
    return @view W.poly.coefficients[
        :, Int(derivative_order), Int(monomial_id), Int(word_id)]
end

@doc raw"""
    StochasticReducedDynamics(poly, external_system_size)

Coefficients of the reduced dynamics on the invariant manifold,

```math
dz = R_0(z, J)\,dt + \sum_{\ell=1}^{m} R_\ell(z, J) \circ dB^\ell .
```

`poly` is a three-axis [`DenseStratonovichPolynomial`](@ref) with axes
`(reduced coordinate, monomial, word)`.

**The channel index is folded into the word axis, not stored separately.** A
coefficient at the complete word `M·ℓ` is the one multiplying `J_M` on channel `ℓ`;
the drift channel is `ℓ = 0`. So there is one coefficient array rather than `m + 1`,
and reading a channel means walking words and splitting off the last letter.

`ROM = NVAR - external_system_size` is the number of master coordinates and must be
positive; the leading axis has length `NVAR`, external coordinates included.

# Fields
- `poly`: the coefficients (above);
- `external_system_size`: the number of external coordinates.
"""
struct StochasticReducedDynamics{
    ROM,
    NVAR,
    T,
    P <: DenseStratonovichPolynomial{T, NVAR, 3}
}
    poly::P
    external_system_size::Int
end

function StochasticReducedDynamics(
        poly::P,
        external_system_size::Int
) where {T, NVAR, P <: DenseStratonovichPolynomial{T, NVAR, 3}}
    external_system_size >= 0 || throw(ArgumentError(
        "external_system_size must be non-negative; got $external_system_size."))
    size(poly.coefficients, 1) == NVAR || throw(DimensionMismatch(
        "The leading reduced coefficient axis must have length $NVAR."))
    ROM = NVAR - external_system_size
    ROM > 0 || throw(ArgumentError(
        "NVAR - external_system_size must be positive; got $ROM."))
    return StochasticReducedDynamics{ROM, NVAR, T, P}(
        poly, external_system_size)
end

Base.size(::StochasticReducedDynamics{ROM}) where {ROM} = ROM
Base.eltype(::StochasticReducedDynamics{ROM, NVAR, T}) where {ROM, NVAR, T} = T
coefficients(R::StochasticReducedDynamics) = coefficients(R.poly)
multiindex_set(R::StochasticReducedDynamics) = multiindex_set(R.poly)
word_set(R::StochasticReducedDynamics) = word_set(R.poly)

function _coefficient(
        R::StochasticReducedDynamics,
        monomial_id::Integer,
        target_word_id::Integer
)
    return @view R.poly.coefficients[
        :, Int(monomial_id), Int(target_word_id)]
end

"""
    reduced_word_support(R) -> (; words, deepest, deepest_word, level)

How much of the word axis the reduced dynamics actually occupies: how many words carry a
non-zero coefficient, the deepest such word and its level.

**This is the one reading that says how deep an `R` is.** The solve borders at every word, so
a pair's depth is a property of the model and the resonance set: multiplicative letters reach
resonant monomials at longer words, additive ones do not. The evaluators `Integrated` and
`Windowed` read every level.
"""
function reduced_word_support(R::StochasticReducedDynamics)
    words = word_set(R)
    occupied = [word_id
                for word_id in axes(R.poly.coefficients, 3)
                if any(!iszero, @view R.poly.coefficients[:, :, word_id])]
    isempty(occupied) && return (; words = 0, deepest = 0, deepest_word = nothing,
        level = 0)
    deepest = argmax(word_id -> words.levels[word_id], occupied)
    return (; words = length(occupied), deepest = deepest,
        deepest_word = words.words[deepest], level = words.levels[deepest])
end

function Base.show(io::IO, ::MIME"text/plain", R::StochasticReducedDynamics{ROM}) where {ROM}
    support = reduced_word_support(R)
    print(io, "StochasticReducedDynamics: ", ROM, " master coordinate(s), ",
        length(multiindex_set(R)), " monomials, ", length(word_set(R)), " words")
    if support.words == 0
        print(io, "\n  no word carries a non-zero coefficient")
        return nothing
    end
    print(io, "\n  ", support.words, " word(s) carry a non-zero coefficient; deepest ",
        support.deepest_word, " at level ", support.level,
        support.level <= 1 ? "  (level ≤ 1)" : "  (deep: words above level 1)")
    return nothing
end

# Construction and read-back of a coefficient pair.
include("CoefficientSeeding.jl")

# Transport. `SolveCache` names `DecodedCouplingEntry` in a buffer field type,
# so this genuinely has to come first -- the rest of this list is reading order.
include("LowerOrderCouplings.jl")
include("SolveCache.jl")

# Right-hand-side assembly: shared kernels, the two backends, then the caller.
include("Assembly.jl")
include("FEMAssembly.jl")
include("RightHandSide.jl")

# The solve, innermost outwards, then the entry point that validates and drives it.
# The MasterSet chart's bordered pencil solves on the dynamic stiffness.
include("BorderedPencil.jl")
include("MemoryInChart.jl")
include("Solve.jl")
include("SolveTraversal.jl")
include("CohomologicalDriver.jl")
# The multi-master chart y = (z, q) — S1 `MasterSet`, S2 the weighted
# grading, S3 the gauge table, and the q-linear empty-word slots.
include("MasterSet.jl")



end # module
