"""
Module `StochasticModel` -- the full model under loads (Chapter 4 of the thesis).

The wrapper defined here adds the load vectors of the load letters (force-level fields, read in the Stratonovich sense)
to an existing deterministic model without changing the deterministic representation. A Brownian driver is one case of a
letter; a bounded-variation path or an impulse drives the same field. The model is that of the increments of
Section 4.2 of the thesis, Eq. (4.6): the deterministic model's own terms over `dt` plus one load vector per letter
times the letter's increment.

`model_order` and `model_dimension` are new functions carrying methods for
`NthOrderModel` (an order-1 model is `NthOrderModel{1}`; MORFE has no separate
first-order model type). They are defined here and exported from
here, not from the package the type comes from: a `using MORFE` alone does not bring
them into scope.

# File layout

| File | Contents |
|:-----|:---------|
| `StochasticModel.jl` | this file: the model, its accessors, the linear operators; `linear_model` and `is_noop_term` |
| `LoadScale.jl` | the frozen external scale system and the additive-channel helper (`LOAD_SCALE_SYSTEM`, `load_scale_channel`) |
| `ExternalSDE.jl` | external coordinates with their own diffusion |
| `LoadContribution.jl` | one letter's load vector, and evaluating its force terms |

The files follow the objects a user builds: a load letter (`LoadContribution.jl`) and the external coordinates its load
may scale (`LoadScale.jl` for a frozen scale, `ExternalSDE.jl` for scale coordinates with their own diffusion) are made
before the model that holds them (`StochasticModel.jl`).

`LoadContribution` is one letter's load; `StochasticFullOrderModel` is a deterministic model plus a tuple of them.

`linear_model` builds a deterministic model with no nonlinear force. MORFE's `NthOrderModel` needs at least one nonlinear
term, so the model carries one placeholder term that returns zero; `is_noop_term` recognises it wherever this package asks
whether a force reads the state.

The operators `stochastic_A!`, `stochastic_B!`, `subtract_stochastic_B!`, `add_force_to_deterministic_rhs!` and
`evaluate_nonlinear_terms!` serve the plain-words library's solve and residual, and the full-model reference.
"""
module StochasticModel

using LinearAlgebra: axpy!, mul!
using SparseArrays: SparseMatrixCSC, nonzeros

using MORFE.ExternalSystems: ExternalSystem
using MORFE.MultilinearMaps: AbstractMultilinearMap, MultilinearMap, evaluate_term!
using MORFE.FullOrderModel: AbstractFullOrderModel, NthOrderModel
import MORFE.FullOrderModel: linear_first_order_matrices, evaluate_nonlinear_terms!

export LoadContribution,
       LOAD_SCALE_SYSTEM,
       load_scale_channel,
       StochasticExternalSystem,
       external_sde,
       external_ou_step!,
       external_drift,
       external_diffusion,
       load_scale_coordinate,
       row_scale_coordinates, row_scale_factors,
       StochasticFullOrderModel,
       linear_model, is_noop_term,
       model_order,
       model_dimension,
       external_system_size,
       load_count,
       deterministic_model,
       load_contribution,
       max_degree,
       evaluate_load_force_terms!

model_order(::NthOrderModel{ORD}) where {ORD} = ORD
model_dimension(model::NthOrderModel) = model.n_fom

"""
    external_system_size(model) -> Int

Number of frozen or driven external coordinates carried by the deterministic base: the
size of its `ExternalSystem`, zero when it has none. The stochastic wrapper delegates to
its base.
"""
function external_system_size(model::NthOrderModel)
    model.external_system === nothing && return 0
    return length(model.external_system.eigenvalues)
end

"""
    linear_model(linear_terms, external_system) -> NthOrderModel

A deterministic base with **no nonlinear terms** and an external system — `NthOrderModel((B₀, B₁),
(), LOAD_SCALE_SYSTEM)` on MORFE 3.1, the way every linear page and fixture of this package is
written. MORFE `main` dropped that constructor: its `NthOrderModel(linear, nonlinear, external)`
infers the differential order from the nonlinear terms' type and cannot from an empty tuple,
and the struct's inner constructors leave no
other way in. This builds the model with **one no-op term** (`f!` returns its buffer untouched;
multiindex `(2, 0, …)`, the lowest degree `MultilinearMap` accepts without an external slot):
wherever a solver, a reference integrator or a metric asks for the degree-2 force it receives an
exact zero, so every number is what the empty tuple gave. The placeholder is recognised by
[`is_noop_term`](@ref) wherever this package asks a term a question — `max_degree(model)` is
still `1`, `_state_dependent_forces` still says no, so the reference integrator still takes
one solve per step — and what differs is the type (`N_NL = 1`) and MORFE's own
`max_nl_degree` field (`2`), which MORFE reads for its progress line only. Not an option: a
constructor.
"""
function linear_model(linear_terms::NTuple{ORDP1, MT}, external_system::ExternalSystem) where {
        ORDP1, MT}
    ORD = ORDP1 - 1
    ORD >= 1 ||
        throw(ArgumentError("linear_model needs at least two linear operators (B₀, B₁)"))
    noop = MultilinearMap(_noop_force!, ntuple(i -> i == 1 ? 2 : 0, ORD), 0; fully_asymmetric = false)
    return NthOrderModel(linear_terms, (noop,), external_system)
end

# The one function object every `linear_model` no-op term carries, so that a term can be
# recognised as the placeholder it is (`is_noop_term`) wherever "does a force read the
# state" or "what is the model's degree" is asked — those answers must be the empty tuple's.
_noop_force!(result, args...) = result

"""
    is_noop_term(term) -> Bool

`true` for the placeholder term `linear_model` inserts and for nothing else.
"""
is_noop_term(term) = term isa MultilinearMap && term.f! === _noop_force!

include("LoadScale.jl")
include("ExternalSDE.jl")
# the second form of `load_scale_channel` (LoadScale.jl): the frozen coordinate of an external SDE
function load_scale_channel(direction::AbstractVector, system::StochasticExternalSystem; order::Integer = 1)
    return load_scale_channel(direction; order, coordinate = load_scale_coordinate(system))
end

@doc raw"""
    StochasticFullOrderModel(base, diffusions; external_diffusion = nothing)

Represent the Stratonovich system

```math
B\,dU = F_0(U)\,dt + \sum_{\ell=1}^{m} F_\ell(U) \circ dB^\ell,
\qquad
d\theta = g(\theta)\,dt + Q\,\sigma \circ dB .
```

`base` supplies the deterministic drift `F_0` and, through its `ExternalSystem`, the
external drift `g`; each entry of `diffusions` supplies the load vector of one load letter
``\ell = 1 \dots m`` of the *state* equation (a Brownian driver is one case; a bounded-variation
path or an impulse drives the same field). ``\sigma`` is the frozen load-scale coordinate of the
external state (the one `load_scale_coordinate` names), so that ``Q\sigma`` is a constant diffusion.

`external_diffusion` is `Q`: a [`StochasticExternalSystem`](@ref) built on the base's own
external system, or the bare matrix to build one from. It is `nothing` by default, and a
model built without it takes exactly the code path it took before the keyword existed —
the noise-scale coordinate of [`LOAD_SCALE_SYSTEM`](@ref) is the `Q = 0` case.

**Channels are the union of the two sides.** A Brownian letter may drive the external
system without appearing in any `LoadContribution` — that is the whole coloured-noise
case, where the structure sees no white noise at all. `diffusions` is therefore padded
with zero fields, and `Q` with zero columns, so that `load_count` and `load_contribution`
stay total over `1:m` whichever side introduced the letter.

The base is an `NthOrderModel` of any order; an order-1 model is `NthOrderModel{1}`
(MORFE `main` has no separate first-order type, D-D).

# Fields
- `base`: the deterministic `NthOrderModel`;
- `diffusions`: one `LoadContribution` per load letter, padded with zero fields (above);
- `max_degree`: the largest total coordinate degree of a term, external factors included;
- `external_diffusion`: the `StochasticExternalSystem` of ``Q``, or `nothing`.
"""
struct StochasticFullOrderModel{ORD, BaseModel, Diffusions <: Tuple, ExternalDiffusion} <:
       AbstractFullOrderModel
    base::BaseModel
    diffusions::Diffusions
    max_degree::Int
    external_diffusion::ExternalDiffusion
end

# Total coordinate degree, including prescribed external factors -- the convention the
# docstring states and the one `_noise_max_degree` uses. Deliberately *not*
# `base.max_nl_degree`: MORFE caches that as `t.deg - t.multiplicity_external` (internal
# -state degree) on the `ExternalSystem` constructor
# (`MORFE/src/FullOrderModel/FullOrderModel.jl`), so a pure-external term of degree two
# contributes zero there and the residual would never evaluate it. One method for both
# base types, agreeing with the docstring and with the noise side.
function _deterministic_max_degree(base::NthOrderModel)
    # The `linear_model` placeholder does not count: a linear base has degree 1.
    maximum((term.deg for term in base.nonlinear_terms if !is_noop_term(term)); init = 1)
end

# The external diffusion as the model stores it: a `StochasticExternalSystem` built on
# the base's own external system, `nothing`, or a bare `Q` to be wrapped in one.
#
# Wrapping a bare matrix is not a convenience for its own sake. It is what keeps the
# scale-coordinate rule of `StochasticExternalSystem` enforced on every road into the
# field: there is no way to reach the seeding with a `Q` whose scale coordinate was never
# checked.
_resolve_external_diffusion(::Nothing, base) = nothing

function _resolve_external_diffusion(diffusion::AbstractMatrix, base)
    external = base isa NthOrderModel ? base.external_system : nothing
    external === nothing && throw(ArgumentError(
        "`external_diffusion` was given, but the deterministic base carries no " *
        "`ExternalSystem` for it to diffuse. Build the base with one -- for a driven " *
        "coordinate and its frozen scale, `external_sde` returns both."))
    return StochasticExternalSystem(external, diffusion)
end

function _resolve_external_diffusion(system::StochasticExternalSystem, base)
    external = base isa NthOrderModel ? base.external_system : nothing
    external === nothing && throw(ArgumentError(
        "`external_diffusion` was given, but the deterministic base carries no " *
        "`ExternalSystem`. Give the base the system's own drift: " *
        "`NthOrderModel(..., external_drift(system))`."))
    # Identity of the drift, checked by value rather than by `===`. The base and the
    # stochastic wrapper have to agree about the external *eigenvalues*, because the
    # seeding writes `Q` into rows the deterministic solve has already filled from them:
    # disagree and the two halves of one external row describe different systems.
    external.eigenvalues == external_drift(system).eigenvalues || throw(ArgumentError(
        "The external diffusion's drift has eigenvalues " *
        "$(external_drift(system).eigenvalues), and the base model's external system " *
        "has $(external.eigenvalues). They are two halves of the same external row and " *
        "must be the same system."))
    return system
end

# Pad both sides to the same channel count. The letters of a model are the union of the
# state diffusions and the external ones, so either side may be short.
function _align_noise_channels(diffusion_tuple, external, base, ::Val{ORD}) where {ORD}
    external === nothing && return diffusion_tuple, external
    channels = max(length(diffusion_tuple), load_count(external))
    padded_diffusions = if length(diffusion_tuple) == channels
        diffusion_tuple
    else
        # `LoadContribution(base)` with no keywords is the zero field: `ORD` zero linear
        # blocks and no nonlinear terms. A channel that drives only the external system
        # contributes nothing to the state equation, and this is that "nothing", spelled
        # so that `load_contribution` stays total.
        (diffusion_tuple...,
            ntuple(_ -> LoadContribution(base), channels - length(diffusion_tuple))...)
    end
    Q = external_diffusion(external)
    padded_external = if size(Q, 2) == channels
        external
    else
        widened = zeros(eltype(Q), size(Q, 1), channels)
        @views widened[:, 1:size(Q, 2)] .= Q
        StochasticExternalSystem(external_drift(external), widened;
            scale_coordinate = load_scale_coordinate(external),
            row_scales = row_scale_coordinates(external))
    end
    return padded_diffusions, padded_external
end

function _stochastic_model(base, diffusions, ::Val{ORD}; external_diffusion = nothing) where {ORD}
    # See the matching guard in `_noise_contribution`: a degree-zero drift term has no
    # monomial to attach to, so the assembly would build an empty factorisation plan and
    # drop it in silence, with the residual agreeing because it never evaluates it either.
    for term in base.nonlinear_terms
        term.deg >= 1 || throw(ArgumentError(
            "A drift term has total degree $(term.deg). A degree-zero term would be " *
            "silently dropped: it has no monomial to carry it. Constant forcing is the " *
            "load-scale coordinate -- give the base model `LOAD_SCALE_SYSTEM` and " *
            "write the term with `multiplicity_external`, which makes it degree one."))
    end
    external = _resolve_external_diffusion(external_diffusion, base)
    if external !== nothing
        external_system_size(external) == external_system_size(base) ||
            throw(DimensionMismatch(
                "The external diffusion has $(external_system_size(external)) rows; " *
                "the base model's external system has " *
                "$(external_system_size(base)) coordinates."))
    end
    diffusion_tuple, external = _align_noise_channels(
        Tuple(diffusions), external, base, Val(ORD))
    # with an external SDE the frozen scale is one coordinate of several, and a
    # load channel of a diffusion that reads another one makes the noise amplitude a driven, time-varying state
    if external !== nothing
        frozen = load_scale_coordinate(external)
        for (letter, noise) in enumerate(diffusion_tuple), term in noise.nonlinear_terms
            f = term isa MultilinearMap ? term.f! : nothing
            (f isa _LoadScaleForcing && f.index != frozen) && throw(ArgumentError(
                "Diffusion $letter has a load_scale_channel reading external coordinate $(f.index), but the frozen " *
                "scale of the external system is coordinate $frozen: the noise amplitude would be a driven state. " *
                "Build the channel with `load_scale_channel(direction, system)`."))
        end
    end
    for (letter, noise) in enumerate(diffusion_tuple)
        noise isa LoadContribution{ORD} || throw(ArgumentError(
            "Diffusion $letter is incompatible with model order $ORD."))
        noise.dimension == model_dimension(base) || throw(DimensionMismatch(
            "Diffusion $letter has dimension $(noise.dimension); expected " *
            "$(model_dimension(base))."))
    end
    degree = maximum(
        (noise.max_degree for noise in diffusion_tuple);
        init = _deterministic_max_degree(base)
    )
    return StochasticFullOrderModel{
        ORD, typeof(base), typeof(diffusion_tuple), typeof(external)}(
        base, diffusion_tuple, degree, external)
end

function StochasticFullOrderModel(
        base::NthOrderModel{ORD}, diffusions; external_diffusion = nothing) where {ORD}
    _stochastic_model(base, diffusions, Val(ORD); external_diffusion)
end

"""
    model_order(model) -> Int

Highest derivative order of the underlying ODE: `ORD`
for an `NthOrderModel{ORD}` or a wrapper around one.

Defined here rather than in MORFE, so `using MORFE` alone does not bring it into
scope. Carries methods for MORFE's two model types as well as for
[`StochasticFullOrderModel`](@ref).
"""
model_order(::StochasticFullOrderModel{ORD}) where {ORD} = ORD

"""
    model_dimension(model) -> Int

Number of degrees of freedom `n` in one derivative block — `model.n_fom`, not the
full state length — `model_order(model) * model_dimension(model)` for the latter.
"""
function model_dimension(model::StochasticFullOrderModel)
    model_dimension(deterministic_model(model))
end

function external_system_size(model::StochasticFullOrderModel)
    external_system_size(deterministic_model(model))
end

"""
    load_count(model::StochasticFullOrderModel) -> Int

Number of Brownian channels `m`. Letters `1:m` are valid arguments to
[`load_contribution`](@ref); letter `0` is `dt` and has no diffusion field.

⚠ Distinct from `Words.load_letter_count(::Word)`, which counts the noise letters of one
word. Only this one is re-exported at package level.
"""
load_count(model::StochasticFullOrderModel) = length(model.diffusions)

"""
    external_diffusion(model::StochasticFullOrderModel)
        -> Union{Nothing, StochasticExternalSystem}

The model's external SDE, or `nothing` when its external coordinates are frozen or
purely driven. `CoefficientSeeding.jl` is the only consumer inside the solve: it reads
`Q` off this and writes it into the external rows of `R` at the one-letter noise words.
"""
external_diffusion(model::StochasticFullOrderModel) = model.external_diffusion

"""
    deterministic_model(model::StochasticFullOrderModel)

The wrapped drift model `F_0`, unchanged. A stochastic model adds diffusion fields
beside a deterministic one rather than altering its representation, so this returns
exactly what was passed to the constructor.
"""
deterministic_model(model::StochasticFullOrderModel) = model.base

"""
    max_degree(model::StochasticFullOrderModel) -> Int

Highest total coordinate degree appearing anywhere in the model — the maximum over the
drift's nonlinear terms and every diffusion field's linear and nonlinear parts, including
external factors. Thus a pure noise-scale term has degree one although its internal-state
arity is zero. Computed once at construction; it bounds the assembly's degree loops.
"""
max_degree(model::StochasticFullOrderModel) = model.max_degree

"""
    load_contribution(model::StochasticFullOrderModel, letter) -> LoadContribution

The diffusion field `F_letter` of Brownian channel `letter`.

Letters are **1-based over noise channels**: `letter` must be in `1:load_count(model)`
and `0` throws, because `0` denotes `dt` in word letters and has no diffusion field.
That the two numberings differ by this one convention is the thing to get right.
"""
function load_contribution(model::StochasticFullOrderModel, letter::Integer)
    letter > 0 || throw(ArgumentError(
        "load_contribution accepts positive load letters; got $letter."))
    return model.diffusions[Int(letter)]
end

function linear_first_order_matrices(model::StochasticFullOrderModel)
    linear_first_order_matrices(deterministic_model(model))
end

_stochastic_mass_matrix(base::NthOrderModel) = base.linear_terms[end]

# A is the deterministic drift/state operator; B is the descriptor/mass operator. One
# method per operator for every order: at `ORD = 1` the loops below are empty and the
# top slice is the whole coefficient, which is exactly what the retired first-order
# methods computed.
function stochastic_A!(
        result,
        coefficient,
        base::NthOrderModel{ORD}
) where {ORD}
    for derivative_order in 1:(ORD - 1)
        @views result[:, derivative_order] .= coefficient[:, derivative_order + 1]
    end
    last_result = @view result[:, ORD]
    fill!(last_result, zero(eltype(result)))
    for derivative_order in 1:ORD
        mul!(last_result, base.linear_terms[derivative_order],
            @view(coefficient[:, derivative_order]),
            -one(eltype(result)), one(eltype(result)))
    end
    return result
end

function stochastic_B!(
        result,
        coefficient,
        base::NthOrderModel{ORD}
) where {ORD}
    for derivative_order in 1:(ORD - 1)
        @views result[:, derivative_order] .= coefficient[:, derivative_order]
    end
    mul!(@view(result[:, ORD]), base.linear_terms[end],
        @view(coefficient[:, ORD]))
    return result
end

# `result .-= B * coefficient`, fused.
#
# `stochastic_B!` passes the lower `ORD-1` slices through by identity, so materialising
# its output only to subtract it would cost a full `(n, ORD-1)` copy per `(monomial, word)`
# slot for nothing. Only the top slice needs storage at all.
#
# `top_slice` is caller-owned scratch of length `n`, and the top slice is deliberately
# *not* folded into a five-argument `mul!`: `beta = 1` starts the accumulation from
# `result` instead of from zero, which moves the rounding of the partial sums (`y .- B*x`
# and `mul!(y, B, x, -1, 1)` disagree in the last bit); the reference coefficients are gated
# at 1e-15, so the accumulation order is held fixed.
function subtract_stochastic_B!(
        result,
        coefficient,
        top_slice,
        base::NthOrderModel{ORD}
) where {ORD}
    for derivative_order in 1:(ORD - 1)
        @views result[:, derivative_order] .-= coefficient[:, derivative_order]
    end
    mul!(top_slice, base.linear_terms[end], @view(coefficient[:, ORD]))
    @views result[:, ORD] .-= top_slice
    return result
end

# An ORD-th order force belongs in the highest-derivative equation (the only one at
# `ORD = 1`).
function add_force_to_deterministic_rhs!(
        deterministic_rhs,
        force,
        ::NthOrderModel{ORD}
) where {ORD}
    @views deterministic_rhs[:, ORD] .+= force
    return deterministic_rhs
end

function evaluate_nonlinear_terms!(
        result::AbstractVector,
        model::StochasticFullOrderModel,
        polynomial_order,
        state_vectors,
        external_state = nothing
)
    base = deterministic_model(model)
    return evaluate_nonlinear_terms!(
        result, base, Int(polynomial_order), state_vectors, external_state)
end

# Included last, not first, and the direction of the dependency is the reason.
# `LoadContribution` itself is only ever named inside function bodies above -- runtime
# lookups, which do not care about order -- while `evaluate_load_force_terms!` in the
# included file dispatches on `StochasticFullOrderModel` in a signature, which does.
include("LoadContribution.jl")



end # module
