"""
    LOAD_SCALE_SYSTEM

The one-variable frozen external system `dσ = 0`. Additive noise is represented by
coupling a diffusion field to this coordinate with [`load_scale_channel`](@ref).
The physical amplitude belongs in the external entry of the reduced initial state.
"""
const LOAD_SCALE_SYSTEM = ExternalSystem((0.0 + 0.0im,))

# the forcing of `load_scale_channel`: `direction * r[index]`. A named callable, not a closure, so that the model's
# constructor can see which external coordinate a diffusion reads.
struct _LoadScaleForcing{V}
    direction::V
    index::Int
end
function (f::_LoadScaleForcing)(result, external)
    length(external) >= f.index || throw(DimensionMismatch(
        "load_scale_channel reads external coordinate $(f.index), but the external " *
        "argument has length $(length(external))."))
    axpy!(eltype(result)(external[f.index]), f.direction, result)
    return result
end

"""
    load_scale_channel(direction; order = 1, coordinate = 1)
    load_scale_channel(direction, system::StochasticExternalSystem; order = 1)

Return the pure-external multilinear term `g(U, r) = direction * r[coordinate]` for a model
of native order `order`.

The model must carry an external system, and the term reads coordinate `coordinate` of it
-- by default the first, which is the only one [`LOAD_SCALE_SYSTEM`](@ref) has. The usual
additive-noise model uses a unit physical `direction` and stores the noise amplitude in
`zσ(0)`.

# `coordinate`, and why the default cannot simply stay implicit

A model whose external system carries its own SDE ([`StochasticExternalSystem`](@ref)) has
more than one external coordinate, and the frozen scale `σ` is the **last** of them --
`external_sde` appends it. Reading "the first external coordinate" would then read the
*driven* coordinate `θ` instead of the scale, and the noise amplitude would silently become
a function of time. `coordinate` names which one to read; it defaults to `1`, so every model
built before the external SDE existed is unchanged. The second form reads the frozen coordinate of
`system` ([`load_scale_coordinate`](@ref)), and [`StochasticFullOrderModel`](@ref) refuses a model
with an external diffusion whose load channel reads any other coordinate.
"""
function load_scale_channel(
        direction::AbstractVector;
        order::Integer = 1,
        coordinate::Integer = 1
)
    order >= 1 || throw(ArgumentError(
        "order must be positive; got $order."))
    coordinate >= 1 || throw(ArgumentError(
        "coordinate must be positive; got $coordinate."))
    forcing! = _LoadScaleForcing(collect(direction), Int(coordinate))
    return MultilinearMap(
        forcing!;
        multiindex = ntuple(_ -> 0, Int(order)),
        multiplicity_external = 1,
        fully_asymmetric = false
    )
end
