"""
Module `MORFETransientsMORFEFerriteExt`: the loads and the sensors of a model assembled by MORFEFerrite.jl, named by a place of its mesh.

Julia loads it when `MORFETransients`, `Ferrite` and `MORFEFerrite` are all loaded (`using MORFEFerrite, Ferrite, MORFETransients`). It has three
methods, documented at their functions in MORFETransients: `Load(assembled; at, direction)`, `sensors(assembled; at, direction)` and
`parametrise(assembled, spectral, order, loads; …)`. The nonlinear terms are MORFEFerrite's own, through MORFE.jl's interface for finite
element terms.
"""
module MORFETransientsMORFEFerriteExt

using MORFE: MORFE, NthOrderModel, SpectralData
using MORFETransients: MORFETransients, Load
using MORFEFerrite: MORFEFerrite
using Ferrite: Ferrite, Vec
using LinearAlgebra: dot, norm

const AssembledMechanicalModel = MORFEFerrite.StructuralSVK.AssembledMechanicalModel

function MORFETransients.Load(m::AssembledMechanicalModel; at, direction, kwargs...)
    return Load(place_weights(m, at, direction); kwargs...)
end

MORFETransients.sensors(m::AssembledMechanicalModel; at, direction) = reshape(place_weights(m, at, direction), :, 1)

# the model MORFEFerrite's `build_model` gives without forcing
function MORFETransients.parametrise(m::AssembledMechanicalModel, spectral::SpectralData, order::Integer,
        loads::AbstractVector{Load}; kwargs...)
    model = NthOrderModel(m.B, Tuple(m.term_factory(d) for d in m.nonlinear_degrees))
    return MORFETransients.parametrise(model, spectral, order, loads; kwargs...)
end

# the weights of the free DOFs for a unit force at a place, in a direction; read as a sensor they give the displacement there
# (the mean over the nodes or over the surface)
function place_weights(m::AssembledMechanicalModel, at, direction)
    e = unit_vector(direction)
    dh = m.info.dof_handler
    full = zeros(Ferrite.ndofs(dh))
    add_place!(full, m, at, e)
    free = zeros(m.info.n_dofs)
    for (g, i) in m.info.dof_to_free
        free[i] = full[g]
    end
    any(!iszero, free) || throw(ArgumentError(
        "every unknown at $(repr(at)) in this direction is fixed by the supports: a load there has no effect and a sensor reads zero"))
    return free
end

function unit_vector(direction)
    k = direction isa Symbol ? findfirst(==(direction), (:x, :y, :z)) : direction
    k isa Integer && 1 <= k <= 3 && return Vec{3, Float64}(i -> Float64(i == k))
    k isa Union{AbstractVector{<:Real}, NTuple{3, Real}, Vec{3}} && length(k) == 3 && norm(collect(k)) > 0 &&
        return Vec{3, Float64}(i -> k[i] / norm(collect(k)))
    throw(ArgumentError("direction must be 1, 2, 3, :x, :y, :z or a vector with three entries, not all zero; got $(repr(direction))"))
end

# a node of the mesh, by its number
function add_place!(full, m, at::Integer, e)
    for d in 1:3
        full[MORFEFerrite.Common.node_dof(m.info.dof_handler, Int(at), d)] += e[d]
    end
end
# several nodes: the force is shared equally
function add_place!(full, m, at::Union{AbstractVector{<:Integer}, AbstractSet{<:Integer}}, e)
    isempty(at) && throw(ArgumentError("at: an empty set of nodes"))
    for node in at
        add_place!(full, m, node, e / length(at))
    end
end
# a named set of the mesh: the facets (the force spread evenly over their surface), or the nodes
function add_place!(full, m, at::AbstractString, e)
    grid = m.info.dof_handler.grid
    haskey(grid.facetsets, at) && return add_surface!(full, m, grid.facetsets[at], e)
    haskey(grid.nodesets, at) && return add_place!(full, m, collect(Int, grid.nodesets[at]), e)
    throw(ArgumentError("the mesh has no facet set and no node set \"$at\"; its facet sets are $(sort!(collect(keys(grid.facetsets)))), " *
                        "its node sets $(sort!(collect(keys(grid.nodesets))))"))
end
# a point, by its coordinates: anywhere in the structure, through the shape functions of the element that holds it
function add_place!(full, m, at::Union{NTuple{3, Real}, Vec{3}, AbstractVector{<:AbstractFloat}}, e)
    length(at) == 3 || throw(ArgumentError("a point has three coordinates; got $at"))
    dh = m.info.dof_handler
    x = Vec{3, Float64}(i -> Float64(at[i]))
    handler = Ferrite.PointEvalHandler(dh.grid, [x]; warn = false, extrapolation_tolerance = 1.0e-8)
    cell = handler.cells[1]
    cell === nothing && throw(ArgumentError("the point $at is not inside the mesh"))
    values = Ferrite.PointValues(m.info.displacement_interpolation, m.info.geometry_interpolation; update_gradients = Val(false))
    Ferrite.reinit!(values, Ferrite.getcoordinates(dh.grid, cell), handler.local_coords[1])
    for (i, g) in enumerate(Ferrite.celldofs(dh, cell))
        full[g] += dot(Ferrite.shape_value(values, 1, i), e)
    end
end

function add_surface!(full, m, facets, e)
    info = m.info
    dh = info.dof_handler
    shape = Ferrite.getrefshape(info.geometry_interpolation)
    values = Ferrite.FacetValues(Ferrite.FacetQuadratureRule{shape}(info.quad_order), info.displacement_interpolation,
        info.geometry_interpolation)
    fe = zeros(Ferrite.getnbasefunctions(values))
    area = 0.0
    part = zeros(length(full))
    for facet in Ferrite.FacetIterator(dh, facets)
        Ferrite.reinit!(values, facet)
        fill!(fe, 0.0)
        for q in 1:Ferrite.getnquadpoints(values)
            dΓ = Ferrite.getdetJdV(values, q)
            area += dΓ
            for i in eachindex(fe)
                fe[i] += dot(e, Ferrite.shape_value(values, q, i)) * dΓ
            end
        end
        Ferrite.assemble!(part, Ferrite.celldofs(facet), fe)
    end
    full .+= part ./ area
end

end # module
