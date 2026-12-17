"""
Module `SurfaceLoads` — a pressure on part of a Ferrite mesh's surface as a nodal force pattern (the
blade's surface load).

* `boundary_facets(grid)` — the facets that belong to one cell only (the surface), as `FacetIndex`.
* `facets_by_normal(dh, ip, geo_ip, facets, d; min_cos = 0)` — the facets whose area-mean outward normal n̄ has n̄·d̂ > min_cos.
* `pressure_pattern(dh, ip, geo_ip, facets; free_to_local = nothing, qorder = 4)` — the consistent nodal force of a unit
  pressure on the facets, `g = −∫_Γ Nᵀ n dΓ` (Ferrite `FacetValues`; a pressure pushes against the outward normal), on the
  free DOFs (`free_to_local` maps global DOF → free index; `nothing` keeps every DOF). Its resultant is `−∫ n dΓ` (−area·n on
  a flat face) and its moment about a flat face's centroid is zero: the unit-cube test.
* `scale_to_modal_level(g, φ₁, f_v)` — `g · f_v / (φ₁ᵀ g)`, so that `φ₁ᵀ g = f_v` (the modal forcing level of a load f_v M φ₁
  with M-normalised φ₁), and `cosine(a, b)` the Euclidean cosine (the alignment of g with M φ₁).
"""
module SurfaceLoads

using Ferrite
using LinearAlgebra

export boundary_facets, facets_by_normal, pressure_pattern, scale_to_modal_level, cosine,
       facet_area_normal

"""the surface facets: those whose node set occurs in exactly one cell"""
function boundary_facets(grid)
    count = Dict{Vector{Int}, Vector{FacetIndex}}()
    for (cid, cell) in enumerate(Ferrite.getcells(grid))
        for (fid, fnodes) in enumerate(Ferrite.facets(cell))
            key = sort(collect(fnodes))
            push!(get!(count, key, FacetIndex[]), FacetIndex(cid, fid))
        end
    end
    return [v[1] for v in values(count) if length(v) == 1]
end

function _facet_values(grid, ip, geo_ip, qorder)
    RefShape = Ferrite.getrefshape(Ferrite.getcells(grid, 1))
    return FacetValues(FacetQuadratureRule{RefShape}(qorder), ip, geo_ip)
end

"""(area, ∫ n dΓ, ∫ x dΓ) of one facet"""
function facet_area_normal(fv, dh, facet)
    cell = CellCache(dh)
    reinit!(cell, facet[1])
    reinit!(fv, cell, facet[2])
    A = 0.0
    nA = zero(Vec{3, Float64})
    xA = zero(Vec{3, Float64})
    coords = getcoordinates(cell)
    for q in 1:getnquadpoints(fv)
        dΓ = getdetJdV(fv, q)
        n = getnormal(fv, q)
        x = spatial_coordinate(fv, q, coords)
        A += dΓ
        nA += n * dΓ
        xA += x * dΓ
    end
    return A, nA, xA
end

"""the facets whose area-mean outward normal makes n̄·d̂ > min_cos with the direction d"""
function facets_by_normal(
        dh, ip, geo_ip, facets, d::AbstractVector; min_cos::Real = 0.0, qorder::Integer = 4)
    fv = _facet_values(dh.grid, ip, geo_ip, qorder)
    dh_ = Vec{3, Float64}(Tuple(normalize(Float64.(d))))
    return [f
            for f in facets
            if (r = facet_area_normal(fv, dh, f); dot(r[2] / norm(r[2]), dh_) > min_cos)]
end

"""
    pressure_pattern(dh, ip, geo_ip, facets; free_to_local = nothing, qorder = 4) -> (; g, area, resultant, moment_centroid)

`g = −∫_Γ Nᵀ n dΓ` over `facets`, restricted to the free DOFs; `resultant = Σ` of g per component (constrained DOFs included
before the restriction), the facets' total area, and the moment of the nodal forces about the area centroid of the facets.
"""
function pressure_pattern(
        dh, ip, geo_ip, facets; free_to_local = nothing, qorder::Integer = 4)
    fv = _facet_values(dh.grid, ip, geo_ip, qorder)
    Ffull = zeros(ndofs(dh))
    nb = getnbasefunctions(fv)
    fe = zeros(nb)
    area = 0.0
    xc = zero(Vec{3, Float64})
    for facet in facets
        cell = CellCache(dh)
        reinit!(cell, facet[1])
        reinit!(fv, cell, facet[2])
        coords = getcoordinates(cell)
        fill!(fe, 0)
        for q in 1:getnquadpoints(fv)
            dΓ = getdetJdV(fv, q)
            n = getnormal(fv, q)
            area += dΓ
            xc += spatial_coordinate(fv, q, coords) * dΓ
            for i in 1:nb
                fe[i] -= (shape_value(fv, q, i) ⋅ n) * dΓ
            end
        end
        dofs = celldofs(cell)
        for i in 1:nb
            Ffull[dofs[i]] += fe[i]
        end
    end
    xc /= area
    # the resultant and the moment about the centroid, from the nodal forces and the DOFs' node positions
    res = zeros(3)
    mom = zeros(3)
    pos = _dof_positions(dh)
    for (d, x) in pos
        c = x[2]
        f = Ffull[d]
        iszero(f) && continue
        res[c] += f
        r = x[1] - xc
        e = zeros(3)
        e[c] = f
        mom .+= cross(collect(r), e)
    end
    g = free_to_local === nothing ? Ffull :
        (out = zeros(length(free_to_local)); for (d, i) in free_to_local
            out[i] = Ffull[d]
        end; out)
    return (; g, area, resultant = res, moment_centroid = mom, centroid = collect(xc))
end

"""DOF → (position, component) of a vector field `:u` (from the cells' coordinates and dof ordering)"""
function _dof_positions(dh)
    pos = Dict{Int, Tuple{Vec{3, Float64}, Int}}()
    ip = Ferrite.getfieldinterpolation(dh, (1, 1))
    nshape = getnbasefunctions(ip)
    sip = ip.ip                                   # the scalar interpolation of the vector field
    refc = Ferrite.reference_coordinates(sip)
    for cell in CellIterator(dh)
        coords = getcoordinates(cell)
        dofs = celldofs(cell)
        geo = Ferrite.geometric_interpolation(typeof(Ferrite.getcells(dh.grid, cellid(cell))))
        for (a, ξ) in enumerate(refc)
            x = sum(Ferrite.reference_shape_value(geo, ξ, j) * coords[j]
            for j in 1:length(coords))
            for c in 1:3
                d = dofs[3(a - 1) + c]
                pos[d] = (x, c)
            end
        end
    end
    return pos
end

function scale_to_modal_level(g::AbstractVector, φ1::AbstractVector, f_v::Real)
    g .* (f_v / dot(φ1, g))
end
cosine(a::AbstractVector, b::AbstractVector) = dot(a, b) / (norm(a) * norm(b))

end # module
