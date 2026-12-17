# export_mesh_common.jl: the outer surface of a finite element model with its mode shapes, loads and sensors, written to JSON for
# the page's mesh viewer (make_mesh.py). Included by export_mesh_tower.jl, export_mesh_arch.jl, export_mesh_blade.jl and
# export_mesh_hammer_beam.jl.
using Ferrite, LinearAlgebra, Printf

"""the boundary faces of the grid (vertex numbers, faces of one cell only) and the degrees of freedom of every vertex on them"""
function outer_surface(dh)
    grid = dh.grid; seen = Dict{Vector{Int}, Int}(); face = Dict{Vector{Int}, Vector{Int}}()
    for cell in Ferrite.getcells(grid), f in Ferrite.facets(cell)
        key = sort(collect(f)); seen[key] = get(seen, key, 0) + 1; face[key] = collect(f)
    end
    faces = [face[k] for (k, n) in seen if n == 1]
    sort!(faces)
    used = sort(unique(reduce(vcat, faces))); number = Dict(n => i for (i, n) in enumerate(used))
    dofs = Dict{Int, NTuple{3, Int}}()                              # the first dofs of a cell are those of its vertices, three each
    for cell in CellIterator(dh)
        c = Ferrite.getcells(grid, cellid(cell)); d = celldofs(cell); nv = length(Ferrite.vertices(c))
        for i in 1:nv
            dofs[c.nodes[i]] = (d[3i - 2], d[3i - 1], d[3i])
        end
    end
    X = [collect(Ferrite.getnodes(grid, n).x) for n in used]
    return (; nodes = X, faces = [[number[n] - 1 for n in f] for f in faces], dofs = [dofs[n] for n in used])
end

"""a vector on the free unknowns, read at the surface's vertices: three numbers per vertex, zero where the model is clamped"""
function at_vertices(s, v, free_index)
    reduce(vcat, [[(i = free_index(d); i == 0 ? 0.0 : v[i]) for d in ds] for ds in s.dofs])
end

jsn(x::Integer) = string(x); jsn(x::Bool) = string(x)
jsn(x::AbstractFloat) = isfinite(x) ? @sprintf("%.6g", x) : "null"
jsn(x::AbstractString) = "\"" * x * "\""
jsn(x::Union{AbstractVector, Tuple}) = "[" * join(map(jsn, x), ",") * "]"
jsn(x::NamedTuple) = "{" * join((jsn(string(k)) * ":" * jsn(v) for (k, v) in pairs(x)), ",\n") * "}"

const SPECS = get(ENV, "SPECS", joinpath(@__DIR__, "specs"))
function write_mesh(name, s; unit, modes, loads, sensors, info...)
    f = joinpath(mkpath(joinpath(SPECS, name)), "modes_mesh.json")
    write(f, jsn((; unit, info..., nodes = s.nodes, faces = s.faces, modes, loads, sensors)))
    println("written ", f, "  ", filesize(f) ÷ 1024, " KB: ", length(s.nodes), " vertices, ", length(s.faces), " faces, ", length(modes), " modes")
end
"""histories in columns, one line of comment first"""
function write_columns(name, file, comment, head, columns)
    f = joinpath(mkpath(joinpath(SPECS, name)), file)
    open(f, "w") do io
        println(io, "# ", comment); println(io, join(head, ","))
        for i in eachindex(columns[1])
            println(io, join((@sprintf("%.7g", c[i]) for c in columns), ","))
        end
    end
    println("written ", f, "  ", filesize(f) ÷ 1024, " KB")
end
