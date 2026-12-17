# The core arch's grid (rise 3 h, hex27 40 × 3 × 1, clamped ends; test_core_arch.jl's grid) and its crown's vertical dof, for the
# tests that build the arch through MORFEFerrite (test_core_morfe_fem.jl's construction, shared). Needs Ferrite and MORFEFerrite
# in scope (FEM_GATES=1, --project=examples).
function mf_grid()
    L, Hb, W = 1000.0, 10.0, 24.0
    NX, NY, NZ = 40, 3, 1
    r = 3.0 * Hb
    nI, nJ, nK = 2NX + 1, 2NY + 1, 2NZ + 1
    nid(I, J, K) = I + nI * (J + nJ * K)
    nodes = Vector{Ferrite.Node{3, Float64}}(undef, nI * nJ * nK)
    for K in 0:(nK - 1), J in 0:(nJ - 1), I in 0:(nI - 1)
        Xp = I / (2NX) * L
        Yp = J / (2NY) * Hb - Hb / 2
        Zp = K / (2NZ) * W
        yc = r * sin(pi * Xp / L)
        s = (r * pi / L) * cos(pi * Xp / L)
        g = sqrt(1 + s^2)
        nodes[nid(I, J, K) + 1] = Ferrite.Node(Vec{3}((Xp - Yp * s / g, yc + Yp / g, Zp)))
    end
    ref = Ferrite.reference_coordinates(Lagrange{RefHexahedron, 2}())
    loc = [(round(Int, x[1]) + 1, round(Int, x[2]) + 1, round(Int, x[3]) + 1) for x in ref]
    cells = QuadraticHexahedron[]
    for ez in 0:(NZ - 1), ey in 0:(NY - 1), ex in 0:(NX - 1)
        push!(cells,
            QuadraticHexahedron(ntuple(
                l -> nid(2ex + loc[l][1], 2ey + loc[l][2], 2ez +
                                                           loc[l][3]) +
                     1, 27)))
    end
    clamped = Set{Int}(nid(I, J, K) + 1
    for I in (0, nI - 1), J in 0:(nJ - 1), K in 0:(nK - 1))
    grid = Grid(cells, nodes)
    fs = Set{FacetIndex}()
    for (ci, cell) in enumerate(getcells(grid)), (f, vs) in enumerate(Ferrite.facets(cell))

        all(in(clamped), vs) && push!(fs, FacetIndex(ci, f))
    end
    addfacetset!(grid, "clamp", fs)
    return grid, nid(NX, nJ - 1, 0) + 1
end

# the free dof of the crown node's vertical displacement
function mf_crown(grid, am, crown_node)
    f2l = am.info.dof_to_free
    dh = am.info.dof_handler
    for ci in 1:length(grid.cells)
        l = findfirst(==(crown_node), grid.cells[ci].nodes)
        l === nothing && continue
        return f2l[celldofs(dh, ci)[3(l - 1) + 2]]
    end
    throw(ArgumentError("crown node not found"))
end
