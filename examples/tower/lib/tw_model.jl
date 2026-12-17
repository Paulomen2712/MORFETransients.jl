# tw_model.jl — the tower's assembly and mode classification (functions only; included by tw_preamble.jl and tw_g1.jl).
"""the DOF coordinates of a vector Lagrange field (celldofs interleave the 3 components per base function)"""
function dof_coordinates(dh, ipq)
    grid = dh.grid
    cell1 = Ferrite.getcells(grid, 1)
    gip = Ferrite.geometric_interpolation(typeof(cell1))
    refc = Ferrite.reference_coordinates(ipq)
    X = zeros(3, ndofs(dh))
    comp = zeros(Int, ndofs(dh))
    for cc in CellIterator(dh)
        xe = getcoordinates(cc)
        dd = celldofs(cc)
        for (i, ξ) in enumerate(refc)
            x = sum(Ferrite.reference_shape_value(gip, ξ, a) * xe[a] for a in eachindex(xe))
            for c in 1:3
                X[:, dd[3(i - 1) + c]] .= x
                comp[dd[3(i - 1) + c]] = c
            end
        end
    end
    return X, comp
end

"""the tower: clamped on the facet set `ground` (x, y, z), free elsewhere; added density on the band layers"""
function tower_model(mesh_path::AbstractString; material::SVKMaterial,
        bands, fe_order::Int = 2, quad_order::Int = 3)
    grid = togrid(mesh_path)
    cell1 = Ferrite.getcells(grid, 1)
    RefShape = Ferrite.getrefshape(cell1)
    ipq = Lagrange{RefShape, fe_order}()
    ip = ipq^3
    qr = QuadratureRule{RefShape}(quad_order)
    geo_ip = Ferrite.geometric_interpolation(typeof(cell1))
    cv = CellValues(qr, ip, geo_ip)
    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "ground"), (x, t) -> zeros(3), [1, 2, 3]))
    close!(ch)
    update!(ch, 0.0)
    K_full = allocate_matrix(dh)
    M_full = allocate_matrix(dh)
    svk_assemble_KM!(K_full, M_full, dh, cv, material)
    # the bands: element layer of each cell from its centroid; structural mass and layer volumes
    dz = bands["dz"]
    nz = bands["nz"]
    layer = Dict{Int, Int}()
    vol = zeros(nz)
    Vtot = 0.0
    for cc in CellIterator(dh)
        reinit!(cv, cc)
        xe = getcoordinates(cc)
        zc = sum(x[3] for x in xe) / length(xe)
        l = clamp(ceil(Int, zc / dz - 1e-9), 1, nz)
        layer[cellid(cc)] = l
        v = sum(getdetJdV(cv, q) for q in 1:getnquadpoints(cv))
        vol[l] += v
        Vtot += v
    end
    m_struct = material.ρ * Vtot
    ρadd = zeros(nz)
    n_f = bands["n_f"]
    if n_f >= 2 && bands["slab_ratio"] > 0
        m_storey = m_struct / n_f
        for l in bands["slab_layers"]
            ρadd[l] += bands["slab_ratio"] * m_storey / vol[l]
        end
    end
    bands["roof_ratio"] > 0 && (ρadd[nz] += bands["roof_ratio"] * m_struct / vol[nz])
    m_added = sum(ρadd .* vol)
    if m_added > 0
        Madd = allocate_matrix(dh)
        asm = start_assemble(Madd)
        n = ndofs_per_cell(dh)
        Me = zeros(n, n)
        for cc in CellIterator(dh)
            ρa = ρadd[layer[cellid(cc)]]
            ρa == 0 && continue
            reinit!(cv, cc)
            fill!(Me, 0)
            for q in 1:getnquadpoints(cv)
                dΩ = getdetJdV(cv, q)
                for r in 1:n, s in 1:n

                    Me[r, s] += ρa * (shape_value(cv, q, r) ⋅ shape_value(cv, q, s)) * dΩ
                end
            end
            assemble!(asm, celldofs(cc), Me)
        end
        M_full = M_full + Madd
    end
    free = sort(setdiff(1:ndofs(dh), ch.prescribed_dofs))
    free_to_local = Dict(d => i for (i, d) in enumerate(free))
    n_free = length(free)
    K = K_full[free, free]
    M = M_full[free, free]
    factory(deg::Int, max_cols::Int) = svk_nonlinearity(
        deg, dh, cv, free_to_local, n_free, material)
    Xd, comp = dof_coordinates(dh, ipq)
    return (; K, M, K_full, M_full, factory, grid, dh, cv, ip, ipq, geo_ip, free,
        free_to_local, n_free, prescribed = sort(collect(ch.prescribed_dofs)),
        Xd, comp, m_struct, m_added, Vtot, layer_vol = vol, ρadd)
end

"""the kinetic-energy share of each displacement component (x, y, z) of a mode φ (free DOFs), and its twist measure: the mean of the
normalised correlations of u_x with −y and of u_y with x (1 for a rigid section rotation, ≈ 0 for bending)"""
function mode_kind(φ, mdl, M)
    fr = mdl.free
    c = mdl.comp[fr]
    X = mdl.Xd[:, fr]
    Mφ = M * φ
    e = [sum(φ[c .== k] .* Mφ[c .== k]) for k in 1:3]
    e ./= sum(e)
    ux = φ[c .== 1]
    yx = X[2, c .== 1]
    uy = φ[c .== 2]
    xy = X[1, c .== 2]
    tw = (abs(dot(ux, yx)) / (norm(ux) * norm(yx) + eps()) +
          abs(dot(uy, xy)) / (norm(uy) * norm(xy) + eps())) / 2
    kind = e[3] > 0.5 ? "axial" :
           tw > 0.5 ? "torsion" : e[1] >= e[2] ? "bending x" : "bending y"
    return kind, e, tw
end
