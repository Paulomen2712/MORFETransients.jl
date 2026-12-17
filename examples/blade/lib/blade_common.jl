# blade_common.jl — the frozen L4 blade definition, shared by blade_physics_v2.jl (S1/S4/records/pressure check) and
# blade_fom.jl (nonlinear and linearised FOM paths). One file so the load, the facets and the sensors cannot drift apart.
#
# FROZEN (identical to the resume-3 definition in retired/resume3_malformed/blade_physics_patched_not_rerun.jl):
#   mesh blade_2.mphtxt, Ti-6Al-4V, clamped root (COMSOL entity 5), non-rotating, C = αM with α = 0.725864 as the setup's config
#   holds it (ω₁/100, ζ₁ = 0.5 %): ten times the thesis's α = 0.0725864 (ζ₁ = 5.0e-4), which model.jl (α/10) and
#   lib/blade_case.jl (BLADE_ALPHA) use; blade_frozen().C keeps the config's value and no script of the thesis uses it;
#   flap direction d = normalised resultant of the former modal load M φ₁ (used ONLY to name a face);
#   one-sided pressure face = boundary facets with area-mean outward normal n̄·(−d) > 0.5; load g = −∫ Nᵀ n dΓ per unit Pa;
#   accelerometers along the flap component (argmax |d|) at the free node nearest 25/50/75 % of the span extent; tip
#   displacement at the node nearest 100 %.
# COMPLETED here (the resume-3 file declared it but left it "NA"): the root strain gauge = spanwise normal strain at the
#   centroid of the pressure-face facet in the 4–6 % span band (from the clamp) that lies outermost against d.
using LinearAlgebra, SparseArrays, Printf, Statistics
import SHA
using Ferrite, MORFE, MORFEFerrite

const ROOT = normpath(joinpath(@__DIR__, "..", "..", "..", ".."))
const WT = normpath(joinpath(@__DIR__, ".."))                # the example folder; only COMMON read it
const OUT = normpath(joinpath(@__DIR__, ".."))
const DATA = joinpath(OUT, "data")
const COMMON = joinpath(@__DIR__, "..", "setup")            # the blade's set-up, beside the example
const BLADE = joinpath(COMMON, "blade")
include(joinpath(BLADE, "setup", "logging.jl"))
include(joinpath(BLADE, "setup", "blade.jl"))
include(joinpath(COMMON, "SurfaceLoads.jl"));
using .SurfaceLoads
include(joinpath(COMMON, "RecordedDrivers.jl"));
using .RecordedDrivers
include(joinpath(@__DIR__, "csvio.jl"));
using .CsvIO

say(args...) = (println(args...); flush(stdout))
utcnow() = Libc.strftime("%Y-%m-%dT%H:%M:%SZ", floor(Int, time()))
sha_file(p) = bytes2hex(SHA.sha256(read(p)))

function blade_frozen(; neig::Integer = 10)
    cfg0 = include(joinpath(BLADE, "solve", "mode_1_order_7_cnf", "config.jl"))
    cfg = merge(cfg0, (neig = Int(neig), check = false))
    tsetup = @elapsed case = blade_case(devnull, cfg; master_indices = [1, 2])
    K, C, M, N = case.K, case.C, case.M, case.n_free

    ND = Dict{Int, NTuple{3, Int}}()
    for cell in CellIterator(case.dh)
        dofs = celldofs(cell)
        nodes = Ferrite.getcells(case.dh.grid, cellid(cell)).nodes
        for (i, node) in enumerate(nodes)
            3i <= length(dofs) || break
            ND[node] = (dofs[3i - 2], dofs[3i - 1], dofs[3i])
        end
    end
    coords = Dict(n => collect(Ferrite.getnodes(case.grid, n).x) for n in keys(ND))
    lo = [minimum(x[c] for x in values(coords)) for c in 1:3]
    hi = [maximum(x[c] for x in values(coords)) for c in 1:3]
    extent = hi .- lo
    span_axis = argmax(extent)
    L = extent[span_axis]

    modal_load = blade_load_shape(case, cfg.forces[1])
    local_to_global = Dict(i => d for (d, i) in case.free_to_local)
    rmodal = zeros(3)
    for i in 1:N
        rmodal[mod1(local_to_global[i], 3)] += modal_load[i]
    end
    dflap = rmodal ./ norm(rmodal)
    flap_component = argmax(abs.(dflap))
    ip = Lagrange{RefPrism, 2}()^3
    geo = Lagrange{RefPrism, 2}()
    bf = boundary_facets(case.grid)
    facets = facets_by_normal(case.dh, ip, geo, bf, -dflap; min_cos = 0.5)
    pp = pressure_pattern(case.dh, ip, geo, facets; free_to_local = case.free_to_local)

    # the clamp: boundary facets whose vertex nodes are all constrained (Dirichlet nodes of COMSOL entity 5)
    dof_node = Dict{Int, Int}()
    for (n, ds) in ND, d in ds

        dof_node[d] = n
    end
    constrained = Set{Int}(dof_node[d] for d in case.ch.prescribed_dofs)
    root_facets = [f
                   for f in bf
                   if all(n -> n in constrained,
        Ferrite.facets(Ferrite.getcells(case.grid, f[1]))[f[2]])]
    fv = FacetValues(FacetQuadratureRule{RefPrism}(4), ip, geo)
    rootA = 0.0
    rootX = zeros(3)
    for f in root_facets
        A, _, xA = facet_area_normal(fv, case.dh, f)
        rootA += A
        rootX .+= collect(xA)
    end
    x_root = rootX ./ rootA
    span_from_root(x) = abs(x[span_axis] - x_root[span_axis]) / L

    # sensors (frozen rule)
    free_nodes = [n for (n, ds) in ND if haskey(case.free_to_local, ds[flap_component])]
    function nearest_span(frac)
        target = lo[span_axis] + frac * L
        n = free_nodes[argmin([abs(coords[k][span_axis] - target) for k in free_nodes])]
        return n, case.free_to_local[ND[n][flap_component]]
    end
    sensors = [(name = nm, frac = fr, node = nearest_span(fr)[1],
                   row = nearest_span(fr)[2])
               for (nm, fr) in (("accel_25", 0.25), ("accel_50", 0.50),
        ("accel_75", 0.75), ("tip_displacement", 1.0))]

    # edgewise accelerometers (declared addition D6, 05:43, before any FOM result; checker RT-L4-2, order §M2): the same three
    # nodes, the Cartesian component nearest the edgewise axis s × d (the flap ones use the component nearest d)
    e_edge = cross([c == span_axis ? 1.0 : 0.0 for c in 1:3], dflap)
    e_edge ./= norm(e_edge)
    edge_component = argmax(abs.(e_edge))
    edge_sensors = [(name = s.name * "_edge", frac = s.frac, node = s.node,
                        row = case.free_to_local[ND[s.node][edge_component]])
                    for s in sensors[1:3]]

    # root strain gauge (completed definition, see header)
    cand = Tuple{Float64, Int, Vector{Float64}, FacetIndex}[]
    for f in facets
        A, _, xA = facet_area_normal(fv, case.dh, f)
        xc = collect(xA) ./ A
        s = span_from_root(xc)
        0.04 <= s <= 0.06 && push!(cand, (dot(xc, dflap), length(cand) + 1, xc, f))
    end
    isempty(cand) && error("no pressure-face facet in the 4–6 % span band")
    gauge = cand[argmin([c[1] for c in cand])]
    gf = gauge[4]
    refv = Ferrite.reference_coordinates(Lagrange{RefPrism, 1}())
    fverts = Ferrite.reference_faces(RefPrism)[gf[2]]
    ξ = sum(refv[v] for v in fverts) / length(fverts)
    cvp = CellValues(QuadratureRule{RefPrism}([1.0], [ξ]), ip, geo)
    reinit!(cvp, getcoordinates(case.grid, gf[1]))
    cdofs = celldofs(case.dh, gf[1])
    strain_row = zeros(N)
    for i in 1:getnbasefunctions(cvp)
        G = shape_gradient(cvp, 1, i)            # ∂(N_i e_c)/∂x as a 3×3 tensor
        v = G[span_axis, span_axis]
        haskey(case.free_to_local, cdofs[i]) &&
            (strain_row[case.free_to_local[cdofs[i]]] += v)
    end
    gauge_point = spatial_coordinate(cvp, 1, getcoordinates(case.grid, gf[1]))

    return (; case, cfg, K, C, M, N, tsetup, ND, coords, lo, hi,
        extent, span_axis, L, modal_load, dflap, flap_component,
        ip, geo, bf, facets, pp, g = pp.g, root_facets,
        x_root, span_from_root, sensors, strain_row,
        edge_sensors, edge_component, e_edge,
        gauge_facet = gf, gauge_point = collect(gauge_point),
        gauge_span = span_from_root(collect(gauge_point)),
        constrained)
end

"""mass-normalised real undamped mode shapes of the first `n` pairs (phase-rotated by the entry of largest modulus)"""
function real_modes(B, n)
    Φ = zeros(B.N, n)
    imres = zeros(n)
    for j in 1:n
        y = B.case.Y[:, 1, 2j - 1]
        k = argmax(abs.(y))
        y = y .* (conj(y[k]) / abs(y[k]))
        imres[j] = norm(imag.(y)) / norm(real.(y))
        φ = real.(y)
        φ ./= sqrt(dot(φ, B.M * φ))
        Φ[:, j] = φ
    end
    return Φ, imres
end
