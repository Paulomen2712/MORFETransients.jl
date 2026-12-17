# The mesh entry (ext/MORFETransientsMORFEFerriteExt.jl): loads and sensors named by a place of the mesh, and MORFE.jl's call on an
# assembled model. A shallow arch of a few quadratic hexahedra: the reduced model built through MORFEFerrite's own terms against the one
# built through the examples' gradient operator on the same modes, the outputs equal to 1e-10.
# Needs Ferrite and MORFEFerrite: runs with FEM_GATES=1 under the examples environment.
module FerriteEntry

using Test, LinearAlgebra, SparseArrays
using MORFE, MORFETransients

if get(ENV, "FEM_GATES", "0") == "1"
    using Ferrite, MORFEFerrite
    using MORFEFerrite.StructuralSVK: mechanical_model, SVKMaterial, RayleighDamping
    include(joinpath(@__DIR__, "..", "core", "MeshChartOperators.jl"))
    using .MeshChartOperators: gradient_forces

    # a shallow sine arch of 6 hexahedra of 27 nodes, length 100 (x), thickness 2 (y), width 4 (z), rise 4; both ends clamped
    function small_arch()
        node(i, j, k) = 1 + i + 13 * (j + 3k)
        nodes = [Ferrite.Node(Vec(100i / 12, j - 1 + 4sin(pi * i / 12), 2.0k)) for i in 0:12, j in 0:2, k in 0:2]
        corner = [round.(Int, Tuple(x)) .+ 1 for x in Ferrite.reference_coordinates(Lagrange{RefHexahedron, 2}())]
        cells = [QuadraticHexahedron(Tuple(node(2e + a, b, c) for (a, b, c) in corner)) for e in 0:5]
        grid = Grid(cells, vec(nodes))
        facets_where(test) = Set(FacetIndex(c, f) for (c, cell) in enumerate(cells) for (f, corners) in enumerate(Ferrite.facets(cell))
        if all(k -> test(nodes[k].x), corners))
        addfacetset!(grid, "clamp", facets_where(x -> x[1] < 1.0e-9 || x[1] > 100 - 1.0e-9))
        addfacetset!(grid, "inner top", facets_where(x -> 16 < x[1] < 84 && x[2] > 4sin(pi * x[1] / 100) + 1 - 1.0e-9))
        return grid
    end
    const GRID = small_arch()
    const ARCH = mechanical_model(GRID; material = SVKMaterial(; E = 160.0e3, ν = 0.22, ρ = 2.32e-3),
        damping = RayleighDamping(; α = 0.002, β = 0.0005), dirichlet = "clamp")
    node_at(x) = argmin([norm(n.x - x) for n in GRID.nodes])
    const CROWN = node_at(Vec(50.0, 5.0, 2.0))

    # the displacement field u(x) = a + Gx at the free unknowns (the clamped ends excluded, so for weights away from them)
    function linear_field(a, G)
        u = zeros(ARCH.info.n_dofs)
        dh = ARCH.info.dof_handler
        for (k, node) in enumerate(GRID.nodes), d in 1:3
            i = get(ARCH.info.dof_to_free, MORFEFerrite.Common.node_dof(dh, k, d), 0)
            i == 0 || (u[i] = a[d] + dot(G[d, :], node.x))
        end
        return u
    end

    @testset "A load and a sensor at a node, at several nodes, on a surface and at a point" begin
        a, G = [0.3, -0.7, 0.2], [0.01 0.02 0.03; -0.02 0.05 0.01; 0.04 0.0 -0.01]
        u = linear_field(a, G)
        field(x) = a .+ G * x
        x0 = GRID.nodes[CROWN].x
        g = Load(ARCH; at = CROWN, direction = :y).g0
        @test count(!iszero, g) == 1 && sum(g) == 1 && dot(g, u) ≈ field(x0)[2]
        @test sensors(ARCH; at = CROWN, direction = :y) == reshape(g, :, 1)
        @test Load(ARCH; at = CROWN, direction = 2).g0 == g == Load(ARCH; at = CROWN, direction = (0, 3, 0)).g0
        # the point with the node's coordinates is the node
        @test Load(ARCH; at = Tuple(x0), direction = :y).g0 ≈ g atol = 1.0e-8
        # several nodes: the mean of their displacements
        others = [CROWN, node_at(Vec(50.0, 3.0, 2.0))]
        s = sensors(ARCH; at = others, direction = :x)
        @test dot(s[:, 1], u) ≈ sum(field(GRID.nodes[k].x)[1] for k in others) / 2
        # a point inside an element: an oblique direction
        e = normalize([1.0, 2.0, -1.0])
        p = Vec(45.0, 4sin(pi * 45 / 100), 1.3)
        @test dot(Load(ARCH; at = Tuple(p), direction = (1, 2, -1)).g0, linear_field(a, zeros(3, 3))) ≈ dot(e, a)
        # a surface away from the supports: a uniform displacement reads as itself
        t = Load(ARCH; at = "inner top", direction = :y).g0
        @test dot(t, linear_field(a, zeros(3, 3))) ≈ a[2]
        # what cannot be placed
        @test_throws ArgumentError Load(ARCH; at = "nowhere", direction = :y)
        @test_throws ArgumentError Load(ARCH; at = (50.0, 50.0, 2.0), direction = :y)
        @test_throws ArgumentError Load(ARCH; at = node_at(Vec(0.0, 1.0, 2.0)), direction = :y)        # a clamped node
        @test_throws ArgumentError Load(ARCH; at = CROWN, direction = :up)
    end

    @testset "MORFE.jl's call on an assembled model: MORFEFerrite's terms and the gradient operator give the same reduced model" begin
        place = (; at = CROWN, direction = :y)
        (; model, spectral, meta) = build_model(ARCH; master = [1], nev = 8)
        reduced = parametrise(ARCH, spectral, 5, [Load(ARCH; place...)]; joint_order = 3, sensors = sensors(ARCH; place...))
        @test reduced.truncation.master_order == 5
        # the model that build_model returns gives the same numbers
        again = parametrise(model, spectral, 5, [Load(ARCH; place...)]; joint_order = 3, sensors = sensors(ARCH; place...))
        @test again.rows == reduced.rows && again.obs == reduced.obs
        # the same masters and kept slaves through the matrices and the gradient operator
        f2, f3 = gradient_forces(ARCH)
        ops = SparseModelOperators(ARCH.M, ARCH.C, ARCH.K; force2 = f2, force3 = f3, load = [Load(ARCH; place...)], sensors = sensors(ARCH; place...))
        @test length(reduced.truncation.kept_slaves) >= 1
        pair(k) = spectral_pair(ops, meta.spectrum.eigenvalues[k], meta.spectrum.eigenmodes[:, 1, k])
        master, kept = pair(1), [pair(k) for k in reduced.truncation.kept_slaves]
        other = parametrise(ops, master, kept; master_order = 5, joint_order = 3, max_load_letters = 2)
        T = 2pi / abs(imag(master.λ))
        hit(t) = t < T / 4 ? 40.0 * sin(4pi * t / T)^2 : 0.0
        a = integrate_product(reduced, hit, (0.0, 5T); dt = T / 400).obs
        b = integrate_product(other, hit, (0.0, 5T); dt = T / 400).obs
        error = norm(a - b) / norm(b)
        @info "the small arch ($(ARCH.info.n_dofs) unknowns), largest displacement $(maximum(abs, a)): the two builds differ by $error"
        @test error <= 1.0e-10
    end
else
    @info "mesh entry skipped (set FEM_GATES=1 and run under --project=examples)"
end

end # module
