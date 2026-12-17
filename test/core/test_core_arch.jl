# The core suite's additive regression on the arch: the arch of the mesh-chart port (rise 3 h, hex27
# 40 × 3 × 1, 4 977 free DOFs, SVK, C = αM) built procedurally (no stored mesh), a unit vertical force at the crown as the one
# additive letter, master = the mode it loads most, kernel = the next, p = q = 3, two letters; one Gaussian pulse over 3 T₁ at
# T₁/400. The crown response and the counts must equal the stored reference (written once by `CORE_ARCH_WRITE=1`).
# Needs Ferrite and MORFEFerrite: runs with FEM_GATES=1 under the examples environment, like test/FEM; skipped otherwise.
#     FEM_GATES=1 julia --project=examples test/core/runtests.jl
module CoreArch

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients

const RUN = get(ENV, "FEM_GATES", "0") == "1"
const REF = joinpath(@__DIR__, "data", "arch_reference.csv")

if RUN
    using Ferrite, MORFEFerrite, Arpack
    include(joinpath(@__DIR__, "MeshChartOperators.jl"))   # the examples' mesh operators and their field form
    using .MeshChartOperators: gradient_forces, GradientForces

    function arch_grid()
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
            nodes[nid(I, J, K) + 1] = Ferrite.Node(Vec{3}((
                Xp - Yp * s / g, yc + Yp / g, Zp)))
        end
        ref = Ferrite.reference_coordinates(Lagrange{RefHexahedron, 2}())
        loc = [(round(Int, x[1]) + 1, round(Int, x[2]) + 1, round(Int, x[3]) + 1)
               for x in ref]
        cells = QuadraticHexahedron[]
        for ez in 0:(NZ - 1), ey in 0:(NY - 1), ex in 0:(NX - 1)
            push!(cells,
                QuadraticHexahedron(ntuple(
                    l -> nid(2ex + loc[l][1], 2ey + loc[l][2], 2ez + loc[l][3]) + 1, 27)))
        end
        clamped = Set{Int}(nid(I, J, K) + 1
        for I in (0, nI - 1), J in 0:(nJ - 1), K in 0:(nK - 1))
        grid = Grid(cells, nodes)
        fs = Set{FacetIndex}()
        for (ci, cell) in enumerate(getcells(grid)),
            (f, vs) in enumerate(Ferrite.facets(cell))

            all(in(clamped), vs) && push!(fs, FacetIndex(ci, f))
        end
        addfacetset!(grid, "clamp", fs)
        return grid, nid(NX, nJ - 1, 0) + 1                                # the grid and the crown's top node
    end

    grid, crown_node = arch_grid()
    model = mechanical_model(
        grid; material = SVKMaterial(; E = 160.0e3, ν = 0.22, ρ = 2.32e-3),
        damping = RayleighDamping(; α = 0.0356043044, β = 0.0), dirichlet = "clamp")
    n = model.info.n_dofs
    f2l = model.info.dof_to_free
    dh = model.info.dof_handler
    crown = 0
    for ci in 1:length(grid.cells)
        l = findfirst(==(crown_node), grid.cells[ci].nodes)
        l === nothing && continue
        global crown = f2l[celldofs(dh, ci)[3(l - 1) + 2]]
        break      # the vertical DOF of the crown node
    end
    b = zeros(n)
    b[crown] = 1.0
    f2, f3 = gradient_forces(model)
    ops = SparseModelOperators(model.M, model.C, model.K; force2 = f2, force3 = f3,
        load = b, sensors = reshape(copy(b), :, 1),
        fields = GradientForces(model))
    λ, V = eigs(model.K, model.M; nev = 6, sigma = 0.0, which = :LM,
        v0 = collect(range(1.0, 2.0; length = n)))
    o = sortperm(real.(λ))
    ω = sqrt.(real.(λ[o]))
    Φ = real.(V[:, o])
    φn = [Φ[:, j] ./ sqrt(dot(Φ[:, j], model.M * Φ[:, j])) for j in 1:6]
    load_share = [φn[j][crown]^2 / ω[j]^2 for j in 1:6]                 # the crown displacement per unit impulse, by mode
    jm, jk = sortperm(load_share; rev = true)[1:2]                     # master: the mode the crown force loads most; kernel: the next
    pc = parametrise(ops, spectral_pair(ops, Φ[:, jm]), [spectral_pair(ops, Φ[:, jk])];
        master_order = 3, joint_order = 3, max_load_letters = 2)
    T1 = 2pi / ω[jm]
    h = T1 / 400
    N = 1200
    I0 = 0.5 * ω[jm] / φn[jm][crown]^2                                  # a crown displacement of about 0.5 (0.05 h) from the master
    X = [I0 * exp(-(((j - 1) * h / 2 - 0.5T1) / (0.2T1))^2) / (0.2T1 * sqrt(pi))
         for j in 1:(2N + 1)]
    y = integrate_product(pc, h, X).obs[1, :]
    counts = (jm, jk, pc.counts.atoms, pc.counts.monomials,
        pc.counts.factorisations, pc.counts.f2, pc.counts.f3)
    if get(ENV, "CORE_ARCH_WRITE", "0") == "1"
        mkpath(dirname(REF))
        open(REF, "w") do io
            println(io,
                "# arch regression reference: master,kernel,atoms,monomials,factorisations,f2,f3 = ",
                join(counts, ","))
            foreach(v -> println(io, @sprintf("%.17g", v)), y)
        end
        @info "arch reference written: $(length(y)) samples, peak $(maximum(abs, y)), counts $counts"
    end
    get(ENV, "CORE_ARCH_WRITE", "0") == "1" ? (@test_skip false) :      # a run that writes the reference cannot test against it
    @testset "additive regression on the arch (crown response and counts against the stored reference)" begin
        lines = readlines(REF)
        ref_counts = Tuple(parse.(Int, split(split(lines[1], "= ")[2], ",")))
        yref = parse.(Float64, lines[2:end])
        gap = maximum(abs, y .- yref) / maximum(abs, yref)
        @info "arch: max |y − y_ref| / max |y_ref| = $gap; counts $counts (reference $ref_counts)"
        @test counts == ref_counts && gap <= 1.0e-8
    end
else
    @info "arch regression skipped (set FEM_GATES=1 and run under --project=examples)"
end

end # module
