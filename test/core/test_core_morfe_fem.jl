# A MORFE.jl / MORFEFerrite model as it is. The core arch (rise 3 h,
# hex27 40 × 3 × 1, 4 977 free DOFs, SVK, C = αM; test_core_arch.jl's grid) assembled once by MORFEFerrite; the
# NthOrderModel that MORFEFerrite's `build_model` returns (its SVK terms are FEMMultilinearMaps) through NthOrderModelOperators,
# and the same assembled model through the examples' mesh operators (SparseModelOperators with GradientForces and its field
# form). One product chart each, the same modes (master the mode the crown force loads most, kernel the next three, p = q = 3,
# two letters): every coefficient equal to round-off.
# Needs Ferrite and MORFEFerrite: runs with FEM_GATES=1 under the examples environment, like test_core_arch.jl.
module CoreMorfeFem

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients
using MORFETransients: NthOrderModelOperators

const RUN = get(ENV, "FEM_GATES", "0") == "1"

if RUN
    using Ferrite, MORFEFerrite, Arpack
    include(joinpath(@__DIR__, "MeshChartOperators.jl"))   # the examples' mesh operators and their field form
    using .MeshChartOperators: gradient_forces, GradientForces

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
        return grid, nid(NX, nJ - 1, 0) + 1
    end

    grid, crown_node = mf_grid()
    am = mechanical_model(
        grid; material = SVKMaterial(; E = 160.0e3, ν = 0.22, ρ = 2.32e-3),
        damping = RayleighDamping(; α = 0.0356043044, β = 0.0), dirichlet = "clamp")
    n = am.info.n_dofs
    f2l = am.info.dof_to_free
    dh = am.info.dof_handler
    crown = 0
    for ci in 1:length(grid.cells)
        l = findfirst(==(crown_node), grid.cells[ci].nodes)
        l === nothing && continue
        global crown = f2l[celldofs(dh, ci)[3(l - 1) + 2]]
        break
    end
    b = zeros(n)
    b[crown] = 1.0
    # path 1: the examples' mesh operators (the guard's path)
    f2, f3 = gradient_forces(am)
    opsS = SparseModelOperators(am.M, am.C, am.K; force2 = f2, force3 = f3,
        load = b, sensors = reshape(copy(b), :, 1),
        fields = GradientForces(am))
    # path 2: MORFEFerrite's model as it is, the object MORFE.parametrise takes
    tm = @elapsed nt = MORFEFerrite.build_model(am; master = [1])
    opsM = NthOrderModelOperators(nt.model; load = b, sensors = reshape(copy(b), :, 1))
    λ, V = eigs(am.K, am.M; nev = 8, sigma = 0.0, which = :LM,
        v0 = collect(range(1.0, 2.0; length = n)))
    o = sortperm(real.(λ))
    ω = sqrt.(real.(λ[o]))
    Φ = real.(V[:, o])
    φn = [Φ[:, j] ./ sqrt(dot(Φ[:, j], am.M * Φ[:, j])) for j in 1:8]
    share = [φn[j][crown]^2 / ω[j]^2 for j in 1:8]
    rk = sortperm(share; rev = true)
    jm = rk[1]
    jk = rk[2:4]
    function build(ops)
        parametrise(ops, spectral_pair(ops, Φ[:, jm]),
            [spectral_pair(ops, Φ[:, j]) for j in jk]; master_order = 3,
            joint_order = 3, max_load_letters = 2)
    end
    tS = @elapsed pS = build(opsS)
    tM = @elapsed pM = build(opsM)

    mf_gap(a::AbstractArray{<:Integer}, b::AbstractArray{<:Integer}) = a == b ? 0.0 : Inf
    function mf_gap(a::AbstractArray{<:Number}, b::AbstractArray{<:Number})
        size(a) != size(b) ? Inf :
        (s = maximum(abs, b; init = 0.0);
            d = maximum(abs, Array(a) .- Array(b); init = 0.0); s == 0 ? d : d / s)
    end
    function mf_gap(a::AbstractVector, b::AbstractVector)
        length(a) != length(b) ? Inf :
        maximum((mf_gap(x, y) for (x, y) in zip(a, b)); init = 0.0)
    end
    mf_gap(a, b) = a == b ? 0.0 : Inf
    fields = (:lm, :gM, :rates, :atom_letters, :atom_mode, :drive,
        :mono_atoms, :mono_parent, :exponents, :rows, :obs, :grows)
    gaps = Dict(f => mf_gap(getfield(pM, f), getfield(pS, f)) for f in fields)
    @info @sprintf("arch through both paths: %d DOFs; master mode %d, kernel %s; builds %.1f s (mesh operators) / %.1f s (MORFEFerrite model, build_model %.1f s); atoms %d / %d, f2 %d / %d, f3 %d / %d",
        n, jm, string(jk), tS, tM, tm, pS.counts.atoms, pM.counts.atoms,
        pS.counts.f2, pM.counts.f2, pS.counts.f3, pM.counts.f3)
    @info "coefficient gaps (MORFEFerrite model vs mesh operators, relative to the field's max): " *
          join(["$f $(@sprintf("%.1e", gaps[f]))" for f in fields], ", ")
    @testset "the arch through MORFEFerrite's model and through the mesh operators: the same chart" begin
        @test pM.counts.atoms == pS.counts.atoms &&
              pM.counts.monomials == pS.counts.monomials
        @test maximum(values(gaps)) < 1.0e-9
    end
else
    @info "MORFEFerrite-model arch comparison skipped (set FEM_GATES=1 and run under --project=examples)"
end

end # module
