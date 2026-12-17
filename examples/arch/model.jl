# model.jl (arch): the shallow arch of Section 6.5 (Shallow arch under short pulses) (Figure 6.14, fig:E-arch) as a finite element
# model, eq. (2.1) of Section 2.2 (Finite element method). Geometry: span L = 1000, thickness h = H = 10, width W = 24 (units: mm, so
# the forces are in N and the times in ms), rise 3 h, a sine-shaped midline; 40 x 3 x 1 hex27 elements, both end faces clamped, 4977
# free DOFs. Saint Venant-Kirchhoff material (E = 160e3 MPa, nu = 0.22, rho = 2.32e-3 g/mm^3), mass damping C = alpha M with the
# stored alpha. K and M are assembled by MORFEFerrite and checked against the stored matrices; the load pattern b and the crown DOF
# come from the stored arrays. The quadratic and cubic internal forces f2(u, u), f3(u, u, u) of Section 2.2 (unnumbered) are evaluated
# by the shared helper examples/common/MeshOperators.jl.
#
#   arch_model(; nev = 30)  -> (; model, ops, omega, Phi, perm, crown, S, f2, f3, b, n, T1)
#
# The stored data (the probe's matrices, alpha, load, crown DOF, natural frequencies) are read from fixtures/.
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using LinearAlgebra, SparseArrays, Printf
using Ferrite, MORFEFerrite, Arpack
using MORFETransients
const SPM = MORFETransients.StochasticParametrisationMethod
include(joinpath(@__DIR__, "..", "common", "MeshOperators.jl"))
using .MeshOperators

const FIXTURES = thesis_data("arch", "fixtures")
const KERNEL_FIXTURE = joinpath(
    FIXTURES, "investigations", "mesh_chart_port_2026-11-13", "data", "arch")
say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))

# the master pair: the first symmetric bending mode, FE mode 3; its stored angular frequency (rad/ms) and period (ms)
const OMEGA_MASTER = 1.7802152227
const T1 = 2π / OMEGA_MASTER

# The grid of the probe that made the stored matrices: nodes numbered I + nI (J + nJ K), 0-based, as the probe did.
function arch_grid()
    RISE_H = 3.0
    L, H, W = 1000.0, 10.0, 24.0
    NX, NY, NZ = 40, 3, 1
    nI, nJ, nK = 2NX + 1, 2NY + 1, 2NZ + 1
    nid(I, J, K) = I + nI * (J + nJ * K)
    r = RISE_H * H
    nodes = Vector{Ferrite.Node{3, Float64}}(undef, nI * nJ * nK)
    for K in 0:(nK - 1), J in 0:(nJ - 1), I in 0:(nI - 1)
        Xp = I / (2NX) * L
        Yp = J / (2NY) * H - H / 2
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
    return Grid(cells, nodes), clamped, nid
end

# For every Ferrite free DOF, the probe's free index (1-based): the stored vectors are in the probe's order.
function probe_permutation(model, grid, clamped)
    dh = model.info.dof_handler
    f2l = model.info.dof_to_free
    n = model.info.n_dofs
    nn = length(grid.nodes)
    rank = zeros(Int, nn)
    c = 0
    for i in 1:nn
        i in clamped && continue
        c += 1
        rank[i] = c
    end
    perm = zeros(Int, n)
    for ci in 1:length(grid.cells)
        cd = celldofs(dh, ci)
        nodes = grid.cells[ci].nodes
        for (l, d) in enumerate(cd)
            f = get(f2l, d, 0)
            f == 0 && continue
            node = nodes[(l - 1) ÷ 3 + 1]
            comp = (l - 1) % 3 + 1
            perm[f] = 3 * (rank[node] - 1) + comp
        end
    end
    return perm
end

# The model, its operators for the package (load b, crown readout), the first nev eigenpairs (mass-normalised modes), and
# the internal forces f2, f3 for the full model's Newton iteration.
function arch_model(; nev = 30)
    S = read_convolution_fixture(KERNEL_FIXTURE)
    α = S["alpha"][1]
    n = Int(S["n"][1])
    grid, clamped, _ = arch_grid()
    # clamp through the end faces' facet set: a node-set Dirichlet condition fixes only the vertex DOFs of quadratic cells
    fs = Set{FacetIndex}()
    for (ci, cell) in enumerate(getcells(grid)), (f, vs) in enumerate(Ferrite.facets(cell))

        all(in(clamped), vs) && push!(fs, FacetIndex(ci, f))
    end
    addfacetset!(grid, "clamp", fs)
    t = @elapsed model = mechanical_model(
        grid; material = SVKMaterial(; E = 160.0e3, ν = 0.22, ρ = 2.32e-3),
        damping = RayleighDamping(; α = α, β = 0.0), dirichlet = "clamp")
    say(@sprintf("assembled %d free DOFs in %.1f s (%d clamped facets)",
        model.info.n_dofs, t, length(fs)))
    model.info.n_dofs == n || error("free DOFs $(model.info.n_dofs) ≠ the probe's $n")
    perm = probe_permutation(model, grid, clamped)
    sort(perm) == 1:n || error("the DOF map is not a permutation")
    Kp = sparse(Int.(S["K_i"]), Int.(S["K_j"]), S["K_v"], n, n)
    Mp = sparse(Int.(S["M_i"]), Int.(S["M_j"]), S["M_v"], n, n)
    gK = maximum(abs, model.K .- Kp[perm, perm]) / maximum(abs, Kp)
    gM = maximum(abs, model.M .- Mp[perm, perm]) / maximum(abs, Mp)
    say(@sprintf("gate: Ferrite K vs the stored K %.2e, M %.2e (max entry, relative)", gK,
        gM))
    b = S["b"][perm]
    crown = findfirst(==(Int(S["crown_dof"][1])), perm)
    sensor = zeros(n)
    sensor[crown] = 1.0
    f2, f3 = gradient_forces(model)
    ts = isdefined(SPM, :threadsafe_operators) ? (; threadsafe = true) : (;)
    ops = SparseModelOperators(model.M, model.C, model.K; force2 = f2,
        force3 = f3, load = b, sensors = sensor, ts...)
    t = @elapsed λ, V = eigs(model.K, model.M; nev, sigma = 0.0, which = :LM,
        v0 = collect(range(1.0, 2.0; length = n)))
    o = sortperm(real.(λ))
    ω = sqrt.(real.(λ[o]))
    Φ = real.(V[:, o])
    for j in 1:nev
        Φ[:, j] ./= sqrt(dot(Φ[:, j], model.M * Φ[:, j]))
    end
    say(@sprintf("eigen-solve %d modes in %.1f s; ω vs the probe's FE ω: max rel. %.1e",
        nev, t,
        maximum(abs.(ω .- S["omega_all"][1:nev]) ./ S["omega_all"][1:nev])))
    Fg = GradientForces(model)                 # the full model's internal force (`internal_force`, one real pass)
    f2g(u, v) = MeshOperators.gradient_force2(Fg, u, v)
    f3g(u, v, w) = MeshOperators.gradient_force3(Fg, u, v, w)
    bl = vec(SPM.model_load(ops))
    say(@sprintf("master FE 3: ω %.10f (stored ωm %.10f), phi_3(crown) = %.10g",
        ω[3], OMEGA_MASTER, Φ[crown, 3]))
    return (; model, ops, omega = ω, Phi = Φ, perm, crown,
        S, gK, gM, f2 = f2g, f3 = f3g, Fg, b = bl, n, T1)
end

# the internal force f2(u, u) + f3(u, u, u) of the full model (Section 2.2), for a real displacement u
internal_force(A, u) = MeshOperators.gradient_internal_force(A.Fg, u)

# the master pair and the kernel pairs as spectral pairs of the package (the eigenpairs of the masters, Section 3.3),
# from FE mode numbers
function arch_modes(A, master_fe, kernel_fe)
    (spectral_pair(A.ops, A.Phi[:, master_fe]),
        [spectral_pair(A.ops, A.Phi[:, j]) for j in kernel_fe])
end
