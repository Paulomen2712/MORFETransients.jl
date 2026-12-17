"""
The blade FE case, owned in one place.

`MainLorenz.jl` and `MainStochastic.jl` shared ~52 lines byte-for-byte — mesh, Dirichlet
set, `K`/`M`/`C`, the modally damped eigensolve, the master slices and the two SVK terms.
Two copies of a mesh setup is two things that can drift apart while both keep running, and
the stochastic page's whole claim is that it is the *same blade* the deterministic page
solves. So it is one function, called by both.

`blade_case` stops at the point where the two drivers genuinely differ: the multiindex set.
That set is built from `NVAR`, and `NVAR` is what the two pages disagree about — 5 for the
Lorenz driver's external block, 3 for the noise-scale coordinate. The SVK terms need the
monomial count for their quadrature-point buffers, so they are a second call
(`blade_nonlinear_terms`) taken after the caller has built its own `mset`.

The mesh loader and the assembly come from MORFEFerrite (`load_comsol_grid`,
`svk_assemble_KM!`, `svk_nonlinearity`); include `setup/logging.jl` before this file.
"""

using Ferrite
using LinearAlgebra
using SparseArrays
using StaticArrays: SVector
using MORFE

# Ti-6Al-4V, SI. The mesh extent is 1.006 m and the assembled `K`, `M` are in N/m and kg —
# the units the `summary.log` header used to claim (`mm·kg·s`, `MPa`, `kg/mm³`) are the
# arch example's and were never this blade's.
# The FEM route, from MORFEFerrite rather than from copies that used to live in
# `setup/mesh.jl` and `setup/assembly.jl`. `load_comsol_grid` is re-exported by
# MORFEFerrite; the two SVK entry points are not, so they are named here explicitly.
using MORFEFerrite.StructuralSVK: svk_assemble_KM!, svk_nonlinearity

# COMSOL geometric entity IDs (1-indexed, i.e. the raw file ID + 1) of the clamped root.
# Moved here when `setup/mesh.jl` was deleted: it is a property of THIS blade, not of the
# mphtxt reader, and `load_comsol_grid` takes it as an argument for exactly that reason.
# The word families the stored artifacts are sliced to.
include(joinpath(@__DIR__, "word_families.jl"))

const DIRICHLET_BND_IDS = Set{Int}([5])

const BLADE_MATERIAL = (
    name = "titanium alloy (Ti-6Al-4V), SI",
    E = 104.0e9,          # Pa
    ν = 0.3,
    ρ = 4400.0,           # kg/m³
    λ = 104.0e9 * 0.3 / ((1 + 0.3) * (1 - 2 * 0.3)),   # Pa
    μ = 104.0e9 / (2 * (1 + 0.3))                       # Pa
)

const BLADE_MESH = joinpath(@__DIR__, "..", "blade_2.mphtxt")

"""
    blade_case(out, cfg; mesh_file, master_indices) -> NamedTuple

Mesh, constraints, `K`/`M`/`C`, the modally damped eigensolve and the master-mode slices.

Everything downstream of the multiindex set is deliberately *not* here: see the file
header. `out` receives the mesh and mode tables, so the two drivers print the same ones.
"""
function blade_case(
        out,
        cfg;
        mesh_file::AbstractString = BLADE_MESH,
        master_indices::AbstractVector{Int}
)
    material = BLADE_MATERIAL
    isfile(mesh_file) || error("Mesh not found: $mesh_file")
    grid, constrained = load_comsol_grid(String(mesh_file), DIRICHLET_BND_IDS)

    ip = Lagrange{RefPrism, 2}()^3
    geo_ip = Lagrange{RefPrism, 2}()
    cv = CellValues(QuadratureRule{RefPrism}(4), ip, geo_ip)

    dh = DofHandler(grid)
    add!(dh, :u, ip)
    close!(dh)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, constrained, (x, t) -> zeros(3), [1, 2, 3]))
    close!(ch)
    update!(ch, 0.0)

    free = sort(setdiff(1:ndofs(dh), ch.prescribed_dofs))
    free_to_local = Dict(d => i for (i, d) in enumerate(free))
    n_free = length(free)
    print_mesh_info(out, mesh_file, length(grid.cells), length(grid.nodes), ndofs(dh),
        length(ch.prescribed_dofs), n_free)

    K_full = allocate_matrix(dh)
    M_full = allocate_matrix(dh)
    svk_assemble_KM!(K_full, M_full, dh, cv, material.λ, material.μ, material.ρ)
    K = K_full[free, free]
    M = M_full[free, free]
    C = cfg.rayleigh_α .* M .+ cfg.rayleigh_β .* K

    t_eig = @timed spectrum(K, M,
        StructureModalDampingEigensolver(cfg.neig, cfg.rayleigh_α, cfg.rayleigh_β);
        sorter! = (args...) -> nothing)
    eigenproblem = t_eig.value
    eigenvalues = eigenproblem.eigenvalues
    Y = eigenproblem.eigenmodes
    X = eigenproblem.left_eigenmodes
    print_mode_table(out, eigenvalues, master_indices)

    ROM = length(master_indices)
    master_modes = Y[:, 1, master_indices]
    left_eigenmodes = X[:, master_indices]
    master_eigenvalues = SVector{ROM, ComplexF64}(eigenvalues[master_indices])
    n_deriv = size(Y, 2) - 1
    master_modes_derivatives = zeros(ComplexF64, n_free, n_deriv, ROM)
    for (r, idx) in enumerate(master_indices), k in 1:n_deriv

        master_modes_derivatives[:, k, r] .= Y[:, k + 1, idx]
    end

    return (; material, grid, dh, ch, cv, free, free_to_local, n_free,
        K, M, C, eigenproblem, eigenvalues, Y, X, t_eig,
        master_indices = collect(master_indices), ROM,
        master_modes, left_eigenmodes, master_eigenvalues, master_modes_derivatives,
        mesh_file = String(mesh_file))
end

"""
    blade_nonlinear_terms(case, n_monomials) -> (quadratic, cubic)

The two SVK geometric-nonlinearity terms, sized for a multiindex set of `n_monomials`.

`max_unique_cols` is the width of the quadrature-point buffer the element-major replay
scatters into, so it has to be at least the number of distinct coefficient columns any one
factorisation reads — the monomial count is the bound both drivers use.
"""
function blade_nonlinear_terms(case, n_monomials::Int)
    quadratic = svk_nonlinearity(2,
        case.dh, case.cv, case.free_to_local, case.n_free,
        case.material.λ, case.material.μ)
    cubic = svk_nonlinearity(3,
        case.dh, case.cv, case.free_to_local, case.n_free,
        case.material.λ, case.material.μ)
    return quadratic, cubic
end

"""
    blade_load_shape(case, force) -> Vector{Float64}

The spatial load `fv = amplitude · M φ_{shape_mode}` on the free DOFs.

Both drivers use it: the Lorenz page multiplies it by `sum(r)` of the chaotic state, the
stochastic page hands it to `load_scale_channel`. Same shape, same amplitude — which is
what makes the two pages comparable at all.
"""
function blade_load_shape(case, force)
    return real(force.amplitude .* (case.M * case.Y[:, 1, 2 * force.shape_mode - 1]))
end
