# =============================================================================
# A MORFE.jl model with loads: MORFE.jl's own call, parametrise(model, spectral, order), with the loads as a fourth argument
# =============================================================================

@doc raw"""
    parametrise(model::NthOrderModel, spectral::SpectralData, order, loads; joint_order = nothing, max_load_letters = 2,
                sensors = nothing, sensor_kinds = nothing, kept_slaves = nothing, options = ProductOptions(), fields = false)
        -> ProductParametrisation

Builds the reduced model of a MORFE.jl model under loads. It is MORFE.jl's `parametrise(model, spectral, order)` with the loads as one
more argument: the model, its matrix order ``(K, C, M)``, its sign and the modes are MORFE.jl's, unchanged.

```julia
using MORFE, MORFETransients, LinearAlgebra
K = [2.0 -1.0; -1.0 2.0]; C = [0.06 -0.04; -0.04 0.06]; M = Matrix(1.0I, 2, 2)
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false)
model = NthOrderModel((K, C, M), (cubic,))
spectral = SpectralData(model, spectrum(model); master = master_by_sorting(2))
reduced = parametrise(model, spectral, 5, [Load([1.0, 0.0])]; joint_order = 3)
x = integrate_product(reduced, t -> t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0, (0.0, 20.0); dt = 0.01).obs
```

# Arguments
- `model`: a MORFE.jl `NthOrderModel` of any order in time, without an external system (the loads are given here instead);
- `spectral`: MORFE.jl's `SpectralData`; its masters must be complex pairs, both members chosen;
- `order`: the highest degree in the masters alone, MORFE.jl's expansion order;
- `loads`: a vector of [`Load`](@ref)s; `Load[]` gives the parametrisation without loads.

# Keyword arguments
- `joint_order`: the highest degree of a term with a load, the degree in the masters plus the number of loads in it (`nothing`: the
  package's rule, which times the model on this machine);
- `max_load_letters`: the most loads multiplied in one term;
- `sensors`: a matrix with one column per sensor, the weights of the unknowns it reads. Left out, every unknown is read, up to 100
  unknowns; a larger model needs it;
- `sensor_kinds`: what each sensor reads, `:displacement` (the default), `:velocity` or `:acceleration`;
- `kept_slaves`: the slaves that follow the loads through convolutions. `nothing`: the package's rule ([`kept_slaves`](@ref))
  chooses among the modes of `spectral` that are not masters. Or a vector of positions in the spectrum, as for `master` (either member of a pair
  names it), or a vector of [`SpectralPair`](@ref)s;
- `options`, `fields`: as for the form on operators, `parametrise(ops, master, kernel; ...)`.

# Returns
A [`ProductParametrisation`](@ref), to be run with [`integrate_product`](@ref MORFETransients.OnlineIntegration.integrate_product).

# Extended help

The call makes the operators ([`NthOrderModelOperators`](@ref)) and the pairs, then runs the build of the operator form, unchanged.

*The modes.* The right modes are MORFE.jl's, with MORFE.jl's scale, so the master coordinates are MORFE.jl's. Each master is checked against the
model: the residual ``\|L(\lambda)\varphi\| / \sum_k |\lambda|^k \|B_k\varphi\|`` must be below `1e-6`. Left modes are needed only when a
matrix is not symmetric; MORFE.jl's are then used if they pass the same check, and [`left_mode`](@ref) computes them from
``(\lambda, \varphi)`` otherwise.

*The order of the master coordinates.* With ``m`` master pairs, ``z = (z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)``, where ``z_j`` belongs
to the member with ``\operatorname{Im}\lambda > 0``. In MORFE.jl the coordinates follow `master`, and either member may come first. To read the
result in MORFE.jl's order, give the spectral data again: [`reduced_dynamics`](@ref)`(reduced, spectral)`.

*The other modes.* `SpectralData` keeps only the eigenvalues of the modes that are not masters, unless it is built with `keep_outer_modes = true`.
The package then computes each mode from its eigenvalue, one sparse factorisation per mode. A repeated eigenvalue does not
determine its modes: the call stops and asks for `keep_outer_modes = true`. Infinite eigenvalues (a singular leading matrix) are skipped.
"""
function parametrise(model::NthOrderModel, spectral::SpectralData, order::Integer, loads::AbstractVector{Load};
        joint_order = nothing, max_load_letters::Integer = 2, sensors = nothing, sensor_kinds = nothing,
        kept_slaves = nothing, options::ProductOptions = ProductOptions(), fields::Bool = false)
    n = size(model.linear_terms[1], 1)
    model.external_system === nothing || throw(ArgumentError(
        "the model has an external system; give a model without one, and its loads as the fourth argument, a vector of Loads"))
    for (l, L) in enumerate(loads)
        length(L.g0) == n || throw(DimensionMismatch(
            "load $l has $(length(L.g0)) entries, the model has $n unknowns; a Load needs one entry per unknown"))
    end
    if sensors === nothing
        n <= 100 || throw(ArgumentError(
            "the model has $n unknowns: say what to read with sensors = S, a matrix with $n rows and one column per sensor " *
            "(above 100 unknowns they are not all read by default)"))
        sensors = Matrix(1.0I, n, n)
    end
    ops = NthOrderModelOperators(model; load = isempty(loads) ? zeros(n, 0) : Vector{Load}(loads), sensors, sensor_kinds)
    symmetric = _operators_symmetric(ops)
    masters = _front_masters(ops, spectral; symmetric)
    isempty(loads) && return parametrise(ops, masters, SpectralPair[]; master_order = order, joint_order = 1,
        max_load_letters = 0, options, fields)
    common = (; master_order = order, joint_order, max_load_letters, options, fields)
    kept_slaves isa AbstractVector{SpectralPair} && return parametrise(ops, masters, kept_slaves; common...)
    if kept_slaves !== nothing
        positions = kept_slaves isa Integer ? [Int(kept_slaves)] : collect(Int, kept_slaves)
        return parametrise(ops, masters, _front_slaves(ops, spectral, positions; symmetric).pairs; common...)
    end
    found = _front_slaves(ops, spectral, nothing; symmetric)
    if isempty(found.pairs)
        # every mode of the model is a master: there is no slave to keep, and nothing to warn about
        length(spectral.master.eigenvalues) < n * model_order(ops) &&
            @warn "parametrise: the spectrum holds no mode besides the masters, so the loads act on the masters only; compute more modes, " *
                  "e.g. spectrum(model; solver = ArpackEigensolver(20)), and choose the same masters"
        return parametrise(ops, masters, SpectralPair[]; common...)
    end
    reduced = parametrise(ops, masters; candidates = found.pairs, common...)
    # the rule's choice, also as positions in the user's spectrum
    chosen = found.positions[reduced.truncation.kernel_index]
    return _with_truncation(reduced, merge(reduced.truncation, (; kept_slaves = chosen)))
end

function _with_truncation(c::ProductParametrisation, truncation::NamedTuple)
    return ProductParametrisation(
        (getfield(c, f) for f in fieldnames(ProductParametrisation)[1:(end - 1)])..., truncation)
end

# the relative residual of a right mode, ‖L(λ)φ‖ / Σ_k |λ|^k ‖B_kφ‖, and of a left mode (transposed)
function _front_residual(ops, λ, x; left::Bool = false)
    product = left ? linear_tmul : linear_mul
    terms = [λ^k .* product(ops, k, x) for k in 0:model_order(ops)]
    return norm(sum(terms)) / max(sum(norm, terms), floatmin(Float64))
end

# the left mode a SpectralPair needs: none for symmetric matrices, MORFE.jl's where it is one, the package's otherwise
function _front_left(ops, λ, φ, x; symmetric::Bool, tol::Real = 1.0e-9)
    symmetric && return nothing
    if x !== nothing && _usable_mode(x)
        ψ = conj.(x)                                                    # MORFE.jl: xᴴL(λ) = 0; here ψᵀL(λ) = 0
        _front_residual(ops, λ, ψ; left = true) <= tol && return ψ
    end
    return left_mode(ops, λ, φ)
end

# the masters of MORFE.jl's SpectralData: the members with Im λ > 0, in the data's order
function _front_masters(ops, spectral::SpectralData; symmetric::Bool)
    spectral.master_linear_dynamics isa Diagonal || throw(ArgumentError(
        "the masters must be given by eigenvectors (a diagonal master block); this SpectralData holds a triangular one"))
    λs = spectral.master.eigenvalues
    pairs = SpectralPair[]
    for (i, λ) in enumerate(λs)
        abs(imag(λ)) > 1.0e-12 * abs(λ) || throw(ArgumentError(
            "the master eigenvalue $λ is real; the masters must be complex pairs"))
        any(μ -> abs(μ - conj(λ)) <= 1.0e-6 * abs(λ), λs) || throw(ArgumentError(
            "the master eigenvalue $λ is there without its conjugate; choose both members of the pair as masters"))
        imag(λ) > 0 || continue
        φ = spectral.master.right_physical[:, i]
        _usable_mode(φ) || (φ = _right_mode(ops, λ))
        r = _front_residual(ops, λ, φ)
        r <= 1.0e-6 || throw(ArgumentError(
            "the master mode of λ = $λ is not a mode of this model (relative residual $(round(r; sigdigits = 2))); was the " *
            "SpectralData computed from the same model?"))
        x = spectral.master.left_physical
        push!(pairs, SpectralPair(λ, φ, _front_left(ops, λ, φ, x === nothing ? nothing : x[:, i]; symmetric)))
    end
    return pairs
end

# the slaves of MORFE.jl's SpectralData as pairs, and their positions in the spectrum: all of them, or those the user names
function _front_slaves(ops, spectral::SpectralData, positions; symmetric::Bool)
    outer = spectral.outer
    λs = outer.eigenvalues
    wanted = if positions === nothing
        [i for i in eachindex(λs) if isfinite(λs[i])]
    else
        map(positions) do p
            i = findfirst(==(p), outer.indices)
            i === nothing && throw(ArgumentError(
                p in spectral.master.indices ? "kept_slaves: position $p of the spectrum is a master" :
                "kept_slaves: the spectrum has no position $p (it has $(length(λs) + length(spectral.master.eigenvalues)))"))
            i
        end
    end
    pairs = SpectralPair[]
    found = Int[]
    for i in wanted
        λ = λs[i]
        # a pair is taken once, from the member with Im λ > 0; a user may name either member
        if imag(λ) < 0 && abs(imag(λ)) > 1.0e-12 * abs(λ)
            positions === nothing && continue
            j = argmin([isfinite(μ) ? abs(μ - conj(λ)) : Inf for μ in λs])
            abs(λs[j] - conj(λ)) <= 1.0e-6 * abs(λ) && (i = j)
        end
        i in found && continue
        push!(found, i)
        push!(pairs, _front_slave(ops, outer, i; symmetric))
    end
    return (; pairs, positions = outer.indices[found])
end

function _front_slave(ops, outer, i; symmetric::Bool)
    λ = outer.eigenvalues[i]
    conjugate = imag(λ) < 0 && abs(imag(λ)) > 1.0e-12 * abs(λ)         # its partner is not in the spectrum
    φ = outer.right_physical === nothing ? nothing : outer.right_physical[:, i]
    x = outer.left_physical === nothing ? nothing : outer.left_physical[:, i]
    if φ === nothing || !_usable_mode(φ)
        count(μ -> abs(μ - λ) <= 1.0e-8 * abs(λ), outer.eigenvalues) == 1 || throw(ArgumentError(
            "the eigenvalue $λ is repeated, so it does not determine its modes: build the SpectralData with keep_outer_modes = true"))
        φ = _right_mode(ops, λ)
    end
    conjugate && ((λ, φ, x) = (conj(λ), conj.(φ), x === nothing ? nothing : conj.(x)))
    return SpectralPair(λ, φ, _front_left(ops, λ, φ, x; symmetric))
end

@doc raw"""
    sensors(assembled; at, direction) -> Matrix
    Load(assembled; at, direction, G1 = nothing, ...) -> Load

A sensor and a load named by a place of the mesh, for a model assembled by MORFEFerrite.jl. They are available after `using MORFEFerrite, Ferrite`.

```julia
using MORFE, MORFEFerrite, Ferrite, MORFETransients
beam = MORFEFerrite.StructuralSVK.mechanical_model("beam.msh"; material, damping, dirichlet = "Dirichlet")
hammer = Load(beam; at = 289, direction = :y)                         # a unit force at node 289
gust = Load(beam; at = "Neumann", direction = [0.0, 1.0, 0.0])        # a unit force spread evenly over a named surface
tip = sensors(beam; at = 289, direction = :y)                         # the displacement of node 289
both = hcat(tip, sensors(beam; at = (250.0, 5.0, 12.0), direction = :y))    # two sensors, the second at a point
```

# Keyword arguments
- `at`: a node of the mesh by its number; several nodes (a vector or a set of numbers); a facet set or a node set by its name; or a point by its
  three coordinates (a tuple, or a vector of `Float64`), anywhere in the structure;
- `direction`: `1`, `2`, `3` or `:x`, `:y`, `:z`, or a vector with three entries, used at length one.

The resultant of the force is one, so the load's history is a force: on several nodes it is shared equally, on a surface it is spread
evenly. A sensor with the same `at` reads the mean displacement there. The other keywords of [`Load`](@ref) (`G1`, …) may be added to a load.
For a pressure, normal to the surface, pass MORFEFerrite.jl's vector: `Load(StructuralSVK.surface_pressure_vector(beam, pressure))`.

The assembled model itself goes to [`parametrise`](@ref) in place of the `NthOrderModel`: `parametrise(beam, spectral, order, loads; ...)`, with
`spectral` from MORFEFerrite.jl's `build_model`.
"""
function sensors end
