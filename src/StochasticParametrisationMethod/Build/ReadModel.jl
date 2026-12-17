# =============================================================================
# Reading a reduced model: its part without loads as MORFE.jl's own W and R, its terms with loads as a table, and how it prints
# =============================================================================

# the package's number of each coordinate: its own order, or the order of MORFE.jl's spectral data
_coordinates(c::ProductParametrisation, ::Nothing) = collect(eachindex(c.lm))
function _coordinates(c::ProductParametrisation, spectral::SpectralData)
    free = collect(eachindex(c.lm))
    message = "the masters of this SpectralData are not those of the reduced model"
    length(spectral.master.eigenvalues) == length(free) || throw(ArgumentError(message))
    return map(spectral.master.eigenvalues) do λ
        i = argmin(abs.(c.lm[free] .- λ))
        abs(c.lm[free[i]] - λ) <= 1.0e-6 * abs(λ) || throw(ArgumentError(message))
        popat!(free, i)
    end
end

# MORFE.jl's containers for the part without loads: the monomials of the masters of degree 1 … p, and their row in `exponents`;
# `order[i]` is the package's number of coordinate i
function _without_loads(c::ProductParametrisation, order)
    d = length(c.lm)
    mset = Multiindices.all_multiindices_up_to(d, Int(c.truncation.master_order); min_degree = 1)
    at = Dict(Tuple(c.exponents[i, :]) => i for i in axes(c.exponents, 1))
    return mset, [at[Tuple(Int.(e[invperm(order)]))] for e in mset.exponents]
end

@doc raw"""
    reduced_dynamics(reduced) -> MORFE.ReducedDynamics
    reduced_dynamics(reduced, spectral) -> MORFE.ReducedDynamics

The masters' own equation of motion, without the loads, as MORFE.jl's `ReducedDynamics`: ``\dot z = R(z)``. MORFE.jl's functions read it.

```julia
R = reduced_dynamics(reduced)
MORFE.evaluate(R.poly, ComplexF64[0.1, 0.1])                         # dz/dt at z = (0.1, 0.1)
R.poly.coefficients, R.poly.multiindex_set.exponents                  # one column per monomial z^γ
```

The coordinates are those of a run, ``z = (z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)`` for ``m`` master pairs, ``z_j`` the one with
``\operatorname{Im}\lambda_j > 0``. With MORFE.jl's spectral data as second argument they come in MORFE.jl's order, that of its `master`:
`reduced_dynamics(reduced, spectral)` is the `R` that `parametrise(model, spectral, order)` returns in graph style, coefficient by
coefficient. The terms the loads add are in [`load_terms`](@ref).
"""
function reduced_dynamics(c::ProductParametrisation, spectral::Union{Nothing, SpectralData} = nothing)
    d = length(c.lm)
    order = _coordinates(c, spectral)
    mset, at = _without_loads(c, order)
    _, R = create_parametrisation_method_objects(mset, 1, 1, d, 0, ComplexF64)
    A = R.poly.coefficients
    for (k, e) in enumerate(mset.exponents)
        for v in 1:d
            A[v, k] = c.rows[1, d * (at[k] - 1) + order[v]]                   # monomial 1 of the plan is the constant: no load
        end
        sum(e) == 1 && (v = findfirst(==(1), e); A[v, k] += c.lm[order[v]])
    end
    return R
end

@doc raw"""
    parametrisation(reduced) -> MORFE.Parametrisation
    parametrisation(reduced, spectral) -> MORFE.Parametrisation

The structure's displacement as a function of the masters, without the loads, as MORFE.jl's `Parametrisation`: ``x = W(z)``, with
the velocity (and the higher derivatives of a model of higher order) beside it. It needs a build that kept these vectors, `fields = true`.

```julia
reduced = parametrise(model, spectral, 5, loads; joint_order = 3, fields = true)
W = parametrisation(reduced)
W.poly.coefficients[:, 1, :]                                          # displacement: one row per unknown, one column per monomial z^γ
```

The coordinates are those of [`reduced_dynamics`](@ref): in the order of a run, or with MORFE.jl's spectral data as second argument in MORFE.jl's
order. `parametrisation(reduced, spectral)` is the `W` that `parametrise(model, spectral, order)` returns in graph style.
"""
function parametrisation(c::ProductParametrisation, spectral::Union{Nothing, SpectralData} = nothing)
    c.fields === nothing && throw(ArgumentError(
        "this reduced model did not keep the vectors of its parametrisation; build it with parametrise(...; fields = true)"))
    d = length(c.lm)
    mset, at = _without_loads(c, _coordinates(c, spectral))
    slices = c.fields.W
    W, _ = create_parametrisation_method_objects(mset, length(slices), size(slices[1], 1), d, 0, ComplexF64)
    column = Dict(key => k for (k, key) in enumerate(c.fields.cols))
    for (k, g) in enumerate(at)
        q = get(column, (1, g), 0)
        q == 0 && continue                                              # no entry: the coefficient is zero
        for s in eachindex(slices)
            W.poly.coefficients[:, s, k] .= @view slices[s][:, q]
        end
    end
    return W
end

@doc raw"""
    load_terms(reduced) -> Vector{NamedTuple}

The terms that carry the loads, one row per term. MORFE.jl has no counterpart for them.

```julia
terms = load_terms(reduced)
terms[1]                                                              # (load = 1, drives = :master, number = 1, masters = (0, 0), …)
filter(t -> t.drives == :convolution && t.load == 1, terms)           # the convolutions load 1 drives
```

Each row is one term of one first-order equation, `dy/dt = rate * y + coefficient * z^masters * (the convolutions in with) * load + …`:
- `load`: the number of the load;
- `drives`, `number`: the equation it stands in, `:master` (the master coordinate `number`) or `:convolution` (the convolution `number`);
- `masters`: for a master, the exponents of the monomial ``z^\gamma`` in the term. For a convolution, the exponents of the monomial that multiplies the
  convolution where the slaves and the masters read it (the convolution's own equation has no ``z``);
- `with`: the numbers of the convolutions multiplied in the term (empty for a term of one load);
- `slave`: the number of the kept slave the convolution belongs to, in the order of the kept slaves (`0` for a master);
- `rate`: the eigenvalue of the master, or the rate of the convolution, ``\lambda_j - \lambda_\gamma``;
- `coefficient`: the term's coefficient; its size is `abs(coefficient)`.
"""
function load_terms(c::ProductParametrisation)
    slave = _slave_pairs(c)
    d = length(c.lm)
    row(load, drives, number, masters, with, slave, rate, coefficient) = (;
        load, drives, number, masters, with, slave, rate, coefficient)
    rest = ntuple(_ -> 0, d)
    T = typeof(row(1, :master, 1, Vector{Int}(), Int[], 0, 0.0im, 0.0im))
    terms = T[]
    for l in 1:length(c.drive)
        for v in 1:d
            iszero(c.gM[v, l]) || push!(terms, row(l, :master, v, collect(rest), Int[], 0, c.lm[v], c.gM[v, l]))
        end
        if l <= length(c.grows)                                         # the terms of a load that multiplies the state
            for (i, j, x) in zip(SparseArrays.findnz(c.grows[l])...)
                iszero(x) && continue
                v = mod1(j, d)
                push!(terms, row(l, :master, v, c.exponents[(j - v) ÷ d + 1, :], copy(c.mono_atoms[i]), 0, c.lm[v], x))
            end
        end
        for (i, a, x) in zip(SparseArrays.findnz(c.drive[l])...)
            iszero(x) && continue
            push!(terms, row(l, :convolution, a, collect(Int, c.atom_element[a][2:end]), copy(c.mono_atoms[i]),
                slave[c.atom_mode[a]], c.rates[a], x))
        end
    end
    return terms
end

# the number of the kept slave of each kernel mode: an oscillating pair has two modes, a real eigenvalue one
function _slave_pairs(c::ProductParametrisation)
    λs = get(c.truncation, :kernel_eigenvalues, nothing)
    λs === nothing && return [cld(j, 2) for j in 1:maximum(c.atom_mode; init = 0)]        # a build stored without them: pairs only
    return reduce(vcat, [fill(k, iszero(imag(λ)) ? 1 : 2) for (k, λ) in enumerate(λs)]; init = Int[])
end

function Base.show(io::IO, ::MIME"text/plain", c::ProductParametrisation)
    t = c.truncation
    m = length(c.lm) ÷ 2
    count_of(n, what) = string(n, " ", what, n == 1 ? "" : "s")
    print(io, "Reduced model (ProductParametrisation): ", count_of(m, "master pair"), ", ")
    haskey(t, :kernel_pairs) && print(io, count_of(t.kernel_pairs, "kept slave pair"), ", ")
    println(io, count_of(length(c.drive), "load"), ", ", count_of(c.p, "sensor"))
    println(io, "  masters: λ = ", join((string(round(c.lm[j]; sigdigits = 5)) for j in 1:m), ", "), " and their conjugates")
    if haskey(t, :kernel_rule) && t.kernel_pairs > 0
        how = startswith(t.kernel_rule, "default rule") ? "chosen by the package (the rule of `kept_slaves`)" : t.kernel_rule
        println(io, "  kept slaves: ", haskey(t, :kept_slaves) ? "positions $(t.kept_slaves) in the spectrum, " : "", how)
    end
    println(io, "  orders: master-only order p = ", t.master_order, " (", t.master_rule, "); order of the terms with a load q = ",
        t.joint_degree, " (", t.degree_rule, "), at most ", count_of(length(c.levels), "load"), " in one term")
    get(t, :outside_range, false) && println(io, "  OUTSIDE RANGE: the rule for the master order did not converge below its cap at the target ",
        "amplitude (range_indicator shows where a record leaves the range)")
    println(io, "  ", count_of(length(c.rates), "convolution"), ", ", count_of(c.counts.monomials, "product"), " of them, ",
        count_of(c.counts.factorisations, "factorisation"))
    print(io, "  to read it: reduced_dynamics(reduced), parametrisation(reduced)",
        c.fields === nothing ? " (needs fields = true in the build)" : "", ", load_terms(reduced)")
end
