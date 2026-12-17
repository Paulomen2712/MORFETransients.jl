# Pruning negligible products online: a bound per term of the product chart from a
# calibration of its factors, the terms below a tolerance of their own output row dropped, the plan's index tables rebuilt
# on what is left. The stored build is never mutated.

using ..StochasticParametrisationMethod: ProductParametrisation

@doc raw"""
    ProductBounds

The calibration of a product chart's factors: `atoms[a]` bounds ``|Y_a|``, `master[v]` bounds ``|z_v|``, `rates[l]` bounds
the letter rate ``|\dot X_\ell|``; `source` says where they come from (`:record` or `:design`). Built by
[`product_bounds`](@ref).
"""
struct ProductBounds
    atoms::Vector{Float64}
    master::Vector{Float64}
    rates::Vector{Float64}
    source::Symbol
end

@doc raw"""
    product_bounds(chart, h, X[, hits]; z0 = nothing) -> ProductBounds
    product_bounds(chart; level, master = nothing) -> ProductBounds

The bounds of a product chart's factors.

- **From a record** (first form): the chart is run once along the letter rates `X` (as [`integrate_product`](@ref));
  the bound of each atom is the largest ``|Y_a|`` over every sample the run forms (the step ends and the midpoints), of each
  master coordinate the largest ``|z_v|``, of each letter the largest ``|\dot X_\ell|``. The bounds hold on that record only:
  calibrate on the largest record the pruned chart will see.
- **From a design level** (second form): `level` bounds every letter rate (a number, or one per letter). A one-letter atom
  ``\dot Y_a = \mu_a Y_a + \sum_\ell D^\ell_a \dot X_\ell`` is bounded by ``\sum_\ell |D^\ell_a|\,\text{level}_\ell / |\operatorname{Re}\mu_a|``
  (its share times the level over its decay); an atom with more letters by the same rule with its drive's monomials at the
  products of their atoms' bounds (products multiply). `master` bounds ``|z_v|`` (a number or a vector); by default the
  master's linear response to the level, ``\sum_\ell |g^\ell_{M,v}|\,\text{level}_\ell / |\operatorname{Re}\lambda_v|``.
  These bounds are a priori (no run) and usually far above a record's maxima.
"""
function product_bounds(c::ProductParametrisation, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        z0 = nothing)
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    N = (size(xs, 1) - 1) ÷ 2
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, length(c.lm), N + 1)
    cache = ProductIntegrationCache(c)
    by = zeros(length(c.rates))
    bz = zeros(length(c.lm))
    function step!(k, z, p)
        @inbounds for Y in cache.Y, a in eachindex(by)

            by[a] = max(by[a], abs(Y[a]))
        end
        @inbounds for v in eachindex(bz)
            bz[v] = max(bz[v], abs(z[v]))
        end
        return nothing
    end
    bad = _pc_run!(obs, Z, c, cache, h, xs, hits, z0; onstep = step!)
    bad > 0 &&
        @warn "product_bounds: |z| exceeded 1e8 at step $bad of the calibration run; the bounds hold up to there"
    br = [maximum(abs, view(xs, :, l)) for l in axes(xs, 2)]
    return ProductBounds(by, bz, br, :record)
end

function product_bounds(c::ProductParametrisation; level, master = nothing)
    L = length(c.drive)
    lv = level isa Number ? fill(Float64(level), L) : Float64.(collect(level))
    length(lv) == L ||
        throw(DimensionMismatch("$(length(lv)) levels; the chart has $L letters"))
    na = length(c.rates)
    nm = length(c.mono_parent)
    by = zeros(na)
    bp = zeros(nm)
    bp[1] = 1.0
    for Lv in eachindex(c.levels)
        for a in c.levels[Lv]
            s = 0.0
            for l in 1:L
                D = c.drive[l]
                for q in nzrange(D, a)
                    s += abs(nonzeros(D)[q]) * bp[rowvals(D)[q]] * lv[l]
                end
            end
            by[a] = s / max(abs(real(c.rates[a])), eps())
        end
        for i in c.mono_levels[Lv]
            bp[i] = bp[c.mono_parent[i]] * by[c.mono_atom[i]]
        end
    end
    bz = if master === nothing
        [sum(abs(c.gM[v, l]) * lv[l] for l in 1:L; init = 0.0) /
         max(abs(real(c.lm[v])), eps()) for v in eachindex(c.lm)]
    elseif master isa Number
        fill(Float64(master), length(c.lm))
    else
        Float64.(collect(master))
    end
    return ProductBounds(by, bz, lv, :design)
end

# the bound of every plan monomial (product of its atoms' bounds, along the plan's chain) and of every master monomial
function _pp_monomial_bounds(c::ProductParametrisation, b::ProductBounds)
    nm = length(c.mono_parent)
    bp = zeros(nm)
    for i in 1:nm
        bp[i] = c.mono_parent[i] == 0 ? 1.0 : bp[c.mono_parent[i]] * b.atoms[c.mono_atom[i]]
    end
    bp[1] = 1.0
    nz = size(c.exponents, 1)
    bzm = zeros(nz)
    for i in 1:nz
        bzm[i] = prod(b.master[v]^c.exponents[i, v] for v in axes(c.exponents, 2); init = 1.0)
    end
    return bp, bzm
end

@doc raw"""
    prune(chart, bounds::ProductBounds; tol) -> (; chart, dropped, kept, row_dropped)

A chart of the same type that keeps the terms whose bound is at least `tol` times the largest bound **of the same output
row**, and the list of the terms it dropped. The stored chart is not changed.

A term is one coefficient of the plan: of the reduced dynamics (`rows`: monomial ``P``, master monomial ``z^\gamma``,
master row ``v``), of the sensors (`obs`, row = sensor ``s``), of a factor's drive (`drive`: monomial ``Q``, letter
``\ell``, row = atom ``a``), of the letters that multiply the state (`grows`, row ``v``) and of the acceleration sensors'
direct part (`feed`, row ``s``). Its bound is ``|\text{coefficient}| \times \prod |Y| \times \prod |z| \,(\times |\dot X_\ell|)``
from `bounds` ([`product_bounds`](@ref)). The rows: master row ``v`` (its scale includes the linear terms
``|\lambda_v|\,\bar z_v + \sum_\ell |g^\ell_{M,v}|\,\dot{\bar X}_\ell``, which are never pruned), sensor ``s``, atom ``a``
(its drive). Pruning per row keeps a small but only contribution to a row. After the terms are dropped, the monomials and
atoms no term reads any more are removed and the index tables rebuilt in the original order, so that with `tol = 0` the
run is bit-identical to the input chart's. With `master_monomials = true` (the default) the master
monomials ``z^\gamma`` that no kept term reads are removed too (kept: the constant, the parents of every kept one along the
evaluator's chain, and those the kept fields read); the run is unchanged (the same sums in the same order), and the evaluator
no longer forms the dropped monomials at every stage. `master_monomials = false` keeps every master monomial.

Returns the pruned chart (its `truncation` gains `pruning = (; tol, source, monomials, atoms, terms, max_dropped,
row_dropped, master_monomials)`, the counts before ⇒ after), `dropped` (one named tuple per dropped term: `kind`, `row`, `monomial` (the
input chart's index), `zmonomial`, `letter`, `coefficient`, `bound`), the number of `kept` terms, and `row_dropped`: per
kind and row, the sum of the dropped bounds over the row's scale (an a priori estimate of the relative change of that
row's right-hand side, valid while the trajectory stays inside the calibration's bounds).

# Example

The two masses (`test/core/test_core_pruning.jl` runs this and checks it):
```julia
using MORFETransients, LinearAlgebra, SparseArrays
using MORFETransients.OnlineIntegration: product_bounds, prune, product_range_ratios
K = [15.0 -5.0; -5.0 15.0]; M = Matrix(1.0I, 2, 2)
f3(u, v, w) = (y = zeros(ComplexF64, 2); y[1] = 55.0 * u[1] * v[1] * w[1]; y)
ops = SparseModelOperators(sparse(M), sparse(0.06M), sparse(K); force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
    load = [1.0, 0.0], sensors = reshape([1.0, 0.0], 2, 1))
Φ = eigen(Symmetric(K), Symmetric(M)).vectors
pc = parametrise(ops, spectral_pair(ops, Φ[:, 1]), [spectral_pair(ops, Φ[:, 2])]; master_order = 3, joint_order = 3, max_load_letters = 2)
h = 2π / sqrt(10) / 200; X = [0.3 * sin(1.1 * (j - 1) * h / 2) for j in 1:4001]
b = product_bounds(pc, h, X)                    # calibrate on the largest record the pruned chart will see
P = prune(pc, b; tol = 1e-4)
P.chart.truncation.pruning.monomials            # (before, after)
y = integrate_product(P.chart, h, X).obs  # the pruned run
R = product_range_ratios(pc, h, X; sensors = [1]); R.master.ratio[end], R.letter_sensor.time
```
"""
function prune(c::ProductParametrisation, b::ProductBounds; tol::Real, master_monomials::Bool = true)
    tol >= 0 || throw(ArgumentError("tol must be ≥ 0"))
    na = length(c.rates)
    nm = length(c.mono_parent)
    nz = size(c.exponents, 1)
    d = length(c.lm)
    np = c.p
    L = length(c.drive)
    length(b.atoms) == na && length(b.master) == d && length(b.rates) == L ||
        throw(DimensionMismatch("the bounds were not made for this chart"))
    bp, bzm = _pp_monomial_bounds(c, b)
    dropped = NamedTuple[]
    # pass 1: the bound of every term and the scale (largest bound) of every row
    scale_m = [abs(c.lm[v]) * b.master[v] +
               sum(abs(c.gM[v, l]) * b.rates[l] for l in 1:L; init = 0.0) for v in 1:d]
    scale_s = zeros(np)
    scale_a = zeros(na)
    tb(A, col, q, extra) = abs(nonzeros(A)[q]) * bp[rowvals(A)[q]] * extra
    for col in axes(c.rows, 2)
        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        for q in nzrange(c.rows, col)
            scale_m[v] = max(scale_m[v], tb(c.rows, col, q, bzm[i]))
        end
    end
    for l in 1:L, col in axes(c.grows[l], 2)

        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        for q in nzrange(c.grows[l], col)
            scale_m[v] = max(scale_m[v], tb(c.grows[l], col, q, bzm[i] * b.rates[l]))
        end
    end
    for col in axes(c.obs, 2)
        i = (col - 1) ÷ np + 1
        s = col - (i - 1) * np
        for q in nzrange(c.obs, col)
            scale_s[s] = max(scale_s[s], tb(c.obs, col, q, bzm[i]))
        end
    end
    for l in eachindex(c.feed), col in axes(c.feed[l], 2)

        i = (col - 1) ÷ np + 1
        s = col - (i - 1) * np
        for q in nzrange(c.feed[l], col)
            scale_s[s] = max(scale_s[s], tb(c.feed[l], col, q, bzm[i] * b.rates[l]))
        end
    end
    if !isempty(c.feed0)
        for l in axes(c.feed0, 2), s in 1:np

            scale_s[s] = max(scale_s[s], abs(c.feed0[s, l]) * b.rates[l])
        end
    end
    for l in 1:L, a in 1:na, q in nzrange(c.drive[l], a)
        scale_a[a] = max(scale_a[a], tb(c.drive[l], a, q, b.rates[l]))
    end
    # pass 2: keep or drop each term (keep[A][q] over the nonzeros of A)
    rd = Dict{Tuple{Symbol, Int}, Float64}()
    function keepmask(A, kind, rowof, extraof, scaleof)
        k = trues(nnz(A))
        for col in axes(A, 2)
            row, i, l = rowof(col)
            ex = extraof(i, l)
            sc = scaleof(row)
            for q in nzrange(A, col)
                bd = tb(A, col, q, ex)
                if bd < tol * sc
                    k[q] = false
                    push!(dropped,
                        (; kind, row, monomial = rowvals(A)[q], zmonomial = i,
                            letter = l, coefficient = nonzeros(A)[q], bound = bd))
                    rd[(kind, row)] = get(rd, (kind, row), 0.0) + (sc > 0 ? bd / sc : 0.0)
                end
            end
        end
        return k
    end
    kr = keepmask(
        c.rows, :master, col -> (i = (col - 1) ÷ d + 1; (col - (i - 1) * d, i, 0)),
        (i, l) -> bzm[i], v -> scale_m[v])
    kg = [keepmask(c.grows[l], :master,
              col -> (i = (col - 1) ÷ d + 1; (col - (i - 1) * d, i, l)),
              (i, ll) -> bzm[i] * b.rates[l], v -> scale_m[v]) for l in 1:L]
    ko = keepmask(
        c.obs, :sensor, col -> (i = (col - 1) ÷ np + 1; (col - (i - 1) * np, i, 0)),
        (i, l) -> bzm[i], s -> scale_s[s])
    kf = [keepmask(c.feed[l], :sensor,
              col -> (i = (col - 1) ÷ np + 1; (col - (i - 1) * np, i, l)),
              (i, ll) -> bzm[i] * b.rates[l], s -> scale_s[s]) for l in eachindex(c.feed)]
    kd = [keepmask(
              c.drive[l], :atom, a -> (a, 0, l), (i, ll) -> b.rates[l], a -> scale_a[a])
          for l in 1:L]
    # pass 3: the monomials and atoms the kept terms read, closed under parents and under the drives of the atoms used
    usedm = falses(nm)
    useda = falses(na)
    usedm[1] = true
    markA(A, k) =
        for col in axes(A, 2), q in nzrange(A, col)

            k[q] && (usedm[rowvals(A)[q]] = true)
        end
    markA(c.rows, kr)
    markA(c.obs, ko)
    for l in 1:L
        markA(c.grows[l], kg[l])
    end
    for l in eachindex(c.feed)
        markA(c.feed[l], kf[l])
    end
    changed = true
    while changed
        changed = false
        for i in nm:-1:2                           # parents and atoms of used monomials (a parent has a smaller index)
            usedm[i] || continue
            pa = c.mono_parent[i]
            at = c.mono_atom[i]
            usedm[pa] || (usedm[pa] = true; changed = true)
            useda[at] || (useda[at] = true; changed = true)
        end
        for l in 1:L, a in 1:na

            useda[a] || continue
            D = c.drive[l]
            for q in nzrange(D, a)
                m = rowvals(D)[q]
                kd[l][q] && !usedm[m] && (usedm[m] = true; changed = true)
            end
        end
    end
    # pass 4: the new tables (original order kept)
    mnew = cumsum(usedm)
    anew = cumsum(useda)
    nm2 = mnew[end]
    na2 = isempty(anew) ? 0 : anew[end]   # (no factors: the load projected)
    mkeep = findall(usedm)
    akeep = findall(useda)
    function subA(A, k, nrows_new, colmap)        # rows = monomials renumbered; colmap(col) -> new col or 0
        I_ = Int[]
        J_ = Int[]
        V_ = ComplexF64[]
        ncol = 0
        for col in axes(A, 2)
            nc = colmap(col)
            nc == 0 && continue
            ncol = max(ncol, nc)
            for q in nzrange(A, col)
                k[q] || continue
                push!(I_, mnew[rowvals(A)[q]])
                push!(J_, nc)
                push!(V_, nonzeros(A)[q])
            end
        end
        return I_, J_, V_
    end
    remap(A, k, ncols, colmap) = (
        t = subA(A, k, nm2, colmap); sparse(t[1], t[2], t[3], nm2, ncols))
    # the master monomials a kept term reads, closed under the chain z^γ = z^{parent} z_var, the constant always;
    # the kept fields' too (the residual reads them). master_monomials = false keeps them all (the behaviour before)
    usedz = trues(nz)
    if master_monomials
        usedz = falses(nz)
        usedz[1] = true
        markz(A, k, w) =
            for col in axes(A, 2)
                any(q -> k[q], nzrange(A, col)) && (usedz[(col - 1) ÷ w + 1] = true)
            end
        markz(c.rows, kr, d)
        markz(c.obs, ko, np)
        for l in 1:L
            markz(c.grows[l], kg[l], d)
        end
        for l in eachindex(c.feed)
            markz(c.feed[l], kf[l], np)
        end
        if c.fields !== nothing
            for (P, g) in c.fields.cols
                usedm[P] && (usedz[g] = true)
            end
        end
        for i in nz:-1:1                                   # a parent has a smaller index
            usedz[i] && c.zmono_parent[i] > 0 && (usedz[c.zmono_parent[i]] = true)
        end
    end
    znew = cumsum(usedz)
    zkeep = findall(usedz)
    nz2 = znew[end]
    zcol(col, w) = (
        i = (col - 1) ÷ w + 1; usedz[i] ? (znew[i] - 1) * w + (col - (i - 1) * w) : 0)
    rows2 = remap(c.rows, kr, nz2 * d, col -> zcol(col, d))
    obs2 = remap(c.obs, ko, nz2 * np, col -> zcol(col, np))
    grows2 = [remap(c.grows[l], kg[l], nz2 * d, col -> zcol(col, d)) for l in 1:L]
    feed2 = [remap(c.feed[l], kf[l], nz2 * np, col -> zcol(col, np))
             for l in eachindex(c.feed)]
    exponents2 = c.exponents[zkeep, :]
    zparent2 = [c.zmono_parent[i] == 0 ? 0 : znew[c.zmono_parent[i]] for i in zkeep]
    zvar2 = c.zmono_var[zkeep]
    drive2 = [remap(c.drive[l], kd[l], na2, a -> useda[a] ? anew[a] : 0) for l in 1:L]
    mparent2 = [c.mono_parent[i] == 0 ? 0 : mnew[c.mono_parent[i]] for i in mkeep]
    matom2 = [c.mono_atom[i] == 0 ? 0 : (useda[c.mono_atom[i]] ? anew[c.mono_atom[i]] : 0)
              for i in mkeep]
    mletters2 = c.mono_letters[mkeep]
    mlevels2 = [findall(==(Lv), mletters2) for Lv in eachindex(c.mono_levels)]
    matoms2 = [[anew[a] for a in c.mono_atoms[i]] for i in mkeep]
    alet2 = c.atom_letters[akeep]
    levels2 = [[anew[a] for a in lv if useda[a]] for lv in c.levels]
    fields2 = if c.fields === nothing
        nothing
    else
        sel = [j for (j, (P, g)) in enumerate(c.fields.cols) if usedm[P]]
        (; cols = [(mnew[c.fields.cols[j][1]], znew[c.fields.cols[j][2]]) for j in sel],
            W = [Wk[:, sel] for Wk in c.fields.W])
    end
    nterms(A) = sum(nnz, A; init = 0)
    t_before = nnz(c.rows) + nnz(c.obs) + nterms(c.grows) + nterms(c.feed) + nterms(c.drive)
    t_after = nnz(rows2) + nnz(obs2) + nterms(grows2) + nterms(feed2) + nterms(drive2)
    maxd = isempty(dropped) ? 0.0 : maximum(x -> x.bound, dropped)
    pruning = (; tol = Float64(tol), source = b.source, monomials = (nm, nm2),
        atoms = (na, na2), terms = (t_before, t_after),
        max_dropped = maxd, row_dropped = rd, master_monomials = (nz, nz2))
    c2 = ProductParametrisation(copy(c.lm), copy(c.gM), c.rates[akeep], alet2,
        c.atom_element[akeep], c.atom_mode[akeep], levels2, drive2,
        matoms2, mparent2, matom2, mletters2, mlevels2, exponents2, zparent2, zvar2, rows2, obs2,
        grows2, copy(c.feed0), feed2, c.p, c.counts, c.log,
        fields2, merge(c.truncation, (; pruning)))
    return (; chart = c2, dropped, kept = t_after, row_dropped = rd)
end

function prune(c::ProductParametrisation; tol::Real, bounds::ProductBounds, master_monomials::Bool = true)
    prune(c, bounds; tol, master_monomials)
end

@doc raw"""
    pruning_curve(chart, bounds, h, X[, hits]; tols = [0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2], reference = nothing,
                  sensor = 1, window = :, timing = true, repeats = 3)
        -> Vector of (; tol, monomials, atoms, terms, max_dropped, error, seconds, blowup)

Per tolerance, [`prune`](@ref) the chart with `bounds` and run it on the record `(h, X[, hits])`: the plan monomials,
atoms and terms kept, the largest dropped bound, and the whole-record relative L2 error of sensor `sensor` against
`reference` (a vector on the step ends, or `nothing` for no error; `window` selects the samples compared) and the online
time of a whole run (`timing`: one untimed run, then the median of `repeats`, `GC.gc()` before each; the caller states
whether the machine was alone). The calibration of `bounds` and the record here may differ: that is the test.
"""
function pruning_curve(c::ProductParametrisation, b::ProductBounds, h::Real,
        X::AbstractVecOrMat{<:Real}, hits::Union{Nothing, ImpactTrain} = nothing;
        tols = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2], reference = nothing, sensor::Integer = 1, window = Colon(),
        timing::Bool = true, repeats::Integer = 3)
    out = NamedTuple[]
    for tol in tols
        P = prune(c, b; tol)
        pc = P.chart
        info = pc.truncation.pruning
        R = integrate_product(pc, h, X, hits)
        err = if reference === nothing
            NaN
        else
            y = R.obs[sensor, 1:length(reference)]
            all(isfinite, y) ?
            norm(view(y, window) .- view(reference, window)) /
            norm(view(reference, window)) : Inf
        end
        sec = NaN
        if timing
            cache = ProductIntegrationCache(pc)
            N = (size(X, 1) - 1) ÷ 2
            obs = zeros(pc.p, N + 1)
            Z = zeros(ComplexF64, length(pc.lm), N + 1)
            _pc_run!(obs, Z, pc, cache, h, X, hits, nothing)
            ts = Float64[]
            for _ in 1:repeats
                GC.gc()
                push!(ts, @elapsed _pc_run!(obs, Z, pc, cache, h, X, hits, nothing))
            end
            sort!(ts)
            sec = ts[cld(length(ts), 2)]
        end
        push!(out,
            (; tol = Float64(tol), monomials = info.monomials[2],
                atoms = info.atoms[2], terms = info.terms[2],
                max_dropped = info.max_dropped, error = err, seconds = sec, blowup = R.blowup))
    end
    return out
end
