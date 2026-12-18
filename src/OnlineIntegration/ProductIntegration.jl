# The online evaluator of a product-form chart (`StochasticParametrisationMethod.ProductParametrisation`): the master and the
# atoms are the state; the monomials, the master rows and the sensor rows are algebraic in the atoms.

using ..StochasticParametrisationMethod: ProductParametrisation

"""
    ProductIntegrationCache(chart)

Every buffer of `OnlineIntegration.integrate_product!` (internal): three samples of the atoms (at ``t_k``, ``t_k + h/2``, ``t_{k+1}``),
of the monomials and of the atoms' forcings, the master rows there, the master's RK4 stages and the step weights per
distinct `h`. A run allocates once, here. The cache keeps its chart's atom rates: a run with a chart of other rates (a
pruned chart, say) refuses it, since the step weights are per atom.
"""
struct ProductIntegrationCache
    Y::NTuple{3, Vector{ComplexF64}}
    p::NTuple{3, Vector{ComplexF64}}
    f::NTuple{3, Vector{ComplexF64}}
    R::NTuple{3, Vector{ComplexF64}}
    z::Vector{ComplexF64}
    stage::Vector{ComplexF64}
    k::NTuple{4, Vector{ComplexF64}}
    zm::Vector{ComplexF64}
    y::Vector{Float64}
    ya::Matrix{ComplexF64}            # a hit's flow: the atoms and the monomials as polynomials in the impulse
    pa::Matrix{ComplexF64}
    weights::Dict{Float64, NTuple{4, Matrix{ComplexF64}}}
    G::NTuple{3, Matrix{ComplexF64}}  # the master rows of the letter channels at the three samples (2·master monomials × L)
    sl::Vector{Int}                   # the letters whose load multiplies the state (non-empty letter rows)
    pj::Vector{ComplexF64}            # a hit's monomials at one flow time
    rcols::Vector{Int}                # the master rows' non-empty columns (after pruning most are empty)
    rates::Vector{ComplexF64}         # the chart's atom rates, which the step weights are of
end

# a cache is used only with the chart it was made for. The atom rates alone do not say it (a
# pruned chart, or one of another master order, keeps the rates and changes the monomials and the master rows), so the sizes
# and the master rows' columns are compared too.
function _pc_check_cache(cache, c::ProductParametrisation)
    nz = size(c.exponents, 1)
    ok = cache.rates == c.rates && length(cache.p[1]) == length(c.mono_parent) && length(cache.zm) == nz &&
         length(cache.R[1]) == length(c.lm) * nz && size(cache.G[1], 2) == length(c.drive) && length(cache.y) == c.p &&
         cache.rcols == [col for col in axes(c.rows, 2) if !isempty(nzrange(c.rows, col))]
    ok || throw(ArgumentError(
        "the cache was built for another chart (its atom rates, monomials or master rows differ): build " *
        "ProductIntegrationCache(chart) for this one"))
    return nothing
end

function _pc_state_letters(c::ProductParametrisation)
    [l for l in eachindex(c.grows) if nnz(c.grows[l]) > 0]
end

function ProductIntegrationCache(c::ProductParametrisation)
    na = length(c.rates)
    nm = length(c.mono_parent)
    nz = size(c.exponents, 1)
    q = length(c.levels)
    d = length(c.lm)
    s3(f) = (f(), f(), f())
    return ProductIntegrationCache(
        s3(() -> zeros(ComplexF64, na)), s3(() -> zeros(ComplexF64, nm)),
        s3(() -> zeros(ComplexF64, na)),
        s3(() -> zeros(ComplexF64, d * nz)), zeros(ComplexF64, d), zeros(ComplexF64, d),
        (zeros(ComplexF64, d), zeros(ComplexF64, d),
            zeros(ComplexF64, d), zeros(ComplexF64, d)), zeros(ComplexF64, nz),
        zeros(c.p), zeros(ComplexF64, q + 1, na), zeros(ComplexF64, q + 1, nm),
        Dict{Float64, NTuple{4, Matrix{ComplexF64}}}(),
        s3(() -> zeros(ComplexF64, d * nz, length(c.drive))), _pc_state_letters(c), zeros(ComplexF64, nm),
        [col for col in axes(c.rows, 2) if !isempty(nzrange(c.rows, col))], copy(c.rates))
end

# (E, Eh) as 1 × na and (w, v) as 3 × na, per distinct h
function _pc_weights!(cache::ProductIntegrationCache, c::ProductParametrisation, h::Real)
    got = get(cache.weights, Float64(h), nothing)
    got === nothing || return got
    na = length(c.rates)
    E = zeros(ComplexF64, 2, na)
    w = zeros(ComplexF64, 3, na)
    v = zeros(ComplexF64, 3, na)
    for a in 1:na
        e, eh, ww, vv = convolution_step_weights(c.rates[a], h)
        E[1, a] = e
        E[2, a] = eh
        for i in 1:3
            w[i, a] = ww[i]
            v[i, a] = vv[i]
        end
    end
    cache.weights[Float64(h)] = (E, w, v, zeros(ComplexF64, 0, 0))
    return cache.weights[Float64(h)]
end

# the forcing of atom a at the monomials p: its drive per letter times that letter's rate at sample j (xs: samples × letters)
@inline function _pc_force(c::ProductParametrisation, a::Int, p, xs, j::Int)
    tot = zero(ComplexF64)
    @inbounds for l in eachindex(c.drive)
        D = c.drive[l]
        acc = zero(ComplexF64)
        for q in nzrange(D, a)
            acc += nonzeros(D)[q] * p[rowvals(D)[q]]
        end
        tot += acc * xs[j, l]
    end
    return tot
end

@inline function _pc_monomials!(p, c::ProductParametrisation, Y, L::Int)
    @inbounds for i in c.mono_levels[L]
        p[i] = p[c.mono_parent[i]] * Y[c.mono_atom[i]]
    end
    return p
end

# the same on the non-empty columns only (the others stay zero in R: every R buffer starts at zero and a full refresh writes
# zeros there); the online loop's version
function _pc_rows!(R, c::ProductParametrisation, p, cols::Vector{Int})
    A = c.rows
    @inbounds for col in cols
        acc = zero(ComplexF64)
        for q in nzrange(A, col)
            acc += nonzeros(A)[q] * p[rowvals(A)[q]]
        end
        R[col] = acc
    end
    return R
end

function _pc_rows!(R, c::ProductParametrisation, p)
    A = c.rows
    @inbounds for col in axes(A, 2)
        acc = zero(ComplexF64)
        for q in nzrange(A, col)
            acc += nonzeros(A)[q] * p[rowvals(A)[q]]
        end
        R[col] = acc
    end
    return R
end

@inline function _pc_zmonomials!(zm, c::ProductParametrisation, z)
    @inbounds for i in eachindex(zm)
        pa = c.zmono_parent[i]
        zm[i] = pa == 0 ? one(ComplexF64) : zm[pa] * z[c.zmono_var[i]]
    end
    return zm
end

function _pc_field!(out, c::ProductParametrisation, z, R, xs, j::Int, zm)
    _pc_zmonomials!(zm, c, z)
    d = length(c.lm)
    @inbounds for v in 1:d
        out[v] = c.lm[v] * z[v]
    end
    @inbounds for l in axes(c.gM, 2), v in 1:d

        out[v] += c.gM[v, l] * xs[j, l]
    end
    @inbounds for i in eachindex(zm), v in 1:d

        out[v] += zm[i] * R[d * (i - 1) + v]
    end
    return out
end

# the same, the master rows read on their non-empty columns only (same order of summation per row: i ascending)
function _pc_field!(out, c::ProductParametrisation, z, R, xs, j::Int, zm, cols::Vector{Int})
    _pc_zmonomials!(zm, c, z)
    d = length(c.lm)
    @inbounds for v in 1:d
        out[v] = c.lm[v] * z[v]
    end
    @inbounds for l in axes(c.gM, 2), v in 1:d

        out[v] += c.gM[v, l] * xs[j, l]
    end
    @inbounds for col in cols
        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        out[v] += zm[i] * R[col]
    end
    return out
end

# with letters that multiply the state: + Σ_ℓ Γ_ℓ(z, t) ẋ_ℓ beyond g_M (G: the letter rows at this sample, sl: those letters)
function _pc_field!(out, c::ProductParametrisation, z, R, G, sl, xs, j::Int, zm)
    _pc_field!(out, c, z, R, xs, j, zm)
    d = length(c.lm)
    @inbounds for l in sl
        x = xs[j, l]
        iszero(x) && continue
        for v in 1:d
            a = zero(ComplexF64)
            for i in eachindex(zm)
                a += zm[i] * G[d * (i - 1) + v, l]
            end
            out[v] += a * x
        end
    end
    return out
end

# the letter rows Γ_ℓ at the monomials p (column per letter)
function _pc_grows!(G, c::ProductParametrisation, p, sl)
    @inbounds for l in sl
        A = c.grows[l]
        for col in axes(A, 2)
            acc = zero(ComplexF64)
            for q in nzrange(A, col)
                acc += nonzeros(A)[q] * p[rowvals(A)[q]]
            end
            G[col, l] = acc
        end
    end
    return G
end

function _pc_observe!(y, c::ProductParametrisation, z, p, zm)
    _pc_zmonomials!(zm, c, z)
    fill!(y, 0.0)
    A = c.obs
    np = c.p
    @inbounds for col in axes(A, 2)
        acc = zero(ComplexF64)
        for q in nzrange(A, col)
            acc += nonzeros(A)[q] * p[rowvals(A)[q]]
        end
        i = (col - 1) ÷ np + 1
        s = col - (i - 1) * np
        y[s] += real(zm[i] * acc)
    end
    return y
end

# Acceleration sensors: the letters' direct part S_aᵀM⁻¹(g⁰ + G¹u + G¹ᵛv)ẋ_ℓ at the output time, after
# _pc_observe! (which leaves the master monomials zm current); nothing for a chart without acceleration sensors.
function _pc_direct!(y, c::ProductParametrisation, p, zm, xs, j::Int)
    isempty(c.feed0) && return y
    np = c.p
    @inbounds for l in axes(c.feed0, 2)
        x = xs[j, l]
        iszero(x) && continue
        for s in 1:np
            y[s] += real(c.feed0[s, l]) * x
        end
        A = c.feed[l]
        for col in axes(A, 2)
            acc = zero(ComplexF64)
            for q in nzrange(A, col)
                acc += nonzeros(A)[q] * p[rowvals(A)[q]]
            end
            i = (col - 1) ÷ np + 1
            s = col - (i - 1) * np
            y[s] += real(zm[i] * acc) * x
        end
    end
    return y
end

@doc raw"""
    impact_jump!(z, Y, chart, impulse, cache; letter = 1, hit_substeps = nothing, hit_step = 0.05, hit_substeps_max = 1 << 14)
    impact_jump!(z, Y, chart, impulses::AbstractVector, cache; hit_substeps = nothing, hit_step = 0.05, hit_substeps_max = 1 << 14)

The chart's exact jump under the impulse ``\Delta\,\delta`` on the letter `letter` (the Marcus reading): the master by its
direct load, ``z^+ = z^- + g^\ell_M\Delta``, and the atoms by the flow of that letter's dB field ``dY/ds = D^\ell(Y)`` over
``s \in [0, \Delta]``. With one impulse ``\Delta_\ell`` per letter (simultaneous hits), the jump is the flow of the summed
field ``\sum_\ell \Delta_\ell D^\ell`` over ``s \in [0, 1]`` and ``z^+ = z^- + \sum_\ell g^\ell_M\Delta_\ell`` — not the
hits one after another, which differ by the fields' commutator once an atom carries two letters.
The field is triangular in the letter count (an atom's drive reads atoms with fewer letters), so the flow is a finite
polynomial: level by level, ``Y_a(s) = Y_a^- + \int_0^s D_a(Y(\sigma))\,d\sigma`` with every atom and monomial held as a
polynomial in ``s`` of degree at most its letter count.
When a letter multiplies the master, the master's part of the flow is RK4 on `hit_substeps` sub-steps (`nothing`: from the size
of the linear part, `ceil(rate / hit_step)` clamped to `8 … hit_substeps_max`, with `hit_step = 0.05`, `hit_substeps_max = 1 << 14`).

# Arguments
- `z`: the master state ``(z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)``, a complex vector of length ``2m`` (the chart's
  `lm`), changed in place;
- `Y`: the atoms (the convolutions), a complex vector of length `length(chart.rates)`, in the chart's order of atoms, changed in
  place;
- `chart`: the chart (a `ProductParametrisation`); `impulse` (or one impulse per letter); `cache`: a
  [`ProductIntegrationCache`](@ref) of this chart.
Wrong lengths of `z` or `Y` are a `DimensionMismatch`.

```julia
MORFETransients.impact_jump!(z, Y, reduced, 0.5, MORFETransients.ProductIntegrationCache(reduced))   # a hit of size 0.5 on letter 1
```
"""
function impact_jump!(z, Y, c::ProductParametrisation, impulse::Real,
        cache::ProductIntegrationCache; letter::Integer = 1,
        hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    1 <= letter <= length(c.drive) ||
        throw(ArgumentError("letter $letter: the chart has $(length(c.drive)) letters"))
    w = zeros(length(c.drive))
    w[letter] = impulse
    return impact_jump!(z, Y, c, w, cache; hit_substeps, hit_step, hit_substeps_max)
end

function impact_jump!(z, Y, c::ProductParametrisation,
        impulses::AbstractVector{<:Real}, cache::ProductIntegrationCache;
        hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    _pc_check_cache(cache, c)
    _product_hit_jump!(z, Y, c, impulses, cache; substeps = hit_substeps, hit_step,
        hit_substeps_max)
end

# the jump with the Marcus flow's sub-steps given (internal: the default rule reads the size of the linear part)
function _product_hit_jump!(z, Y, c::ProductParametrisation,
        impulses::AbstractVector{<:Real}, cache::ProductIntegrationCache;
        substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    length(impulses) == length(c.drive) ||
        throw(DimensionMismatch("$(length(impulses)) impulses; the chart has $(length(c.drive)) letters"))
    # the loops below read Y and z under @inbounds
    length(z) == length(c.lm) ||
        throw(DimensionMismatch("z has $(length(z)) entries; the chart's master (z, z̄) has $(length(c.lm))"))
    length(Y) == length(c.rates) ||
        throw(DimensionMismatch("Y has $(length(Y)) entries; the chart has $(length(c.rates)) atoms (convolutions)"))
    sl = [l for l in cache.sl if !iszero(impulses[l])]
    if isempty(sl)
        for l in eachindex(c.drive)
            for v in eachindex(c.lm)
                z[v] += c.gM[v, l] * impulses[l]
            end
        end
    end
    ya = cache.ya
    pa = cache.pa
    q = size(ya, 1) - 1
    fill!(view(pa, :, 1), zero(ComplexF64))
    pa[1, 1] = 1
    @inbounds for L in eachindex(c.levels)
        for a in c.levels[L]
            fill!(view(ya, :, a), zero(ComplexF64))
            ya[1, a] = Y[a]
            for l in eachindex(c.drive)
                w = impulses[l]
                iszero(w) && continue
                D = c.drive[l]
                for qq in nzrange(D, a)
                    d = w * nonzeros(D)[qq]
                    m = rowvals(D)[qq]
                    for k in 1:q
                        ya[k + 1, a] += d * pa[k, m] / k
                    end
                end
            end
        end
        for i in c.mono_levels[L]
            pp = c.mono_parent[i]
            at = c.mono_atom[i]
            for k in 0:q
                acc = zero(ComplexF64)
                for j in 0:k
                    acc += pa[j + 1, pp] * ya[k - j + 1, at]
                end
                pa[k + 1, i] = acc
            end
        end
    end
    isempty(sl) || _pc_master_flow!(z, c, impulses, sl, cache, substeps; hit_step, hit_substeps_max)
    @inbounds for a in eachindex(Y)                                     # the flow at s = 1 (the weights carry the impulses)
        acc = zero(ComplexF64)
        for k in 0:q
            acc += ya[k + 1, a]
        end
        Y[a] = acc
    end
    return z, Y
end

# the master's part of a hit's flow when a letter multiplies the state: dz/ds = Σ_ℓ Δ_ℓ Γ_ℓ(z, Y(s)), s ∈ [0, 1], with the
# atoms' flow Y(s) the polynomial in `cache.pa` (monomials); RK4 on `substeps` sub-steps (by default from the size of the
# linear part, |Δ ∂Γ/∂z| h ≤ 0.05, at least 8)
function _pc_master_flow!(
        z, c::ProductParametrisation, w, sl, cache::ProductIntegrationCache, substeps;
        hit_step::Real = 0.05, hit_substeps_max::Integer = 1 << 14)
    pa = cache.pa
    q = size(pa, 1) - 1
    pj = cache.pj
    G = cache.G[1]
    zm = cache.zm
    nz = length(zm)
    function mono_at!(s)
        @inbounds for m in eachindex(pj)
            acc = zero(ComplexF64)
            sk = one(Float64)
            for k in 0:q
                acc += pa[k + 1, m] * sk
                sk *= s
            end
            pj[m] = acc
        end
        return pj
    end
    deg = zeros(Int, nz)
    for i in 1:nz
        pa_ = c.zmono_parent[i]
        deg[i] = pa_ == 0 ? 0 : deg[pa_] + 1
    end
    function field(zz, s)
        _pc_grows!(G, c, mono_at!(s), sl)
        _pc_zmonomials!(zm, c, zz)
        d = length(c.lm)
        f = zeros(ComplexF64, d)
        for l in eachindex(c.drive), v in 1:d

            f[v] += c.gM[v, l] * w[l]
        end
        for l in sl, i in 1:nz, v in 1:d
            f[v] += w[l] * zm[i] * G[d * (i - 1) + v, l]
        end
        return f
    end
    ns = if substeps === nothing
        _pc_grows!(G, c, mono_at!(0.0), sl)
        rate = 0.0
        for l in sl, i in 1:nz

            deg[i] == 1 && (rate += abs(w[l]) *
                     sum(abs, view(G, (length(c.lm) * (i - 1) + 1):(length(c.lm) * i), l)))
        end
        clamp(ceil(Int, rate / hit_step), 8, hit_substeps_max)
    else
        Int(substeps)
    end
    hs = 1.0 / ns
    zz = ComplexF64.(z[eachindex(c.lm)])
    for k in 0:(ns - 1)
        s = k * hs
        k1 = field(zz, s)
        k2 = field(zz .+ hs / 2 .* k1, s + hs / 2)
        k3 = field(zz .+ hs / 2 .* k2, s + hs / 2)
        k4 = field(zz .+ hs .* k3, s + hs)
        zz .+= hs / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
    end
    for v in eachindex(c.lm)
        z[v] = zz[v]
    end
    return z
end

# the samples at a boundary from the atoms Y: the monomials, the atoms' forcings at sample j of the letters' rates, the
# master rows
function _pc_refresh!(p, f, R, c::ProductParametrisation, Y, xs, j::Int)
    for L in eachindex(c.levels)
        _pc_monomials!(p, c, Y, L)
    end
    for a in eachindex(f)
        f[a] = _pc_force(c, a, p, xs, j)
    end
    _pc_rows!(R, c, p)
    return p
end
function _pc_refresh!(p, f, R, G, sl, c::ProductParametrisation, Y, xs, j::Int)
    _pc_refresh!(p, f, R, c, Y, xs, j)
    _pc_grows!(G, c, p, sl)
    return p
end

@doc raw"""
    integrate_product!(obs, Z, chart, cache, h, X[, hits::ImpactTrain]; z0 = nothing, blowup = 1e8, hit_substeps = nothing,
                       hit_step = 0.05, hit_substeps_max = 1 << 14) -> Int

The product chart's online run from rest over `N = (size(X, 1) − 1) ÷ 2` steps of `h`: `X[j, ℓ]` is letter ``\ell``'s rate at
``t = (j − 1)h/2`` (three samples per step; a vector for one letter), `obs[:, k + 1]` the sensors at ``t_k`` and
`Z[:, k + 1]` the master. Per
step, level by level in the letter count, the atoms' drives at ``t_k + h/2`` and ``t_{k+1}`` (the one at ``t_k`` is the
previous step's) and each atom by the exact exponential of its rate (`convolution_step_weights`), then the level's
monomials; then the master rows at the three samples and one RK4 step of ``z`` — the scheme of
the retired modal kernel chart's. With a [`ImpactTrain`](@ref) the chart jumps exactly at each hit's step boundary along
the hit's letter ([`impact_jump!`](@ref); hits at one step are one jump, the flow of their summed field), the samples
there are formed again from the state after the jump, and
`obs`, `Z` hold the right limits. Returns `-1`, or the step at which ``|z|`` left
`blowup` (``10^8``, a stop no finite run reaches; no derivation stored: an option). `hit_substeps`, `hit_step`,
`hit_substeps_max`: the RK4 sub-steps of a hit's master flow ([`impact_jump!`](@ref)).

```julia
stop = MORFETransients.OnlineIntegration.integrate_product!(obs, Z, reduced, MORFETransients.ProductIntegrationCache(reduced), h, load)
```
"""
integrate_product!(obs::AbstractMatrix{<:Real}, Z::AbstractMatrix,
    c::ProductParametrisation, cache::ProductIntegrationCache, h::Real,
    X::AbstractVecOrMat{<:Real}; z0 = nothing, blowup::Real = 1.0e8,
    hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
    hit_substeps_max::Integer = 1 << 14) = _pc_run!(
    obs, Z, c, cache, h, X, nothing, z0; blowup, hit_substeps, hit_step, hit_substeps_max)
function integrate_product!(obs::AbstractMatrix{<:Real}, Z::AbstractMatrix,
        c::ProductParametrisation, cache::ProductIntegrationCache, h::Real,
        X::AbstractVecOrMat{<:Real}, hits::ImpactTrain; z0 = nothing, blowup::Real = 1.0e8,
        hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    _pc_run!(obs, Z, c, cache, h, X, hits, z0; blowup, hit_substeps, hit_step, hit_substeps_max)
end

# the hits at step k (from index `next`) as one jump: their impulses summed per letter, one flow of the summed field
function _pc_hits_at!(z, Y, c::ProductParametrisation, hits::ImpactTrain, next::Int,
        k::Int, cache::ProductIntegrationCache, jw; onjump = nothing,
        hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    fill!(jw, 0.0)
    while next <= length(hits.steps) && hits.steps[next] == k
        jw[hits.letters[next]] += hits.impulses[next]
        next += 1
    end
    if any(!iszero, jw)
        onjump === nothing || onjump(k, :before, z, Y)                 # the invariance residual's jump gap; nothing else reads it
        impact_jump!(z, Y, c, jw, cache; hit_substeps, hit_step, hit_substeps_max)
        onjump === nothing || onjump(k, :after, z, Y)
    end
    return next
end

# z0: one entry per master coordinate of the chart, laid out as `c.lm` ([λ…; conj λ…]): the second half the
# conjugate of the first (to 1e-8), the state whose observations are real. A short z0 used to leave the previous run's
# entries in the cache.
function _pc_check_z0(c::ProductParametrisation, z0)
    z0 === nothing && return nothing
    d = length(c.lm)
    length(z0) == d ||
        throw(DimensionMismatch("z0 has $(length(z0)) entries; the chart has $d master coordinates (z, z̄)"))
    if d > 0 && iseven(d)
        m = d ÷ 2
        tol = 1e-12 * max(1.0, maximum(abs, z0))
        all(i -> isapprox(z0[m + i], conj(z0[i]); rtol = 1e-8, atol = tol), 1:m) || throw(ArgumentError(
            "z0 must hold (z, z̄), its second half the conjugate of its first; got $(z0)"))
    end
    return nothing
end

# `onstep(k, z, p)` (if given) sees the master and the monomials at t_k after each step's state is final (right limits at hits)
function _pc_run!(obs, Z, c::ProductParametrisation, cache::ProductIntegrationCache,
        h::Real, X, hits, z0; onstep = nothing, onjump = nothing,
        blowup::Real = 1.0e8, hit_substeps::Union{Nothing, Integer} = nothing,
        hit_step::Real = 0.05, hit_substeps_max::Integer = 1 << 14)
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    _pc_check_cache(cache, c)
    size(xs, 2) == length(c.drive) ||
        throw(DimensionMismatch("X has $(size(xs, 2)) letters, the chart $(length(c.drive))"))
    isodd(size(xs, 1)) || throw(ArgumentError(
        "X needs 2N + 1 rows (the letters' rates at t_k and t_k + h/2, k = 0 … N); got $(size(xs, 1))"))
    h > 0 || throw(ArgumentError("h must be positive; got $h"))
    N = (size(xs, 1) - 1) ÷ 2
    size(obs, 1) == c.p && size(obs, 2) >= N + 1 && size(Z, 2) >= N + 1 ||
        throw(DimensionMismatch("obs must be $(c.p) × ≥ $(N + 1) and Z 2 × ≥ $(N + 1)"))
    if hits !== nothing
        all(l -> 1 <= l <= length(c.drive), hits.letters) ||
            throw(ArgumentError("a hit on a letter the chart does not have"))
        all(<=(N), hits.steps) ||
            throw(ArgumentError("a hit after the record's last step $N"))
    end
    E, w, v, _ = _pc_weights!(cache, c, h)
    Y0, Ym, Y1 = cache.Y
    p0, pm, p1 = cache.p
    f0, fm, f1 = cache.f
    R0, Rm, R1 = cache.R
    sl = cache.sl
    st = !isempty(sl)
    G0, Gm, G1 = cache.G
    rc = cache.rcols
    zm = cache.zm
    z = cache.z
    zt = cache.stage
    k1, k2, k3, k4 = cache.k
    foreach(A -> fill!(A, zero(ComplexF64)), (Y0, p0))
    p0[1] = 1
    pm[1] = 1
    p1[1] = 1
    nlev = length(c.levels)
    _pc_check_z0(c, z0)
    z0 === nothing ? fill!(z, zero(ComplexF64)) : copyto!(z, z0)
    next = 1
    jw = zeros(length(c.drive))                                         # the impulses of the hits at one step, per letter
    hits === nothing || (next = _pc_hits_at!(z, Y0, c, hits, next, 0, cache, jw; onjump,
        hit_substeps, hit_step, hit_substeps_max))
    st ? _pc_refresh!(p0, f0, R0, G0, sl, c, Y0, xs, 1) :
    _pc_refresh!(p0, f0, R0, c, Y0, xs, 1)
    @views Z[:, 1] .= z
    @views obs[:, 1] .= _pc_direct!(_pc_observe!(cache.y, c, z, p0, zm), c, p0, zm, xs, 1)
    onstep === nothing || onstep(0, z, p0)
    bad = -1
    for k in 1:N
        for L in 1:nlev
            @inbounds for a in c.levels[L]
                fm[a] = _pc_force(c, a, pm, xs, 2k)
                f1[a] = _pc_force(c, a, p1, xs, 2k + 1)
                y0 = Y0[a]
                Ym[a] = E[2, a] * y0 + v[1, a] * f0[a] + v[2, a] * fm[a] + v[3, a] * f1[a]
                Y1[a] = E[1, a] * y0 + w[1, a] * f0[a] + w[2, a] * fm[a] + w[3, a] * f1[a]
            end
            _pc_monomials!(pm, c, Ym, L)
            _pc_monomials!(p1, c, Y1, L)
        end
        _pc_rows!(Rm, c, pm, rc)
        _pc_rows!(R1, c, p1, rc)
        if st
            _pc_grows!(Gm, c, pm, sl)
            _pc_grows!(G1, c, p1, sl)
            _pc_field!(k1, c, z, R0, G0, sl, xs, 2k - 1, zm)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h / 2 * k1[i]
            end
            _pc_field!(k2, c, zt, Rm, Gm, sl, xs, 2k, zm)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h / 2 * k2[i]
            end
            _pc_field!(k3, c, zt, Rm, Gm, sl, xs, 2k, zm)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h * k3[i]
            end
            _pc_field!(k4, c, zt, R1, G1, sl, xs, 2k + 1, zm)
        else
            _pc_field!(k1, c, z, R0, xs, 2k - 1, zm, rc)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h / 2 * k1[i]
            end
            _pc_field!(k2, c, zt, Rm, xs, 2k, zm, rc)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h / 2 * k2[i]
            end
            _pc_field!(k3, c, zt, Rm, xs, 2k, zm, rc)
            @inbounds for i in eachindex(z)
                zt[i] = z[i] + h * k3[i]
            end
            _pc_field!(k4, c, zt, R1, xs, 2k + 1, zm, rc)
        end
        @inbounds for i in eachindex(z)
            z[i] += h / 6 * (k1[i] + 2k2[i] + 2k3[i] + k4[i])
        end
        Y0, Y1 = Y1, Y0
        p0, p1 = p1, p0
        f0, f1 = f1, f0
        R0, R1 = R1, R0      # t_{k+1} becomes the left end
        G0, G1 = G1, G0
        if hits !== nothing && next <= length(hits.steps) && hits.steps[next] == k
            next = _pc_hits_at!(z, Y0, c, hits, next, k, cache, jw; onjump,
                hit_substeps, hit_step, hit_substeps_max)
            st ? _pc_refresh!(p0, f0, R0, G0, sl, c, Y0, xs, 2k + 1) :
            _pc_refresh!(p0, f0, R0, c, Y0, xs, 2k + 1)
        end
        @inbounds for i in eachindex(z)
            Z[i, k + 1] = z[i]
        end
        @views obs[:, k + 1] .= _pc_direct!(
            _pc_observe!(cache.y, c, z, p0, zm), c, p0, zm, xs, 2k + 1)
        onstep === nothing || onstep(k, z, p0)
        maximum(abs, z) < blowup || (bad = k; break)
    end
    return bad
end

"""
    integrate_product(chart, h, X[, hits::ImpactTrain]; z0 = nothing, inside = nothing, blowup = 1e8, hit_substeps = nothing,
                      hit_step = 0.05, hit_substeps_max = 1 << 14) -> (; obs, Z, blowup)

Runs the reduced model under a load history and returns what the sensors read.

```julia
h, steps = 0.01, 2000
load = reshape([0.1 * sin(0.9 * k * h / 2) for k in 0:(2 * steps)], :, 1)    # at the ends and the middle of every step
x = integrate_product(reduced, h, load).obs                                  # one row per sensor, one column per time
```

# Arguments
- `chart`: the reduced model, from [`parametrise`](@ref MORFE.ParametrisationMethod.parametrise);
- `h`: the time step;
- `X`: the load histories, one column per load, `2N + 1` samples for `N` steps: the ends and the middle of every step;
- `hits`: impacts shorter than a step, as an [`ImpactTrain`](@ref).

Returns `obs` (the sensors), `Z` (the masters) and `blowup` (`-1`, or the step at which the run left its range).

# Extended help

The online integration of the reduced model (Section 5.4 of the thesis) along the letter rates `X` on the step `h`, with the
hits of `hits` if given.

`OnlineIntegration.integrate_product!` (internal) on fresh outputs and a fresh [`ProductIntegrationCache`](@ref); `obs` is `p × (N + 1)`.
With `inside` (one `Bool` per factor) the flagged factors carry the master inside the convolution
([`integrate_product_inside`](@ref), a probe); without it (the default) or with every flag off the evaluator is the unchanged
one (bit-identical). `hit_substeps`, `hit_step`, `hit_substeps_max`: the RK4 sub-steps of a hit's master flow
([`impact_jump!`](@ref)); the `inside` probe does not read them.

# Keyword arguments
- `z0 = nothing`: the master's start (`nothing`: rest);
- `inside = nothing`: the probe's flags, one per factor (off by default);
- `blowup = 1e8`: the master amplitude that stops a run (a stop no finite run reaches; no derivation stored: an option);
- `hit_substeps = nothing`, `hit_step = 0.05`, `hit_substeps_max = 1 << 14`: the sub-steps of a hit's master flow, as
  [`impact_jump!`](@ref) reads them.
"""
function integrate_product(c::ProductParametrisation, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        z0 = nothing, inside::Union{Nothing, AbstractVector{Bool}} = nothing, blowup::Real = 1.0e8,
        hit_substeps::Union{Nothing, Integer} = nothing, hit_step::Real = 0.05,
        hit_substeps_max::Integer = 1 << 14)
    (inside === nothing || !any(inside)) ||
        return integrate_product_inside(c, h, X, hits; inside, z0, blowup)   # the probe of the master inside the convolution
    N = (size(X, 1) - 1) ÷ 2
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, length(c.lm), N + 1)
    bad = _pc_run!(obs, Z, c, ProductIntegrationCache(c), h, X, hits, z0; blowup,
        hit_substeps, hit_step, hit_substeps_max)
    return (; obs, Z, blowup = bad)
end

@doc raw"""
    range_indicator(chart, h, X[, hits::ImpactTrain]; threshold = 0.31, z0 = nothing)
        -> (; indicator, step, time, sensor_peak, obs, blowup)

The chart's running range indicator along a record, and where it first reaches `threshold`. At every step ``t_k``, for each
master monomial ``z^\gamma`` of the reduced dynamics, the running maximum ``m_\gamma(t_k) = \max_{t \le t_k} |\sum_{P} f_{\gamma,P}
P(t)|`` over the monomials ``P`` of atoms with two letters or more (the part of the master's equation the words carry beyond one
letter), and the running maximum ``\bar z(t_k) = \max_{t \le t_k} |z_1(t)|``; the indicator is
```math
I(t_k) = \max_\gamma \frac{m_\gamma(t_k)\,\bar z(t_k)^{|\gamma|}}{|\lambda_{\rm m}|\,\bar z(t_k)},
```
the size of that part against the linear term (built from running maxima, so it follows the record's largest excursion so far;
it need not grow monotonically, since numerator and denominator are maxima taken apart). Past ``I \approx 0.31`` the parametrisation's series is not seen
to hold (on the towers' records the charts leave the full model there). Returns the indicator at every step, the first step at
which it reaches `threshold` (`nothing` if it never does), that step's time, the running peak of the first sensor there (the
amplitude at which the chart leaves its range; the whole record's peak when it never does), the sensors, and the blowup step of
[`integrate_product`](@ref) (whose run this is, unchanged).
"""
function range_indicator(c::ProductParametrisation, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        threshold::Real = 0.31, z0 = nothing)
    N = (size(X, 1) - 1) ÷ 2
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, length(c.lm), N + 1)
    nz = length(c.zmono_parent)
    d = length(c.lm)
    mm = d ÷ 2
    deg = zeros(Int, nz)
    for i in 1:nz
        pa = c.zmono_parent[i]
        deg[i] = pa == 0 ? 0 : deg[pa] + 1
    end
    A = c.rows
    λ = minimum(abs, view(c.lm, 1:mm))
    mγ = zeros(nz)
    zbar = Ref(0.0)
    ind = fill(NaN, N + 1)
    function step!(k, z, p)
        @inbounds for i in 1:nz
            for v in 1:mm
                acc = zero(ComplexF64)
                for q in nzrange(A, d * (i - 1) + v)
                    m = rowvals(A)[q]
                    c.mono_letters[m] >= 2 && (acc += nonzeros(A)[q] * p[m])
                end
                mγ[i] = max(mγ[i], abs(acc))
            end
        end
        zbar[] = max(zbar[], maximum(abs, view(z, 1:mm)))
        ind[k + 1] = zbar[] > 0 ?
                     maximum((mγ[i] * zbar[]^deg[i] / (λ * zbar[]) for i in 1:nz); init = 0.0) :
                     0.0
        return nothing
    end
    bad = _pc_run!(obs, Z, c, ProductIntegrationCache(c), h, X, hits, z0; onstep = step!)
    k = findfirst(x -> isfinite(x) && x >= threshold, ind)
    upto = k === nothing ? (bad > 0 ? bad + 1 : N + 1) : k
    peak = maximum(abs, view(obs, 1, 1:upto))
    return (; indicator = ind, step = k === nothing ? nothing : k - 1,
        time = k === nothing ? nothing : (k - 1) * h,
        sensor_peak = peak, obs, blowup = bad)
end
