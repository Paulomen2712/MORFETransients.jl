# The product chart under piecewise-constant letter rates: the factors in closed form on each interval, the master stepped
# (for letters that multiply the state too, and for several master pairs).
#
# On an interval where every letter's rate is constant, each factor solves dY/dτ = μ Y + Σ_ℓ x_ℓ D_ℓ(Y), a linear ODE whose
# forcing is a polynomial in lower factors; triangular in the letter count, so every factor is a finite sum c τ^m e^{ντ}
# ("quasi-exponential terms"), exact. The master is then stepped by RK4 with the factors (and the master rows they give)
# evaluated exactly at the stage times; the steps are split at the switches, so no sample straddles one.

const _CFTerms = Dict{Tuple{ComplexF64, Int}, ComplexF64}
const _CF_RK = 1.0e-10
_cf_key(ν) = complex(round(real(ν) / _CF_RK) * _CF_RK, round(imag(ν) / _CF_RK) * _CF_RK)

function _cf_mul(A::_CFTerms, B::_CFTerms)
    C = _CFTerms()
    for ((ν1, m1), c1) in A, ((ν2, m2), c2) in B

        k = (_cf_key(ν1 + ν2), m1 + m2)
        C[k] = get(C, k, zero(ComplexF64)) + c1 * c2
    end
    return C
end

function _cf_axpy!(C::_CFTerms, a, A::_CFTerms)
    for (k, c) in A
        C[k] = get(C, k, zero(ComplexF64)) + a * c
    end
    return C
end

# dY/dτ = μ Y + f(τ), Y(0) = y0, f a sum of quasi-exponential terms: the exact solution as such a sum
function _cf_solve(μ, f::_CFTerms, y0)
    Y = _CFTerms()
    h0 = y0
    for ((ν, m), c) in f
        if abs(ν - μ) < 1.0e-8 * max(1.0, abs(μ))                     # resonant term: τ^(m+1) e^{μτ} / (m+1)
            k = (_cf_key(μ), m + 1)
            Y[k] = get(Y, k, zero(ComplexF64)) + c / (m + 1)
        else
            a = zeros(ComplexF64, m + 1)
            a[m + 1] = c / (ν - μ)
            for i in m:-1:1
                a[i] = -i * a[i + 1] / (ν - μ)
            end
            for i in 0:m
                k = (ν, i)
                Y[k] = get(Y, k, zero(ComplexF64)) + a[i + 1]
            end
            h0 -= a[1]
        end
    end
    k = (_cf_key(μ), 0)
    Y[k] = get(Y, k, zero(ComplexF64)) + h0
    return Y
end

# every factor over one interval of constant rates x, from the factors Y0 at its start, as compiled (ν, m, c) lists
function _cf_interval(c::ProductParametrisation, Y0, x)
    na = length(c.rates)
    nm = length(c.mono_parent)
    TY = Vector{_CFTerms}(undef, na)
    TP = Vector{_CFTerms}(undef, nm)
    TP[1] = _CFTerms((0.0im, 0) => 1.0 + 0im)
    for L in eachindex(c.levels)
        for a in c.levels[L]
            f = _CFTerms()
            for l in eachindex(c.drive)
                iszero(x[l]) && continue
                D = c.drive[l]
                for q in nzrange(D, a)
                    _cf_axpy!(f, nonzeros(D)[q] * x[l], TP[rowvals(D)[q]])
                end
            end
            TY[a] = _cf_solve(c.rates[a], f, Y0[a])
        end
        L < length(c.levels) || continue                                 # the top level's products are formed from values
        for i in c.mono_levels[L]
            TP[i] = _cf_mul(TP[c.mono_parent[i]], TY[c.mono_atom[i]])
        end
    end
    return [[(k[1], k[2], v) for (k, v) in TY[a]] for a in 1:na]
end

function _cf_factors!(Yv, F, τ)
    @inbounds for a in eachindex(Yv)
        acc = zero(ComplexF64)
        for (ν, m, cc) in F[a]
            acc += cc * τ^m * exp(ν * τ)
        end
        Yv[a] = acc
    end
    return Yv
end

@doc raw"""
    integrate_product_piecewise(chart, h, segments, t_end; z0 = nothing) -> (; t, obs, Z)

The product chart under **piecewise-constant** letter rates: `segments = [(t₀, x₀), (t₁, x₁), …]` with ``t_0 = 0`` and
increasing switch times, the rate vector ``x_k`` (one entry per letter) held on ``[t_k, t_{k+1})``, the last up to `t_end`.
On each interval every factor is exact (a finite sum of terms ``c\,\tau^m e^{\nu\tau}``, triangular in the letter count) and
the master is stepped by RK4 with steps of at most `h`, split at the switches; with letters that multiply the state the master
field carries ``\Gamma_\ell(z, Y)\,x_\ell`` as in [`integrate_product`](@ref). Fourth order in `h` where the stepped
evaluator, whose boundary samples straddle a switch, is first order. Returns the grid times `t`, the sensors `obs`
(`p × length(t)`) and the master `Z` (`2m × length(t)`).
"""
function integrate_product_piecewise(c::ProductParametrisation, h::Real,
        segments::AbstractVector, t_end::Real; z0 = nothing)
    isempty(segments) && throw(ArgumentError("no segments"))
    iszero(first(segments)[1]) ||
        throw(ArgumentError("the first segment must start at t = 0"))
    nl = length(c.drive)
    all(s -> length(s[2]) == nl, segments) ||
        throw(DimensionMismatch("every segment needs $nl letter rates"))
    na = length(c.rates)
    nm = length(c.mono_parent)
    d = length(c.lm)
    cache = ProductIntegrationCache(c)
    sl = cache.sl
    st = !isempty(sl)
    z = zeros(ComplexF64, d)
    _pc_check_z0(c, z0)
    z0 === nothing || copyto!(z, z0)
    zt = similar(z)
    k1 = similar(z)
    k2 = similar(z)
    k3 = similar(z)
    k4 = similar(z)
    zm = cache.zm
    Y = zeros(ComplexF64, na)
    Ys = [zeros(ComplexF64, na) for _ in 1:3]
    ps = [zeros(ComplexF64, nm) for _ in 1:3]
    foreach(p -> p[1] = 1, ps)
    Rs = cache.R
    Gs = cache.G
    ts = Float64[0.0]
    for L in eachindex(c.levels)
        _pc_monomials!(ps[1], c, Y, L)
    end
    # the letters' direct part of acceleration sensors, as integrate_product adds it: at every
    # output time the rate of the segment the step belongs to (at t = 0 the first segment's)
    x1 = reshape(collect(Float64, first(segments)[2]), 1, :)
    obs = [copy(_pc_direct!(_pc_observe!(cache.y, c, z, ps[1], zm), c, ps[1], zm, x1, 1))]
    Zs = [copy(z)]
    bounds = vcat([Float64(s[1]) for s in segments], Float64(t_end))
    issorted(bounds) ||
        throw(ArgumentError("segment times must increase and end before t_end"))
    for (iseg, (t0, xv)) in enumerate(segments)
        t1 = bounds[iseg + 1]
        t1 > t0 || continue
        x = collect(Float64, xv)
        xs = reshape(x, 1, :)
        F = _cf_interval(c, Y, x)
        n = max(1, round(Int, (t1 - t0) / h))
        hh = (t1 - t0) / n
        for k in 0:(n - 1)
            τa = k * hh
            for (i, τ) in enumerate((τa, τa + hh / 2, τa + hh))
                _cf_factors!(Ys[i], F, τ)
                for L in eachindex(c.levels)
                    _pc_monomials!(ps[i], c, Ys[i], L)
                end
                _pc_rows!(Rs[i], c, ps[i])
                st && _pc_grows!(Gs[i], c, ps[i], sl)
            end
            if st
                _pc_field!(k1, c, z, Rs[1], Gs[1], sl, xs, 1, zm)
                zt .= z .+ hh / 2 .* k1
                _pc_field!(k2, c, zt, Rs[2], Gs[2], sl, xs, 1, zm)
                zt .= z .+ hh / 2 .* k2
                _pc_field!(k3, c, zt, Rs[2], Gs[2], sl, xs, 1, zm)
                zt .= z .+ hh .* k3
                _pc_field!(k4, c, zt, Rs[3], Gs[3], sl, xs, 1, zm)
            else
                _pc_field!(k1, c, z, Rs[1], xs, 1, zm)
                zt .= z .+ hh / 2 .* k1
                _pc_field!(k2, c, zt, Rs[2], xs, 1, zm)
                zt .= z .+ hh / 2 .* k2
                _pc_field!(k3, c, zt, Rs[2], xs, 1, zm)
                zt .= z .+ hh .* k3
                _pc_field!(k4, c, zt, Rs[3], xs, 1, zm)
            end
            z .+= hh / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
            push!(ts, t0 + τa + hh)
            push!(obs, copy(_pc_direct!(_pc_observe!(cache.y, c, z, ps[3], zm), c, ps[3], zm, xs, 1)))
            push!(Zs, copy(z))
        end
        _cf_factors!(Y, F, t1 - t0)
    end
    return (; t = ts, obs = reduce(hcat, obs), Z = reduce(hcat, Zs))
end
