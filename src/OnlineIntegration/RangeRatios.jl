# The range indicator at any letter order and in the master's amplitude.

using ..StochasticParametrisationMethod: ProductParametrisation

@doc raw"""
    product_range_ratios(chart, h, X[, hits]; rows = :all, sensors = :all, threshold = 0.31, running = true, gap = 2,
                         z0 = nothing) -> (; t, letter, master, letter_sensor, master_sensor, obs, blowup)

Two ratios along a reduced run (the run of [`integrate_product`](@ref), unchanged), each the size of the series'
last retained order against a lower one, read on the reduced dynamics (master rows `rows`, a vector of indices into the
first half of the master coordinates or `:all`) and on the sensor rows (`sensors`).

**Letter ratio.** The terms ``z^\gamma f_{\gamma,P} P(t)`` of the reduced dynamics grouped by the letter count of the atom
monomial ``P`` (the linear term ``\lambda_v z_v`` counts as zero letters; the letters' direct load ``g_M \dot X`` is the
input and is not counted; a letter that multiplies the state adds one letter to its term), ``T_L(t)`` the vector of the
group with ``L`` letters over the rows. For every pair of consecutive orders the model holds,
```math
I_L(t) = \frac{\|T_{L+1}\|}{\|T_L\|}, \qquad L = 0, \dots, L_{\max} - 1 .
```
A model without letters (``L_{\max} = 0``) has no letter ratio: the field is `missing`, not zero.

**Master ratio.** The same terms grouped by their degree ``|\gamma|`` in the master coordinates, whatever their letters
(``\lambda_v z_v`` has degree one), ``S_k(t)``; the ratio of the highest retained degree ``p`` to the degree `gap` below it,
```math
M(t) = \frac{\|S_p\|}{\|S_{p - \text{gap}}\|},
```
the ratio of consecutive terms of the amplitude series along the trajectory (the reading of the radius of convergence in
the master amplitude: ``M`` near one means the series is not seen to converge at this amplitude). `missing` when the
chart holds no degree ``p - \text{gap} \ge 1``. On the sensors ``y = \operatorname{Re}\sum z^\gamma c_{\gamma,P} P`` the
same two groupings give `letter_sensor` and `master_sensor`.

With `running = true` (the default) the norms are running maxima taken apart (numerator and denominator each the largest
so far), so a ratio follows the record's largest excursion and does not spike where a group passes through zero; with
`running = false` the ratios are instantaneous (``0`` where the denominator is ``0``).

Each ratio is a named tuple `(; ratio, orders, crossing, time)`: `ratio` the matrix (samples × pairs of orders; one column
for the master ratio), `orders` the pairs `(L, L + 1)` or `(p − gap, p)`, and the first sample index and time at which the
**last** column (the model's own truncation) reaches `threshold` (`nothing` if never). The default threshold 0.31: its
square is 0.1, so for a geometric series the first omitted order is about one tenth of the response.
`t` holds the sample times, `obs` the sensors, `blowup` the run's blowup step.
"""
function product_range_ratios(
        c::ProductParametrisation, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        rows = :all, sensors = :all, threshold::Real = 0.31,
        running::Bool = true, gap::Integer = 2, z0 = nothing)
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    N = (size(xs, 1) - 1) ÷ 2
    d = length(c.lm)
    mm = d ÷ 2
    np = c.p
    nz = size(c.exponents, 1)
    vr = rows === :all ? collect(1:mm) : collect(rows)
    sr = sensors === :all ? collect(1:np) : collect(sensors)
    all(v -> 1 <= v <= mm, vr) ||
        throw(ArgumentError("rows must lie in 1:$mm (the first half of the master coordinates)"))
    deg = [sum(view(c.exponents, i, :)) for i in 1:nz]
    Lmax = isempty(c.mono_letters) ? 0 : maximum(c.mono_letters)
    any(A -> nnz(A) > 0, c.grows) && (Lmax += 1)
    # the highest master degree each set of rows holds
    function topdeg(A, nrow)
        t = 0
        for col in axes(A, 2)
            nnz(A) == 0 && break
            i = (col - 1) ÷ nrow + 1
            isempty(nzrange(A, col)) || (t = max(t, deg[i]))
        end
        return t
    end
    pd = max(1, topdeg(c.rows, d), maximum((topdeg(G, d) for G in c.grows); init = 0))
    ps = max(1, topdeg(c.obs, np))
    rowpos = zeros(Int, d)
    for (j, v) in enumerate(vr)
        rowpos[v] = j
    end
    senpos = zeros(Int, np)
    for (j, s) in enumerate(sr)
        senpos[s] = j
    end
    TL = zeros(ComplexF64, length(vr), Lmax + 1)
    TD = zeros(ComplexF64, length(vr), pd + 1)
    UL = zeros(Float64, length(sr), Lmax + 1)
    UD = zeros(Float64, length(sr), ps + 1)
    accL = zeros(ComplexF64, length(sr), Lmax + 1)
    accD = zeros(ComplexF64, length(sr), ps + 1)
    nL = zeros(N + 1, Lmax + 1)
    nD = zeros(N + 1, pd + 1)
    sL = zeros(N + 1, Lmax + 1)
    sD = zeros(N + 1, ps + 1)
    zm = zeros(ComplexF64, nz)
    function step!(k, z, p)
        _pc_zmonomials!(zm, c, z)
        fill!(TL, 0)
        fill!(TD, 0)
        fill!(accL, 0)
        fill!(accD, 0)
        @inbounds for (j, v) in enumerate(vr)
            TL[j, 1] += c.lm[v] * z[v]
            TD[j, 2] += c.lm[v] * z[v]
        end
        A = c.rows
        @inbounds for col in axes(A, 2)
            i = (col - 1) ÷ d + 1
            v = col - (i - 1) * d
            j = v <= mm ? rowpos[v] : 0
            j == 0 && continue
            for q in nzrange(A, col)
                m = rowvals(A)[q]
                val = nonzeros(A)[q] * p[m] * zm[i]
                TL[j, c.mono_letters[m] + 1] += val
                TD[j, deg[i] + 1] += val
            end
        end
        xk = 2k + 1
        @inbounds for l in eachindex(c.grows)
            G = c.grows[l]
            nnz(G) == 0 && continue
            x = xs[xk, l]
            for col in axes(G, 2)
                i = (col - 1) ÷ d + 1
                v = col - (i - 1) * d
                j = v <= mm ? rowpos[v] : 0
                j == 0 && continue
                for q in nzrange(G, col)
                    m = rowvals(G)[q]
                    val = nonzeros(G)[q] * p[m] * zm[i] * x
                    TL[j, c.mono_letters[m] + 2] += val
                    TD[j, deg[i] + 1] += val
                end
            end
        end
        B = c.obs
        @inbounds for col in axes(B, 2)
            i = (col - 1) ÷ np + 1
            s = col - (i - 1) * np
            j = senpos[s]
            j == 0 && continue
            for q in nzrange(B, col)
                m = rowvals(B)[q]
                val = nonzeros(B)[q] * p[m] * zm[i]
                accL[j, c.mono_letters[m] + 1] += val
                accD[j, deg[i] + 1] += val
            end
        end
        @inbounds for L in 1:(Lmax + 1)
            nL[k + 1, L] = norm(view(TL, :, L))
            sL[k + 1, L] = norm(real.(view(accL, :, L)))
        end
        @inbounds for g in 1:(pd + 1)
            nD[k + 1, g] = norm(view(TD, :, g))
        end
        @inbounds for g in 1:(ps + 1)
            sD[k + 1, g] = norm(real.(view(accD, :, g)))
        end
        return nothing
    end
    obs = zeros(np, N + 1)
    Z = zeros(ComplexF64, d, N + 1)
    bad = _pc_run!(obs, Z, c, ProductIntegrationCache(c), h, xs, hits, z0; onstep = step!)
    last = bad > 0 ? bad + 1 : N + 1
    function ratio(num, den)
        r = zeros(N + 1)
        a = 0.0
        b = 0.0
        for k in 1:(N + 1)
            if k > last
                r[k] = NaN
                continue
            end
            x, y = num[k], den[k]
            running && (a = max(a, x); b = max(b, y); x = a; y = b)
            r[k] = y > 0 ? x / y : 0.0
        end
        return r
    end
    function pack(R, orders)
        kk = findfirst(x -> isfinite(x) && x >= threshold, view(R, :, size(R, 2)))
        return (; ratio = R, orders, crossing = kk,
            time = kk === nothing ? nothing : (kk - 1) * h)
    end
    lr(n) = Lmax == 0 ? missing :
            pack(
        reduce(hcat, [ratio(view(n, :, L + 2), view(n, :, L + 1)) for L in 0:(Lmax - 1)]),
        [(L, L + 1) for L in 0:(Lmax - 1)])
    mr(n, pp) = pp - gap < 1 ? missing :
                pack(reshape(ratio(view(n, :, pp + 1), view(n, :, pp - gap + 1)), :, 1), [(
        pp - gap, pp)])
    return (; t = collect(0:N) .* h, letter = lr(nL), master = mr(nD, pd),
        letter_sensor = lr(sL), master_sensor = mr(sD, ps),
        norms = (; letter = nL, master = nD, letter_sensor = sL, master_sensor = sD), obs, blowup = bad)
end
