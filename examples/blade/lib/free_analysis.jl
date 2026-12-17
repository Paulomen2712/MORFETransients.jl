# free_analysis.jl — period and amplitude of a free-vibration record.
# Zero crossings by a 4-point cubic (Lagrange) interpolant, root by bisection; the first cycle (t < T1) is dropped.
# Frequency: joint least-squares fit t_j = t0 + j T/2 + δ [j is a downward crossing] over every crossing left (the δ absorbs
# the quadratic offset of the readout, which moves up- and down-crossings in opposite directions).
using LinearAlgebra, Statistics

function _cubic_root(t, y, i)
    lo = max(1, i - 1)
    hi = min(length(y), lo + 3)
    lo = max(1, hi - 3)
    ts = t[lo:hi]
    ys = y[lo:hi]
    p(s) = sum(ys[a] * prod((s - ts[b]) / (ts[a] - ts[b]) for b in eachindex(ts) if b != a)
    for a in eachindex(ts))
    a, b = t[i], t[i + 1]
    fa = p(a)
    for _ in 1:80
        m = (a + b) / 2
        fm = p(m)
        if sign(fm) == sign(fa)
            a, fa = m, fm
        else
            b = m
        end
    end
    return (a + b) / 2
end

function _peak(t, y, i0, i1, f)
    seg = i0:i1
    k = seg[f == :max ? argmax(y[seg]) : argmin(y[seg])]
    (k <= 1 || k >= length(y)) && return y[k]
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    den = y0 - 2y1 + y2
    den == 0 && return y1
    s = (y0 - y2) / (2den)
    return y1 - (y0 - y2) * s / 4
end

function free_analysis(t, y, T1)
    cr = Tuple{Float64, Symbol}[]
    for i in 1:(length(y) - 1)
        if y[i] < 0 <= y[i + 1]
            push!(cr, (_cubic_root(t, y, i), :up))
        elseif y[i] > 0 >= y[i + 1]
            push!(cr, (_cubic_root(t, y, i), :down))
        end
    end
    use = [c for c in cr if c[1] >= T1 * 0.999]
    rows = Any[]
    nan = (ω = NaN, ωse = NaN, amp = NaN, amp_first = NaN,
        amp_last = NaN, pscatter = NaN, nused = length(use), rows)
    length(use) < 4 && return nan
    j = collect(0:(length(use) - 1))
    A = hcat(ones(length(use)), j ./ 2, [c[2] == :down ? 1.0 : 0.0 for c in use])
    tj = [c[1] for c in use]
    coef = A \ tj
    resid = tj .- A * coef
    dof = max(length(tj) - 3, 1)
    cov = (sum(abs2, resid) / dof) .* inv(A' * A)
    T = coef[2]
    Tse = sqrt(max(cov[2, 2], 0.0))
    ω = 2π / T
    ωse = 2π * Tse / T^2
    # per-cycle periods (up→up, down→down) and half peak-to-peak between consecutive up crossings
    periods = Float64[]
    for kind in (:up, :down)
        ts = [c[1] for c in use if c[2] == kind]
        for q in 2:length(ts)
            push!(periods, ts[q] - ts[q - 1])
            push!(rows, (string(kind), q - 1, ts[q], ts[q] - ts[q - 1], NaN))
        end
    end
    ups = [c[1] for c in cr if c[2] == :up]
    amps = Float64[]
    for q in 2:length(ups)
        ups[q - 1] < T1 * 0.999 && continue
        i0 = searchsortedfirst(t, ups[q - 1])
        i1 = searchsortedlast(t, ups[q])
        i1 - i0 < 4 && continue
        hp = (_peak(t, y, i0, i1, :max) - _peak(t, y, i0, i1, :min)) / 2
        push!(amps, hp)
        push!(rows, ("cycle", q - 1, ups[q], ups[q] - ups[q - 1], hp))
    end
    for c in cr
        push!(rows, (string(c[2]) * "_crossing", 0, c[1], NaN, NaN))
    end
    return (ω = ω, ωse = ωse, amp = isempty(amps) ? NaN : mean(amps),
        amp_first = isempty(amps) ? NaN : amps[1],
        amp_last = isempty(amps) ? NaN : amps[end], pscatter = length(periods) > 1 ?
                                                               std(periods) /
                                                               mean(periods) : NaN,
        nused = length(use), rows)
end
