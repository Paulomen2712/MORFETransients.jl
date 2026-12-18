# ---------------------------------------------------------------------------
# Two readings a page takes of its own sweep
# ---------------------------------------------------------------------------
#
# Neither is a residual and neither is drawn: they are the two numbers a page prints
# *beside* a sweep to say what the sweep is a statement about. They are here for rule 0's
# reason and for one measured one — `log_slope` once existed in four
# private copies (example 11, its reference test, `examples/common/Style.jl` and
# `ResidualSampling.jl`) and `cubic_linear_ratio` in one page that another page's work
# order asked to print as well. Four fits of the same kind are four things that can drift
# apart silently, and a metric no test can reach is a metric nobody can check.

"""
    log_slope(x, y; floor = 1.0e-8, ceiling = 0.5, keep = 3) -> (; slope, points)

Least-squares slope of `log(y)` against `log(x)` over the **usable** part of a log–log
sweep: the samples that are finite and lie strictly inside `(floor, ceiling)`, of which
the `keep` of smallest `x` are fitted, whatever the order of `x`.

Returns `slope = NaN` and `points` = however many were usable when fewer than two are.

# Why a fit needs a floor and a ceiling at all

A convergence sweep has three regimes and only the middle one carries a rate. Below
`floor` the quantity has reached roundoff and stops falling, so a point there biases the
fitted exponent **down**; above `ceiling` the truncated series has diverged and the
points climb, biasing it **up**. Fitting the whole ladder averages the three and reports
a number that is not any of them. `keep` then takes the usable samples of smallest `x` (the
last ones of a descending sweep), because the asymptotic regime is at the small end of an amplitude sweep — anchoring on the large
end fits the pre-asymptotic curve.

The defaults are the amplitude-sweep ones (example 11's). A window or degree sweep whose
values are not error-like passes `floor = 0.0, ceiling = Inf` and the whole ladder.

```jldoctest
julia> using MORFETransientsWords

julia> x = [1.0, 2.0, 4.0, 8.0];

julia> round(log_slope(x, 1.0e-3 .* x .^ 3; floor = 0.0, ceiling = Inf,
                       keep = 4).slope; digits = 12)
3.0
```

"""
function log_slope(x, y; floor = 1.0e-8, ceiling = 0.5, keep = 3)
    usable = [i for i in eachindex(y) if isfinite(y[i]) && floor < y[i] < ceiling]
    length(usable) < 2 && return (; slope = NaN, points = length(usable))
    # the smallest-x points by value, not the last by index (an ascending x kept the
    # pre-asymptotic end); in index order, so a descending sweep fits the same points in the same order as before
    kept = sort(sort(usable; by = i -> x[i])[1:min(keep, length(usable))])
    lx, ly = log.(x[kept]), log.(y[kept])
    mx, my = sum(lx) / length(lx), sum(ly) / length(ly)
    return (; slope = sum((lx .- mx) .* (ly .- my)) / sum(abs2, lx .- mx),
        points = length(kept))
end
