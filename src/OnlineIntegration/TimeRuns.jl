# the loads of a run as a function of time, or as samples on a time grid: both make the load matrix of integrate_product

@doc raw"""
    integrate_product(chart, f, (t0, t1); dt, kwargs...) -> (; obs, Z, blowup, t)

Runs the reduced model from `t0` to `t1` under loads given as a function of time.

```julia
run = integrate_product(reduced, t -> 0.1 * sin(0.9t), (0.0, 20.0); dt = 0.01)
run.t, run.obs                                                        # the times, and one row per sensor
```

`f(t)` returns the value of every load at the time `t`: a number when the model has one load, a vector or a tuple with one entry per load
otherwise. It is read at the ends and at the middle of every step.

# Keyword arguments
- `dt`: the time step. If it does not divide the interval, the largest smaller step that does is taken; `t` has the times used;
- the others (`z0`, `blowup`, …) are those of the form on a matrix of loads, `integrate_product(chart, h, X)`.
"""
function integrate_product(c::ProductParametrisation, f, interval::Tuple{Real, Real}; dt::Real, kwargs...)
    t0, t1 = interval
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(ArgumentError("the interval must run forward in time; got ($t0, $t1)"))
    dt > 0 || throw(ArgumentError("dt must be positive; got $dt"))
    steps = (t1 - t0) / dt
    N = round(Int, steps)
    exact = N >= 1 && abs(steps - N) <= 1.0e-9 * steps
    exact || (N = ceil(Int, steps))
    h = exact ? Float64(dt) : (t1 - t0) / N
    L = length(c.drive)
    X = zeros(2N + 1, L)
    for j in 0:(2N)
        t = t0 + j * h / 2
        x = f(t)
        length(x) == L || throw(DimensionMismatch(
            "the function of time returns $(length(x)) values at t = $t; the reduced model has $L load$(L == 1 ? "" : "s")"))
        for (l, v) in enumerate(x)
            X[j + 1, l] = v
        end
    end
    return merge(integrate_product(c, h, X; kwargs...), (; t = [t0 + k * h for k in 0:N]))
end

@doc raw"""
    integrate_product(chart, t, values; kwargs...) -> (; obs, Z, blowup, t)

Runs the reduced model under loads sampled on a uniform time grid.

```julia
t = 0.0:0.01:20.0
run = integrate_product(reduced, t, 0.1 .* sin.(0.9 .* t))
```

# Arguments
- `t`: the times, equally spaced; the step of the run is their spacing;
- `values`: one row per time and one column per load (a vector when there is one load).

The run also reads the loads at the middle of every step; here they are the mean of the two ends, a linear interpolation, so a load that
bends within a step is better given as a function of time. The keyword arguments are those of the form on a matrix of loads,
`integrate_product(chart, h, X)`.
"""
function integrate_product(c::ProductParametrisation, t::AbstractVector{<:Real}, values::AbstractVecOrMat{<:Real}; kwargs...)
    n = length(t)
    n >= 2 || throw(ArgumentError("the time grid needs at least two times; got $n"))
    size(values, 1) == n || throw(DimensionMismatch(
        "$(size(values, 1)) rows of loads for $n times; give one row per time and one column per load"))
    h = (last(t) - first(t)) / (n - 1)
    (h > 0 && all(k -> abs(t[k + 1] - t[k] - h) <= 1.0e-6 * h, 1:(n - 1))) ||
        throw(ArgumentError("the times must increase in equal steps; interpolate the loads onto a uniform grid first"))
    X = zeros(2n - 1, size(values, 2))
    for l in axes(X, 2)
        for k in 1:n
            X[2k - 1, l] = values[k, l]
        end
        for k in 1:(n - 1)
            X[2k, l] = (values[k, l] + values[k + 1, l]) / 2
        end
    end
    return merge(integrate_product(c, h, X; kwargs...), (; t = collect(Float64, t)))
end
