# The reference with a measured floor. Its rungs are `integrate_full_order`'s step: the Stratonovich–Heun step for a model of
# order one (the case the paragraphs below discuss), the implicit midpoint (the thesis's integrator) for a model of order two.
#
# **Why the Heun reference alone is not a reference for the analytic pages.** The
# Stratonovich–Heun step is the level-2 word truncation: a word ladder scored against a Heun
# run at the chart's own step is a self-comparison at `L = 2`, and on a cubic
# chain "exact per segment" (matrix exponential between driver samples) is exact for the
# affine part only. What survives a cubic is a *converged* reference — Heun refined by
# `substeps` until its own halving change is measured, then Richardson-extrapolated one
# order up — with the floor printed beside every number scored against it.
#
# The target of the refinement is the solution of the ODE driven by the **piecewise-linear
# interpolant of the stored increments** (a BV driver sampled on the grid; the Wong–Zakai
# path for a Wiener driver), which is the object the Stratonovich chart approximates.

"""
    ReferenceWithFloor

What [`reference_with_floor`](@ref) returns. `trajectory` is the reference on the stored
grid; `floor` is the sup-relative change of *that* trajectory under the last halving of the
step (the number an error scored against it cannot resolve below); `raw_floor` is the same
change between the two finest rungs before extrapolation; `ladder` lists every rung
`(substeps, change, order)` with `change` the sup-relative difference to the previous rung
and `order` the observed `log2` ratio of consecutive changes; `extrapolated` says whether the
Richardson step was taken (it is skipped, with the finest rung returned, when the observed
order is not within ±0.5 of the nominal one); `reached_target` says whether the requested
`target` was met before `max_substeps`.
"""
struct ReferenceWithFloor{A <: AbstractArray}
    trajectory::A
    floor::Float64
    raw_floor::Float64
    ladder::Vector{NamedTuple{(:substeps, :change, :order), Tuple{Int, Float64, Float64}}}
    substeps::Int
    extrapolated::Bool
    order::Float64
    reached_target::Bool
end

@doc raw"""
    reference_with_floor(model, y0, increments; substeps = 4, doublings = 2, target = nothing,
                         max_substeps = 512, rows = nothing, nominal_order = 2, order_window = 0.5,
                         kwargs...) -> ReferenceWithFloor

The full-order reference with its floor **measured**: `integrate_full_order` at
`substeps, 2·substeps, …` (`doublings + 1` rungs, then further doublings while the floor
sits above `target`, up to `max_substeps`), the sup-relative change

```math
\delta_k = \max_t \|y_{s_k}(t) - y_{s_{k+1}}(t)\| \,/\, \max_t \|y_{s_{k+1}}(t)\|
```

between consecutive rungs (over `rows`, every row by default), and the observed order
`log₂(δ_{k−1}/δ_k)`. When the observed order at the finest halving is within `order_window` of `nominal_order`
(2: the order of the Heun step on a piecewise-linear driver and of the implicit midpoint), the returned trajectory
is the Richardson extrapolant of the two finest rungs, `(2^p y_fine − y_coarse)/(2^p − 1)`,
and `floor` is the change between the extrapolants of the two last halvings; otherwise the
finest rung is returned and `floor = raw_floor`.

# Keyword arguments

`substeps = 4`, `doublings = 2`: the first rung and the halvings always made; `target = nothing`: the floor to reach by further
doublings, up to `max_substeps = 512`; `rows = nothing`: the rows the change is read on (every row). `nominal_order = 2`: the order the observed order is compared with (and the Richardson power; the reference's second
order, Section 2.2 of the thesis); `order_window = 0.5`: the
largest distance from it at which the extrapolant is returned.

`kwargs` (`external_state`, …) go to `integrate_full_order`. The trajectory has the layout
`integrate_full_order` returns for the model; the norm flattens everything but time.
"""
function reference_with_floor(model, y0, increments;
        substeps::Integer = 4, doublings::Integer = 2, target = nothing,
        max_substeps::Integer = 512, rows = nothing,
        nominal_order = 2,                 # the Heun step's order on a piecewise-linear driver
        order_window = 0.5, kwargs...)
    substeps >= 1 || throw(ArgumentError("`substeps` must be at least 1; got $substeps."))
    doublings >= 1 ||
        throw(ArgumentError("`doublings` must be at least 1; got $doublings."))
    ladder = NamedTuple{(:substeps, :change, :order), Tuple{Int, Float64, Float64}}[]
    runs = Any[]
    s = Int(substeps)
    rung(s) = integrate_full_order(model, y0, increments; substeps = s, kwargs...)
    push!(runs, rung(s))
    push!(ladder, (; substeps = s, change = NaN, order = NaN))
    extrapolants = Any[]
    floor = NaN
    raw_floor = NaN
    extrapolated = false
    order = NaN
    reached = target === nothing
    while true
        s *= 2
        push!(runs, rung(s))
        raw_floor = _sup_relative_change(runs[end - 1], runs[end], rows)
        order = length(ladder) >= 2 && isfinite(ladder[end].change) ?
                log2(ladder[end].change / raw_floor) : NaN
        push!(ladder, (; substeps = s, change = raw_floor, order))
        factor = 2.0^nominal_order
        push!(extrapolants, (factor .* runs[end] .- runs[end - 1]) ./ (factor - 1))
        if length(ladder) >= doublings + 1
            extrapolated = isfinite(order) && abs(order - nominal_order) <= order_window
            floor = extrapolated && length(extrapolants) >= 2 ?
                    _sup_relative_change(extrapolants[end - 1], extrapolants[end], rows) :
                    raw_floor
            reached = target === nothing || floor <= target
            (reached || 2s > max_substeps) && break
        end
        length(runs) > 3 &&
            (popfirst!(runs); length(extrapolants) > 3 && popfirst!(extrapolants))
    end
    trajectory = extrapolated ? extrapolants[end] : runs[end]
    return ReferenceWithFloor(
        trajectory, floor, raw_floor, ladder, s, extrapolated, order, reached)
end

function _sup_relative_change(coarse, fine, rows)
    a = _time_matrix(coarse)
    b = _time_matrix(fine)
    size(a) == size(b) ||
        throw(DimensionMismatch("rungs of size $(size(a)) and $(size(b))"))
    idx = rows === nothing ? axes(a, 1) : rows
    max_difference = 0.0
    max_reference = 0.0
    @inbounds for sample in axes(a, 2)
        d = 0.0
        r = 0.0
        for i in idx
            d += abs2(a[i, sample] - b[i, sample])
            r += abs2(b[i, sample])
        end
        max_difference = max(max_difference, sqrt(d))
        max_reference = max(max_reference, sqrt(r))
    end
    return iszero(max_reference) ? (iszero(max_difference) ? 0.0 : NaN) :
           max_difference / max_reference
end

_time_matrix(x::AbstractMatrix) = x
_time_matrix(x::AbstractArray) = reshape(x, :, size(x, ndims(x)))

"""
    print_reference_floor(io, ref::ReferenceWithFloor; label = "", dt = NaN)

The ladder as a table and the one sentence a page quotes: the returned reference's floor,
how it was reached, and whether the extrapolation was taken.
"""
function print_reference_floor(io::IO, ref::ReferenceWithFloor; label::AbstractString = "", dt::Real = NaN)
    println(io, "  reference floor", isempty(label) ? "" : " — " * label, ":")
    println(io,
        "    substeps   step" * (isnan(dt) ? "" : " (s)") *
        "        change vs previous     observed order")
    for r in ref.ladder
        step = isnan(dt) ? "" : string(round(dt / r.substeps; sigdigits = 4))
        println(io, "    ", rpad(r.substeps, 10), " ", rpad(step, 12), " ",
            rpad(isnan(r.change) ? "—" : string(round(r.change; sigdigits = 4)), 22), " ",
            isnan(r.order) ? "—" : string(round(r.order; digits = 2)))
    end
    println(io,
        "    returned: ",
        ref.extrapolated ?
        "Richardson extrapolant of the two finest rungs (order $(round(ref.order; digits = 2)) observed)" :
        "the finest rung (order $(isnan(ref.order) ? "—" : round(ref.order; digits = 2)) observed; no extrapolation)",
        "; its floor (change under the last halving) = ", round(ref.floor; sigdigits = 4),
        "; raw floor = ", round(ref.raw_floor; sigdigits = 4),
        ref.reached_target ? "" : "; TARGET NOT REACHED at $(ref.substeps) substeps")
    return nothing
end
function print_reference_floor(ref::ReferenceWithFloor; kwargs...)
    print_reference_floor(stdout, ref; kwargs...)
end
