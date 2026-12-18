# The invariance cloud of a ladder of charts (`cloud_ladder`, `format_cloud_ladder`) and the
# first unresolved degree a model predicts for a truncation (`first_unresolved_degree`).

"""
    cloud_ladder(charts, model; amplitudes, n_samples = 64, path_amplitude = nothing, seed = 1,
                 coordinate_weights = nothing, path_steps = RESIDUAL_PATH_STEPS) -> NamedTuple

The invariance cloud of a **ladder of charts**: for each chart `(; W, R, label)` and each amplitude, the per-channel **median**
of the (projected) residual norm over `n_samples` points, and the median total backward error.
The degree cut is a ladder of charts at one amplitude (`path_amplitude = nothing` couples the
path to the point); the amplitude cut holds `path_amplitude` fixed and sweeps `amplitudes`.

Every chart draws its cloud from a generator seeded with `seed`, so charts over the same number
of reduced coordinates see the same `(z, path)` samples (common random numbers — a ladder
difference is then the charts', not the draws').

**The graded sampler and the per-channel target.** `coordinate_weights` is passed to every chart's
cloud (coordinate `j` at `amplitude^weights[j]`); a chart carrying its own
`coordinate_weights` field overrides it (a ladder mixing a single-master chart with a
`MasterSet` chart has two lengths). For every chart and channel the ladder fits the log–log
least-squares slope of the medians over `amplitudes` and reports beside it the **degree-cut
target `d + 2 − w_ℓ`**: `d` the chart's weighted word degree (its `d` field if present, else the
largest degree of its word set other than the always-stored `(0)`), `w_ℓ` the weight of channel
`ℓ` in the chart's own grading (`letter_weights`, channel 1 the drift). It is the degree of the
first term the truncation omits in that channel: a word `P·ℓ` of degree `> d` leaves
`J_P · z^γ` behind, `deg P ≥ d + 1 − w_ℓ`, `|γ| ≥ 1`. A weight-one (white) letter reads `d + 1`,
the plan's literal PASS-A target; a weight-two letter and the drift read `d`. Under a fixed
`path_amplitude` (the amplitude cut) the target is not this number and is reported as `NaN`.

Returns `(; medians, relative, amplitudes, labels, degrees, letter_weights, slopes, targets)`
with `medians[chart, amplitude, channel]` (absolute, channel 1 the drift),
`relative[chart, amplitude]`, `degrees[chart]`, `letter_weights[chart]` (a vector per chart),
`slopes[chart, channel]` and `targets[chart, channel]`. [`format_cloud_ladder`](@ref) prints it.
`path_steps = RESIDUAL_PATH_STEPS` (16): the steps of each sampled driving path.
"""
function cloud_ladder(charts::AbstractVector, model::StochasticFullOrderModel;
        amplitudes, n_samples::Int = 64,
        path_amplitude::Union{Nothing, Real} = nothing, seed::Integer = 1,
        coordinate_weights = nothing, path_steps::Int = RESIDUAL_PATH_STEPS)
    channels = load_count(model) + 1
    amps = collect(Float64, amplitudes)
    medians = Array{Float64}(undef, length(charts), length(amps), channels)
    relative = Array{Float64}(undef, length(charts), length(amps))
    slopes = fill(NaN, length(charts), channels)
    targets = fill(NaN, length(charts), channels)
    degrees = Int[]
    letter_weights = Vector{Int}[]
    labels = String[]
    for (c, chart) in enumerate(charts)
        push!(labels, hasproperty(chart, :label) ? string(chart.label) : "chart $c")
        weights = hasproperty(chart, :coordinate_weights) ? chart.coordinate_weights :
                  coordinate_weights
        for (a, amplitude) in enumerate(amps)
            norms = stochastic_invariance_error_norms(model, chart.W, chart.R; n_samples,
                amplitude, path_amplitude, return_samples = true,
                rng = Random.Xoshiro(seed), coordinate_weights = weights, path_steps)
            for channel in 1:channels
                medians[c, a, channel] = nan_median(
                    [norm(@view r[:, :, channel]) for r in norms.residual_pointwise])
            end
            relative[c, a] = norms.relative_median
        end
        set = chart.W.poly.word_set
        d = hasproperty(chart, :d) ? Int(chart.d) : _chart_word_degree(set)
        push!(degrees, d)
        push!(letter_weights, copy(set.letter_weights))
        for channel in 1:channels
            slopes[c, channel] = _least_squares_slope(
                amps, @view(medians[c, :, channel]), 0.0,
                "cloud_ladder, chart $(labels[end]), channel $channel").slope
            path_amplitude === nothing &&
                (targets[c, channel] = d + 2 - set.letter_weights[channel])
        end
    end
    return (; medians, relative, amplitudes = amps, labels,
        degrees, letter_weights, slopes, targets)
end

# The chart's weighted word degree: the largest degree in its word set other than `(0)`'s, which the
# solver stores above the truncation whenever the drift weighs more than the requested degree.
function _chart_word_degree(set::WordSet)
    drift = Words.find_in_set(set, Word(0))
    return maximum((set.degrees[id] for id in eachindex(set.words) if id != drift); init = 0)
end

_ladder_number(x::Real) = isfinite(x) ? string(round(Float64(x); sigdigits = 3)) : string(x)

"""
    format_cloud_ladder(ladder; channel_names = nothing, tolerance = 0.5) -> String

The table of a [`cloud_ladder`](@ref) result, one line per chart and channel: the medians over the
amplitudes, the fitted slope, the degree-cut target `d + 2 − w_ℓ` and whether the slope is within
`tolerance` of it (PASS-A's band). `channel_names` defaults to `drift, letter 1, …`.
"""
function format_cloud_ladder(ladder; channel_names = nothing, tolerance::Real = 0.5)
    channels = size(ladder.medians, 3)
    names = channel_names === nothing ?
            vcat(["drift"], ["letter $l" for l in 1:(channels - 1)]) :
            collect(string.(channel_names))
    io = IOBuffer()
    println(io, "  amplitudes ", join(_ladder_number.(ladder.amplitudes), ", "))
    for c in eachindex(ladder.labels), ch in 1:channels

        slope, target = ladder.slopes[c, ch], ladder.targets[c, ch]
        band = isnan(target) || isnan(slope) ? "—" :
               string(abs(slope - target) <= tolerance)
        println(io, "  ", rpad(ladder.labels[c], 16), " ", rpad(names[ch], 8), " (w = ",
            ladder.letter_weights[c][ch], ", d = ", ladder.degrees[c], "): medians ",
            join(_ladder_number.(@view ladder.medians[c, :, ch]), " / "), "; slope ",
            _ladder_number(slope), " vs target d + 2 − w = ", _ladder_number(target),
            " (±", tolerance, "): ", band)
    end
    return String(take!(io))
end

@doc raw"""
    first_unresolved_degree(model, retained) -> Int

The lowest total monomial degree above `retained` that the model's polynomial vector
field actually produces — **the order the residual of a chart truncated at `retained`
leads with**. This is the one place the polynomial-axis prediction is written: the absolute
exponent of an amplitude cut is `first_unresolved_degree(model, D)` and the relative one (the
residual divided by the equation's largest term, which is `O(|z|)`) one below it, and
`examples/common/FiguresCloud.invariance_error_cloud` reads the same function.

The convergence statement of a truncated parametrisation bounds the truncation error by
`C_z |y|^{p+1}` — the first unresolved order is `p + 1` in general. It is not always `p + 1`:
a chart's monomials are generated from degree one by the model's terms, a term of degree
`s` taking degrees `a_1, …, a_s` to `a_1 + ⋯ + a_s`, so the degrees a chart can carry are
`1 + Σ_s k_s (s − 1)`. A cubic-only model (example 11's chain, the six-mass chain) carries odd
degrees only, and at odd `p` its first unresolved degree is `p + 2`: example 11's `p + 1`
test at `p = 3` passed *by parity* — the relative slope 4 it measured is `5 − 1`, not
`3 + 1`. A model with a quadratic term (the SVK beam and blade, the two-channel test
fixture) carries every degree and the generic `p + 1` holds.

`retained` is the chart's polynomial order (the highest monomial degree of `W`). Every term degree counts
the prescribed external factors (the noise-scale coordinate is degree one), which is the
grading of the joint amplitude cut. A linear model produces no unresolved degree — its
residual is roundoff — and the generic bound `retained + 1` is returned for it.
"""
function first_unresolved_degree(model::StochasticFullOrderModel, retained::Integer)
    retained >= 1 || throw(ArgumentError("`retained` must be at least 1; got $retained."))
    steps = [d - 1 for d in _term_degrees(model) if d >= 2]
    isempty(steps) && return Int(retained) + 1
    limit = Int(retained) + maximum(steps)
    reachable = falses(limit)
    reachable[1] = true
    for d in 1:limit, k in steps

        (reachable[d] && d + k <= limit) && (reachable[d + k] = true)
    end
    return findfirst(d -> d > retained && reachable[d], 1:limit)
end

# Every polynomial degree the model's vector fields carry: the linear part, each drift
# nonlinear term, and each noise channel's linear blocks (degree one) and nonlinear terms —
# total degree, external factors included, as `max_degree` counts it.
function _term_degrees(model::StochasticFullOrderModel)
    degrees = Int[1]
    base = deterministic_model(model)
    for term in base.nonlinear_terms
        StochasticModel.is_noop_term(term) && continue   # `linear_model`'s placeholder
        push!(degrees, Int(term.deg))
    end
    for channel in model.diffusions
        any(_has_nonzero_block, channel.linear_terms) && push!(degrees, 1)
        for term in channel.nonlinear_terms
            push!(degrees, Int(term.deg))
        end
    end
    return sort(unique(degrees))
end
_has_nonzero_block(A::AbstractArray) = any(!iszero, A)
