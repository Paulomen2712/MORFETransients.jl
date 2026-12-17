# The degree-cut convergence rate of the residual (`stochastic_invariance_error_convergence`) and the
# floor-aware least-squares slope it and the ladder fit with.

# The sweep [`stochastic_invariance_error_convergence`](@ref) is built from: the ladder, the noise
# floor, the total fit and the per-channel fits, written once.
#
# `path_amplitude = nothing` scales the driving path with the evaluation point, which makes
# the fitted slope the combined truncation order under the word set's own grading: the
# **degree** cut. A fixed `path_amplitude` holds the path still while the point sweeps,
# which fits the polynomial order in `|z|` alone: the **amplitude** cut. They are different
# measurements and the argument is the whole difference between them.
#
# The floor is measured off the coefficients, not off the ladder's own largest residual:
# every term of the residual is linear in `W`, so `eps * maximum(abs, W)` is the
# cancellation noise the evaluation carries at any amplitude, whereas the largest residual
# is itself `O(amplitude^rate)` and would put the floor somewhere different for every
# truncation order. `maximum(abs, ...)` rather than a norm, so the floor does not grow with
# the number of coefficients. The factor `1e3` covers the summations between one
# coefficient and the assembled residual.
function _residual_amplitude_sweep(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        amplitudes::AbstractVector{<:Real},
        n_samples::Int,
        path_amplitude::Union{Nothing, Real},
        rng::AbstractRNG,
        total_label::AbstractString;
        path_steps::Int = RESIDUAL_PATH_STEPS,
        floor_factor::Real = 1.0e3
)
    channels = load_count(model) + 1
    values = Vector{Float64}(undef, length(amplitudes))
    relative_values = Vector{Float64}(undef, length(amplitudes))
    by_channel = Matrix{Float64}(undef, channels, length(amplitudes))
    by_channel_relative = Matrix{Float64}(undef, channels, length(amplitudes))
    # Kept per amplitude so that "this channel is structurally absent" is a claim about
    # the whole sweep rather than about whichever rung happened to be sampled last.
    term_scales = Matrix{Float64}(undef, channels, length(amplitudes))
    rows = 0
    by_row = Matrix{Float64}(undef, 0, 0)

    for (index, amplitude) in enumerate(amplitudes)
        norms = stochastic_invariance_error_norms(
            model, W, R; n_samples, amplitude, path_amplitude, rng, path_steps)
        values[index] = norms.rms
        relative_values[index] = norms.relative
        by_channel[:, index] .= norms.by_channel
        by_channel_relative[:, index] .= norms.by_channel_relative
        term_scales[:, index] .= norms.term_scale
        if index == 1
            rows = size(norms.by_row, 1)
            by_row = Matrix{Float64}(undef, rows, length(amplitudes))
        end
        # Row `r` of every channel, normed together: the question the split asks is "does
        # the dynamic equation converge at the rate its truncation predicts", and that is a
        # question about the row, not about the channel.
        for row in 1:rows
            by_row[row, index] = sqrt(sum(abs2, @view norms.by_row[row, :]))
        end
    end

    # **Structurally zero, as against small.** A `NaN` in a rate column is what a broken
    # fit looks like *and* what a channel with nothing to fit looks like, and a reader owes
    # the two different responses. Two ways a channel can have nothing to fit, and both are
    # live in this repository:
    #
    #   * its residual is **exactly** zero at every amplitude -- example 23's additive
    #     channel, whose page already prints "channel 2's residual is exactly zero: true"
    #     beside a `NaN` rate;
    #   * its **term scale** is zero -- the invariance equation asserts nothing on that
    #     channel at all. The blade page's absorbed-gauge control is this one: the residual
    #     there is 1.9e-17, the roundoff of summing terms that cancel, so an exact-zero
    #     test would answer `false` for precisely the case that most needs naming.
    #
    # Either is a structural fact about the model rather than a measurement that failed.
    # `iszero` and not a tolerance in both: this is about a term that is not there, not
    # about one below a threshold.
    structural_zero = [all(iszero, @view by_channel[channel, :]) ||
                           all(iszero, @view term_scales[channel, :])
                       for channel in 1:channels]

    float_amplitudes = Float64.(amplitudes)
    log_amplitudes = log.(float_amplitudes)

    # The absolute floor: `eps` times the solution scale, because every term of the residual
    # is linear in `W`. Unchanged.
    noise_floor = floor_factor * eps(Float64) * maximum(abs, W.poly.coefficients)

    # **The relative floor is a constant, and that is the whole point.** A backward error
    # cannot be resolved below the precision of the arithmetic that produced it, and that
    # bound does not know how large `W` is. The absolute floor on the turbine blade is
    # 6.2e15 and grows by a factor 1.58e17 across the word ladder, which is what forced that
    # page to widen its amplitudes UPWARD, out of the expansion's radius of convergence, to
    # find points above it. The relative floor is 2.2e-13 at every rung, so the ladder can be
    # refined DOWNWARD -- the only direction in which a truncation slope means anything.
    relative_floor = floor_factor * eps(Float64)

    total_fit = _least_squares_slope(
        float_amplitudes, values, noise_floor, total_label)
    # a secondary fit with one point above its floor is NaN (points = 1), not an error that
    # loses the total's rate; only the total throws
    relative_fit = _least_squares_slope(
        float_amplitudes, relative_values, relative_floor,
        "the relative " * total_label; secondary = true)
    channel_fits = map(1:channels) do channel
        label = channel == 1 ? "the drift channel" :
                "noise channel $(channel - 1)"
        _least_squares_slope(
            float_amplitudes, @view(by_channel[channel, :]), noise_floor, label; secondary = true)
    end
    channel_relative_fits = map(1:channels) do channel
        label = channel == 1 ? "the drift channel (relative)" :
                "noise channel $(channel - 1) (relative)"
        _least_squares_slope(
            float_amplitudes, @view(by_channel_relative[channel, :]),
            relative_floor, label; secondary = true)
    end
    row_fits = map(1:rows) do row
        label = row == rows ? "the dynamic row" : "companion row $(row)"
        _least_squares_slope(
            float_amplitudes, @view(by_row[row, :]), noise_floor, label; secondary = true)
    end

    return (; values, relative_values, by_channel, by_channel_relative, by_row,
        log_amplitudes, noise_floor, relative_floor, structural_zero, term_scales,
        total_fit, relative_fit, channel_fits, channel_relative_fits, row_fits)
end

"""
    stochastic_invariance_error_convergence(model, W, R; amplitudes = [0.5, …, 0.03125], n_samples = 100, scales = nothing, rng,
        path_steps = RESIDUAL_PATH_STEPS, floor_factor = 1e3) -> NamedTuple

[`stochastic_invariance_error_norms`](@ref) on a ladder of `amplitudes`, the path scaled with the point, and the least-squares
slopes of the log residual against the log amplitude — total, relative, per noise channel and per row — with the noise floor and the
structural zeros: the fitted rate is the chart's combined truncation order under the word set's grading. `scales` supplies the
ladder, not the path. `path_steps = RESIDUAL_PATH_STEPS` (16): the steps of each sampled path; `floor_factor = 1e3`: the round-off
floors' multiple of `eps` (times the largest coefficient for the absolute floor).

Sweep the sampling amplitude and fit `log(rms) ~ rate · log(amplitude)`.

**The rate is the diagnostic, not the residual.** `W` and `R` are truncated, so
a correct solution has a residual that vanishes at the first unresolved order —
a high rate. A coefficient that is wrong at order `d` leaves a residual of
`O(ε^d)` no matter how fine the truncation, so the rate stalls at `d` and names
the order the defect enters at.

`by_channel_rate` fits each Stratonovich channel separately.

Ladder points at the roundoff floor are dropped before the fit. A residual of
`1e3 * eps(Float64) * maximum(abs, W)` or less is cancellation noise whatever
the truncation resolves, so it does not fall with the amplitude, and keeping it
flattens the log-log slope — biasing the rate down, which is exactly what a
wrong coefficient looks like. Past about `max_word_degree = 8` on the default
ladder that is what a correct solve would otherwise report.

`rate_points` and `by_channel_rate_points` say how many points each fit used,
and `rate_fit_residual` / `by_channel_fit_residual` the RMS log-log misfit, so
a scraped fit is distinguishable from a clean one. A fit left with one point
above the floor throws and names the ladder as the thing to widen; one whose
whole ladder sits at the floor reports `NaN`, no amplitude having produced
signal to fit.
"""
function stochastic_invariance_error_convergence(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation,
        R::StochasticReducedDynamics;
        amplitudes::AbstractVector{<:Real} = [0.5, 0.25, 0.125, 0.0625, 0.03125],
        n_samples::Int = 100,
        scales::Union{Nothing, ResidualScales} = nothing,
        rng::AbstractRNG = default_rng(),
        path_steps::Int = RESIDUAL_PATH_STEPS,
        floor_factor::Real = 1.0e3
)
    # **`scales` supplies the ladder here and NOT the path, and that is deliberate.** The
    # degree cut is *defined* by the path scaling with the point -- that coupling is what
    # makes the fitted rate the combined truncation order under the word set's own grading.
    # Fixing the path from `scales.window` would silently turn this into the amplitude cut:
    # a correct answer to a different question. So the window is not a free parameter of
    # this measurement -- here the amplitude *is* the window.
    amplitudes = scales === nothing ? amplitudes : scales.amplitudes
    # `nothing`: the path scales with the point, which is what makes this the degree cut.
    sweep = _residual_amplitude_sweep(
        model, W, R, amplitudes, n_samples, nothing, rng, "the residual norm";
        path_steps, floor_factor)

    return (
        amplitudes = collect(Float64, amplitudes),
        rms = sweep.values,
        by_channel = sweep.by_channel,
        rate = sweep.total_fit.slope,
        by_channel_rate = [fit.slope for fit in sweep.channel_fits],
        rate_points = sweep.total_fit.points,
        rate_fit_residual = sweep.total_fit.fit_residual,
        by_channel_rate_points = [fit.points for fit in sweep.channel_fits],
        by_channel_fit_residual = [fit.fit_residual for fit in sweep.channel_fits],

        # Additive: every field above is unchanged, so an existing caller reads the same
        # numbers. The relative rate is predicted to sit **one below** its absolute twin,
        # because normalising by the equation's leading `O(|z|)` term divides one order out.
        relative_rms = sweep.relative_values,
        relative_rate = sweep.relative_fit.slope,
        relative_rate_points = sweep.relative_fit.points,
        relative_fit_residual = sweep.relative_fit.fit_residual,
        by_channel_relative = sweep.by_channel_relative,
        by_channel_relative_rate = [fit.slope for fit in sweep.channel_relative_fits],
        by_row = sweep.by_row,
        by_row_rate = [fit.slope for fit in sweep.row_fits],
        relative_floor = sweep.relative_floor,

        # Additive. `by_channel_rate[c]` stays `NaN` for these channels so that every
        # existing caller reads the same number; this says *why* it is `NaN`.
        by_channel_structural_zero = sweep.structural_zero,
        by_channel_term_scale = sweep.term_scales
    )
end

# Fit `log(values) ~ slope * log(amplitude)` over the ladder points that carry signal,
# returning the slope, how many points it was fitted on and the RMS misfit.
#
# Two filters, and the second is the load-bearing one. A non-positive or non-finite
# value never had a logarithm. A value at or below `noise_floor` is `eps` times the
# solution scale however fine the truncation, so it does not fall with the amplitude:
# keeping it flattens the fit and biases the slope DOWN, which is precisely the
# signature of a coefficient wrong at some order. A ladder fine enough to reach
# roundoff would otherwise make a correct solve report a defect.
function _least_squares_slope(
        amplitudes::AbstractVector,
        values::AbstractVector,
        noise_floor::Real,
        what::AbstractString;
        secondary::Bool = false
)
    usable = findall(value -> isfinite(value) && value > zero(value), values)
    # `NaN` rather than a throw, as before the floor existed: a residual that is
    # identically zero across the ladder has no rate, and that is a property of the
    # model -- an unforced channel -- not a caller error.
    length(usable) < 2 &&
        return (slope = NaN, points = length(usable), fit_residual = NaN)
    kept = [index for index in usable if values[index] > noise_floor]
    # Nothing above the floor anywhere is not a ladder problem: the residual never
    # left roundoff at *any* amplitude, so there is no order to report and a wider
    # sweep would not make one. One point above it is a ladder problem, and the
    # message says so rather than fitting a slope through the floor.
    isempty(kept) && return (slope = NaN, points = 0, fit_residual = NaN)
    secondary && length(kept) == 1 && return (slope = NaN, points = 1, fit_residual = NaN)
    length(kept) >= 2 || throw(ArgumentError(
        "Fitting the convergence rate for $what left $(length(kept)) of " *
        "$(length(usable)) amplitudes above the roundoff floor $(noise_floor), " *
        "and a slope needs two. The ladder reaches machine precision at its " *
        "small end: widen `amplitudes` upward, or drop its smallest entries. A " *
        "point at the floor no longer falls with the amplitude and would bias " *
        "the fitted rate down."))
    n = length(kept)
    # The fit itself is `log_slope` (`Metrics.jl`), which is the one implementation of a
    # least-squares slope on a log-log ladder in this package and is unit-tested there.
    # Everything above this line is what *this* function is about and `log_slope` is not:
    # the roundoff floor, and what it means for a ladder to have too few points left above
    # it. The floor selection is done here, so `log_slope` is handed the surviving points
    # with its own gates open.
    slope = log_slope(@view(amplitudes[kept]), @view(values[kept]);
        floor = 0.0, ceiling = Inf, keep = n).slope
    isnan(slope) && return (slope = NaN, points = n, fit_residual = NaN)
    # The residual of the fit is this function's own report and stays here: it is what
    # tells a reader whether the ladder is a power law at all or three regimes averaged.
    xs = log.(@view amplitudes[kept])
    ys = log.(@view values[kept])
    intercept = sum(ys) / n - slope * sum(xs) / n
    fit_residual = sqrt(
        sum((ys[i] - intercept - slope * xs[i])^2 for i in 1:n) / n)
    return (slope = slope, points = n, fit_residual = fit_residual)
end
