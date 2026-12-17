# ---------------------------------------------------------------------------
# Sampling the residual
# ---------------------------------------------------------------------------
#
# Where the `(z, J)` at which the residual is evaluated come from, as against
# `WordValidation.jl`'s what the residual at one of them is. That file takes
# `signatures` as an argument and never asks where they came from; this one is the
# answer.
#
# `J` cannot be drawn freely. The solver re-expands products of signatures through the
# shuffle product, so the invariance identity holds on the values a genuine path
# produces and not for an arbitrary vector indexed by words -- independent random `J`
# would report a large residual for correct coefficients. So `_sample_signatures` draws
# a path and integrates it.
#
# Both the path and the point are scaled by one `amplitude`, and the same amplitude
# grades them: channel `ell` accumulates a level-1 integral of size
# `amplitude^(letter_weights[ell + 1])`, so a word of stochastic degree `d` under the
# word set's own grading has a signature of size `amplitude^d`. That is the grading the
# solver truncates by, which is what makes the rate the amplitude sweep fits a statement
# about the truncation -- and it is why the sampler reads `word_set.letter_weights`
# instead of assuming every channel is Wiener.

# A driving path realising the grading `word_set` was built with: channel `ell`
# accumulates `amplitude^(weights[ell + 1])` over the whole path, so the signature of a
# word of degree `d` scales as `amplitude^d`. A path realising a different grading makes
# the fitted convergence rate a number about nothing.
#
# Two sampling laws, chosen per channel by the weight the set carries:
#
#   2 * weight == weights[1]  Wiener -- `sqrt(dt) * N(0, 1)` per step, accumulating
#                             `sqrt(T) = amplitude^(weights[1] / 2)` over the horizon
#                             `T = amplitude^(weights[1])`
#   otherwise                 bounded variation -- a bounded draw scaled by
#                             `amplitude^weight / n_steps`, so the step is `O(dt)` like
#                             the drift row's and the total is `Theta(amplitude^weight)`
#
# The bounded draw is one-signed and redrawn every step. One-signed so the accumulated
# integral is `Theta(amplitude^weight)` rather than a random walk shrinking as
# `1/sqrt(n_steps)`; redrawn so the channel is not a deterministic multiple of the drift
# row, which would let an error at one word cancel against another in the contraction.
#
# Under the default `[2, 1, ..., 1]` grading `2 * 1 == 2` selects the Wiener branch on
# every channel and `dt = amplitude^2 / n_steps`, so the path -- and the `randn` stream
# behind it, one draw per `(channel, step)` in the same channel-major order -- is
# exactly what this function produced before it read the grading. That invariance is
# what makes the change safe to land: no default-grading result moves.

# The default number of steps in the sampled path; `path_steps` (a keyword of
# `stochastic_invariance_error_norms`, `CloudLadder` and the convergence sweep) overrides it. It is a resolution, not a physical parameter:
# the residual is evaluated on the signature of a path, and 16 steps is enough for the
# accumulated integrals to realise the grading without making the sweep expensive.
const RESIDUAL_PATH_STEPS = 16

# `plan` and `cache` are built once by the caller and reused across every sample. The
# plan is a pure function of the word set, so this cannot move a number; it was being
# rebuilt per sample, and `_chen_splits` costs two `Word` constructions and two
# `Dict{Word,Int}` lookups per split over `sum_w (|w|+1)` splits -- `Word` is not
# `isbits`, so each construction is a heap allocation. At the default `n_samples = 200`
# that was 200 identical plans per residual, and the amplitude sweep multiplies it again.
# `iterated_stratonovich_integrals!` reinitialises all four cache buffers on entry and
# swaps only its own locals, so reuse across calls is exact.
function _sample_signatures(
        plan::SignaturePlan,
        cache::ChenCache,
        amplitude::Real,
        n_steps::Int,
        rng::AbstractRNG
)
    increments = _sample_increments(plan.word_set, amplitude, n_steps, rng)
    return _signatures_of(increments, plan, cache)
end

# The increments the path is drawn from — the two laws above, one draw per `(channel, step)` in
# channel-major order (the stream `_sample_signatures` has always consumed) — and their signature.
function _sample_increments(word_set::WordSet, amplitude::Real, n_steps::Int, rng::AbstractRNG)
    weights = word_set.letter_weights
    drift_weight = weights[1]
    channels = word_set.noise_count + 1
    dt = amplitude^drift_weight / n_steps
    increments = zeros(Float64, channels, n_steps)
    increments[1, :] .= dt
    for channel in 2:channels
        if 2 * weights[channel] == drift_weight
            for step in 1:n_steps
                increments[channel, step] = sqrt(dt) * randn(rng)
            end
        else
            step_scale = amplitude^weights[channel] / n_steps
            for step in 1:n_steps
                increments[channel, step] = step_scale * rand(rng)
            end
        end
    end
    return increments
end

function _signatures_of(increments::AbstractMatrix, plan::SignaturePlan, cache::ChenCache)
    path = hcat(zeros(Float64, size(increments, 1)), cumsum(increments; dims = 2))
    return iterated_stratonovich_integrals(path, plan, cache)
end

# A channel whose terms are identically zero has no relative error to report.
#
# This is not hypothetical: the blade page's §7.1 absorbed-gauge control is exactly this
# case. The gust residual there is 1.9e-17 against a term scale of zero, because under the
# absorbed gauge the channel's contribution is structurally absent rather than small.
# Dividing would turn the page's one clean positive control into a NaN and report it as a
# failure.
#
# So: zero over zero is zero (nothing asserted, nothing violated), and non-zero over zero is
# `Inf` (something violated an equation with no terms in it, which is a genuine defect and
# must not be silently swallowed).
function _safe_relative(value::Real, scale::Real)
    scale > 0 && return Float64(value) / Float64(scale)
    return value > 0 ? Inf : 0.0
end

"""
    nan_median(values) -> Float64

The median of `values` (the mean of the two middle entries at even length), `NaN` when
`values` is empty. Local rather than a `Statistics` dependency. `NaN` entries are skipped (a blown-up sample does not
shift the median); the result is `NaN` when every entry is.
"""
function nan_median(values)
    sorted = sort(filter(!isnan, collect(values)))                 # audit row 20: NaN skipped, as the name says
    isempty(sorted) && return NaN
    n = length(sorted)
    return isodd(n) ? sorted[(n + 1) ÷ 2] :
           0.5 * (sorted[n ÷ 2] + sorted[n ÷ 2 + 1])
end

# The whole of `z`, external block included. `z[ROM+1:NVAR]` holds the prescribed
# external coordinates, and leaving them at zero silences every residual term that
# carries one -- the transport of `W` along the external reduced rows and every force
# term of nonzero external multiplicity would go untested. They are polynomial
# arguments like any other, so the invariance identity holds at each of them
# independently and sampling them only strengthens the check.
#
# Real and imaginary parts are drawn separately at `amplitude / sqrt(2)`, so `|z_j|` is
# `O(amplitude)`. No conjugate relation is imposed between coordinates: the residual is
# a polynomial identity in each one separately, so a sample off the real slice is a
# legitimate evaluation point and a stronger one.
function _sample_stochastic_point!(
        z::AbstractVector,
        amplitude::Real,
        rng::AbstractRNG
)
    scale = Float64(amplitude) / sqrt(2.0)
    for j in eachindex(z)
        z[j] = complex(scale * randn(rng), scale * randn(rng))
    end
    return z
end

# The graded point: the same
# draw, then coordinate `j` scaled by `amplitude^(weights[j] − 1)`, so `|z_j| = O(amplitude^weights[j])`.
# A `MasterSet` chart truncates `q` at degree one under the weight `p` (`master_set_coordinate_weights`):
# drawn at the `z` amplitude its `O(|q|²)` terms — outside the chart by construction — show up as a
# residual that is the sampler's, not the chart's. Weight-one
# coordinates are left untouched, so all-ones weights are the unweighted draw bit for bit. The draw
# order is unchanged (the scaling happens after it), so charts sampled with and without weights see
# the same random numbers.
function _sample_stochastic_point!(
        z::AbstractVector,
        amplitude::Real,
        rng::AbstractRNG,
        weights::Nothing
)
    return _sample_stochastic_point!(z, amplitude, rng)
end

function _sample_stochastic_point!(
        z::AbstractVector,
        amplitude::Real,
        rng::AbstractRNG,
        weights::AbstractVector{<:Integer}
)
    _sample_stochastic_point!(z, amplitude, rng)
    for j in eachindex(z)
        weights[j] == 1 || (z[j] *= amplitude^(weights[j] - 1))
    end
    return z
end

function _validated_coordinate_weights(weights, nvar::Int)
    weights === nothing && return nothing
    weights isa AbstractVector{<:Integer} || throw(ArgumentError(
        "`coordinate_weights` must be nothing or one positive integer per reduced coordinate " *
        "(z…, q…, external…); got $(typeof(weights))."))
    length(weights) == nvar || throw(DimensionMismatch(
        "`coordinate_weights` has $(length(weights)) entries for $nvar reduced coordinates."))
    all(>=(1), weights) || throw(ArgumentError(
        "`coordinate_weights` must be positive; got $(collect(weights))."))
    return collect(Int, weights)
end

"""
    ResidualScales(; window, amplitudes, label = "")

The **physical** scales an invariance residual is sampled at: a time `window` in the
model's own seconds, and an `amplitudes` ladder in the model's own `|z|`.

# Why this exists rather than two more keywords

The sampler's defaults -- `|z|` up to 0.5 and a path horizon of one second -- are the
scales of the analytic fixtures the metric was built and pinned on, where every coordinate
is dimensionless and `O(1)`. On a model carrying physical units they are not a default but
a choice, and a silently wrong one. The turbine blade is the worked example: at `|z| = 0.5`
the linear coefficient puts the tip 27 % of a blade length from equilibrium, no expansion
about the equilibrium means anything there, and the residual reported is 1e43. A reader
shown that number concludes the solver is broken. It is the ladder that is wrong.

`window` is a **time**, and it is converted where the sampler needs it. The sampled path
horizon is `path_amplitude^w₀` (`w₀` the time letter's weight, 2 by default) -- `_sample_increments` puts
`dt = amplitude^w₀ / path_steps` on the drift row over `path_steps` steps -- so sampling a window `h` means
`path_amplitude = sqrt(h)` under the default grading.
Callers were doing that arithmetic at the call site, differently, or not at all.

`label` is carried so that a log line can name the scale it measured at ("the 10 ms ROM
window" rather than "path amplitude 0.1") and is never read by the sampler.

```julia
scales = ResidualScales(;
    window = 10.0e-3,                       # the window a restart would use
    amplitudes = [1e-3, 3e-4, 1e-4, 3e-5],  # in the model's own |z|
    label = "ROM window")
```
"""
struct ResidualScales
    window::Float64
    amplitudes::Vector{Float64}
    label::String
end

function ResidualScales(;
        window::Real,
        amplitudes::AbstractVector{<:Real},
        label::AbstractString = ""
)
    # Validated at construction, because the alternative is a `DomainError` out of `sqrt`
    # several frames into a sweep that has already spent minutes.
    window > 0 || throw(ArgumentError(
        "`window` is a time and must be positive; got $window."))
    isempty(amplitudes) && throw(ArgumentError(
        "`amplitudes` is empty. A residual scan needs at least one amplitude, and a " *
        "slope needs two."))
    all(a -> a > 0, amplitudes) || throw(ArgumentError(
        "Every amplitude must be positive; got $(collect(amplitudes))."))
    return ResidualScales(Float64(window), collect(Float64, amplitudes), String(label))
end

# One rule, in one place. `scales` and a hand-passed `path_amplitude` are two answers to
# the same question, and silently preferring one is how a page comes to report a window it
# did not sample. Reject the pair instead of ranking them.
function _resolve_path(scales::Union{Nothing, ResidualScales},
        path_amplitude::Union{Nothing, Real})
    scales === nothing && return path_amplitude
    path_amplitude === nothing || throw(ArgumentError(
        "Both `scales` and `path_amplitude` were given. `scales` sets the path from its " *
        "`window` (path_amplitude = sqrt(window) = $(sqrt(scales.window))); passing " *
        "`path_amplitude = $path_amplitude` beside it asks for two different windows. " *
        "Pass one."))
    return sqrt(scales.window)                 # the path amplitude that samples the window: the horizon is `path^2`
end
