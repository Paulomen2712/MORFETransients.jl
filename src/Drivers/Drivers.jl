"""
Module `Drivers` -- increment sources for the streaming Chen recurrence.

`StratonovichPolynomials.iterated_stratonovich_integrals!` consumes a driving
path one step at a time, through a callable

    generator!(increments, step)

which must fill `increments[1:noise_count+1]` for `step in 1:n_steps`. Index 1
is the drift channel (letter `0`, whose increment **is** `dt`) and index `k + 1`
is noise letter `k` -- the same layout as the rows of the matrix entry point.

That signature is the whole interface. This module exports **factory functions
returning closures**, not generator types: a closure is a struct with exactly
the captured fields, is equally type-stable, and specialises identically at the
call site, so a wrapper type around a callable buys nothing and costs a name a
caller has to learn. A user-supplied generator therefore needs no type at all --

    generator! = function (increments, step)
        ...
    end

-- and passing one is the same thing as passing `brownian_increments(dt)`.

This module is deliberately separate from `StratonovichPolynomials`, whose job
is the Chen recurrence and which should know nothing about probability
distributions; the dependency points one way. For the same reason a driving
path is **not** attached to a model: a model does not own the distribution of
the path that drives it, and coupling the two would make it impossible to run
one model against several drivers, which is the point of the interface.

`dt` is deliberately absent from the generator signature. It is not used
anywhere in the recurrence -- it enters solely through the increments
themselves, as the drift channel's increment and through a Brownian channel's
`sqrt(dt)` scale. Passing it separately would create two sources of truth for
the step size and invite them to disagree; a generator that needs it closes
over it.

# Prescribed paths versus deterministic forces

The two differ by an evaluation point, and getting it wrong is silent, so they
are separate entry points rather than one with a flag:

- a **prescribed path** `x(t)` supplies the exact difference
  `dx_n = x(t_n) - x(t_{n-1})` -- [`path_increments`](@ref);
- a **deterministic force** `f(t) dt` supplies the midpoint approximation
  `f(t_{n-1/2}) dt` -- [`force_increments`](@ref), and the named wrappers
  around it.

The choice is about what is prescribed, not about accuracy: the difference is
exact and the midpoint rule is second-order, so both are second order in `dt`
at level 1.

# Refinement in `dt` plateaus at second order

The reconstructed signature is capped at second order however exact the level-1
increments are. The recurrence rebuilds each step as a straight segment -- the
Wong-Zakai reading of the driving path -- and that reconstruction is itself
`O(dt^2)` wrong at level 2 and above, whatever was fed in at level 1. So a
`dt`-refinement study converges at order two and then stops, and the plateau is
this reconstruction rather than the solver's word truncation. Refining `dt`
past the point where the two errors meet sharpens nothing.

# A deterministic force occupies a noise letter

Every generator here writes into a **noise** channel, and a noise letter costs
1 in the default grading -- the Wiener cost, for an increment that is
`O(sqrt(dt))`. A force and a prescribed path are of bounded variation: their
increment is `O(dt)`, the drift letter's size, so their letter costs 2. Solve
with `letter_weights` carrying a 2 on that channel -- it is a keyword of
`solve_cohomological_problem`, and channels may be mixed. Left at the default
the word degree no longer names the order the truncation resolves, and the
a-posteriori convergence rate stops matching it.
"""
module Drivers

using Random: AbstractRNG, default_rng

export brownian_increments,
       stored_increments,
       path_increments,
       force_increments,
       harmonic_force_increments,
       step_force_increments,
       gaussian_force_increments,
       rectangular_force_increments,
       triangular_force_increments

"""
    brownian_increments(dt; rng = Random.default_rng())

A driving-increment generator for standard Brownian motion on every noise
channel: the drift channel receives `dt` and noise letter `k` receives
`sqrt(dt) * N(0, 1)`.

The `rng` is explicit and captured, because seeded reproducibility is not
optional here -- the examples validate against stored reference data.

The generator ignores `step`: successive draws come from the captured `rng`, so
one generator drives one trajectory. Build a fresh one (or reseed) per sample.
A sampler that must be a function *of* the step -- quasi-Monte-Carlo, an
antithetic partner, a recorded profile -- uses the `step` argument instead;
see [`stored_increments`](@ref) for the simplest such case.
"""
function brownian_increments(dt::Real; rng::AbstractRNG = default_rng())
    dt >= 0 ||
        throw(ArgumentError("The time step must be non-negative; got $dt."))
    step_size = float(dt)
    scale = sqrt(step_size)
    return @inline function (increments, step)
        T = eltype(increments)
        @inbounds increments[1] = step_size
        @inbounds for channel in 2:length(increments)
            increments[channel] = scale * randn(rng, T)
        end
        return nothing
    end
end

"""
    stored_increments(increments)

Replay a precomputed `channel x step` increment matrix. Column `step` holds the
increments for that step, so row 1 is the drift channel and row `k + 1` is
noise letter `k`.

This is the degenerate generator -- the increments are already known -- and it
is what to reach for when the driving path comes from outside Julia, such as
the reference increments the stochastic examples read from HDF5. Note it takes
**increments**, not path samples; for a sampled path use the matrix method of
`iterated_stratonovich_integrals!`, which differences it for you.

Both bounds are checked per call. The read is `@inbounds`, and the generator
cannot see the caller's `noise_count` at construction, so without them an
out-of-range `step` is not an exception but an out-of-bounds read of arbitrary
memory -- and the resulting signatures are silently wrong.
"""
function stored_increments(stored::AbstractMatrix)
    return @inline function (increments, step)
        size(stored, 1) >= length(increments) || throw(DimensionMismatch(
            "Stored increments have $(size(stored, 1)) channels; the " *
            "recurrence asked for $(length(increments))."))
        1 <= step <= size(stored, 2) || throw(BoundsError(stored, (:, step)))
        @inbounds for channel in eachindex(increments)
            increments[channel] = stored[channel, step]
        end
        return nothing
    end
end

# Zero every channel but the drift one, which always carries `dt`. Shared by
# the two single-channel sources below.
@inline function _fill_drift_only!(increments, step_size)
    T = eltype(increments)
    @inbounds increments[1] = step_size
    @inbounds for channel in 2:length(increments)
        increments[channel] = zero(T)
    end
    return nothing
end

@inline function _checked_step_size(dt::Real)
    dt >= 0 ||
        throw(ArgumentError("The time step must be non-negative; got $dt."))
    return float(dt)
end

@inline function _checked_channel(channel::Integer)
    channel >= 1 || throw(ArgumentError(
        "`channel` is a noise letter and must be at least 1; got $channel. " *
        "Letter `k` is written to index `k + 1`; index 1 is the drift " *
        "channel and always carries `dt`."))
    return Int(channel)
end

# Per call rather than at construction: the generator does not learn the
# recurrence's `noise_count` until it is called. Guards the `@inbounds` write
# below, where a channel above the plan's `noise_count` would otherwise write
# past the end of `cache.increments`.
@inline function _checked_noise_index(noise_index::Int, increments)
    noise_index <= length(increments) || throw(DimensionMismatch(
        "The generator drives noise letter $(noise_index - 1), but the " *
        "recurrence supplied only $(length(increments) - 1) noise channels."))
    return noise_index
end

"""
    path_increments(dt, path; channel = 1)

Drive noise letter `channel` with the **exact** differences of a prescribed
path `x(t)`: step `n` receives `x(n dt) - x((n-1) dt)`. Every other noise
channel gets zero and the drift channel gets `dt`.

Use this when the driving signal is a path -- something whose *values* are
prescribed. For a force, whose *rate* is prescribed, use
[`force_increments`](@ref), which evaluates at the midpoint instead. The two
differ by an evaluation point and there is no way to tell them apart from the
increments alone, which is why they are separate functions.

`path` is evaluated twice per step rather than carrying the previous value
forward, which keeps the generator a pure function of `step`: it may then be
replayed, run out of order, or reused across trajectories.

`channel` is checked against the recurrence's channel count on every call, for
the reason [`stored_increments`](@ref) checks its bounds: the write is
`@inbounds` and the count is not known at construction.
"""
function path_increments(dt::Real, path; channel::Integer = 1)
    step_size = _checked_step_size(dt)
    noise_index = _checked_channel(channel) + 1
    return @inline function (increments, step)
        _checked_noise_index(noise_index, increments)
        _fill_drift_only!(increments, step_size)
        T = eltype(increments)
        previous = path((step - 1) * step_size)
        current = path(step * step_size)
        @inbounds increments[noise_index] = T(current - previous)
        return nothing
    end
end

"""
    force_increments(dt, force; channel = 1)

Drive noise letter `channel` with a deterministic force `f(t)`, contributing
`f(t_{n-1/2}) dt` on step `n`. Every other noise channel gets zero and the
drift channel gets `dt`.

The midpoint is the point: over one step the exact contribution is
`integral f(t) dt`, and the midpoint rule is the second-order-accurate reading
of it, whereas the rectangle rule `f(t_n) dt` is the first-order one. When the
*path* `x(t)` is prescribed rather than the force, use [`path_increments`](@ref),
which returns its exact increments `x(t_n) - x(t_{n-1})`.

The force is of bounded variation, so the noise letter it drives costs 2 rather
than the 1 a Wiener channel costs: solve with `letter_weights` carrying a 2 on
`channel` — it is a keyword of `solve_cohomological_problem`. Left at the
default, the word degree stops naming the order the truncation resolves; the
module docstring has the argument.

`channel` is checked against the recurrence's channel count on every call, and
the named wrappers below inherit that check with it.
"""
function force_increments(dt::Real, force; channel::Integer = 1)
    step_size = _checked_step_size(dt)
    noise_index = _checked_channel(channel) + 1
    return @inline function (increments, step)
        _checked_noise_index(noise_index, increments)
        _fill_drift_only!(increments, step_size)
        T = eltype(increments)
        midpoint = (step - one(step) / 2) * step_size
        @inbounds increments[noise_index] = T(force(midpoint) * step_size)
        return nothing
    end
end

@doc raw"""
    force_increments(grid::AbstractVector, force; channel = 1)

The same midpoint rule as [`force_increments`](@ref), on a **non-uniform time grid**.

`grid` holds the `n_steps + 1` step boundaries `t_0 < t_1 < … < t_n`. Step `i` spans
`[t_{i-1}, t_i]`, so the drift channel receives that step's own width `t_i - t_{i-1}` and the
noise letter receives `f((t_{i-1} + t_i)/2) * (t_i - t_{i-1})`. The uniform method is the
special case of this one and is kept because it needs no allocation and no lookup.

# Why a grid method exists

A tall, narrow pulse is the case a uniform grid cannot serve at any affordable cost. The
midpoint rule reads the force **once per step**, so a pulse narrower than a few steps has its
*area* set by wherever the midpoint happens to fall -- the driver is then quietly not the
driver its name says, which is the failure
`examples/common/Drivers.jl`'s `gauss_narrow_steps` exists to report. Resolving it uniformly
means paying that step size over the whole record, and the record is mostly quiescent.

A grid refined around the pulse pays the fine step only where the force is moving. Nothing
downstream needs to change to accept it: the signature machinery integrates increments and
never assumes they came from equal steps, and `\int f\,dt` over a refined step is the same
integral. Only the generators, which had the step size baked in, did.

**The grid must be strictly increasing.** A zero-width step contributes nothing and a
negative one integrates backwards; both are far easier to catch here than to diagnose in a
signature.
"""
function force_increments(grid::AbstractVector{<:Real}, force; channel::Integer = 1)
    length(grid) >= 2 || throw(ArgumentError(
        "A time grid needs at least two boundaries; got $(length(grid))."))
    nodes = collect(float.(grid))
    for i in 2:length(nodes)
        nodes[i] > nodes[i - 1] || throw(ArgumentError(
            "The time grid must be strictly increasing; entry $i is " *
            "$(nodes[i]) after $(nodes[i - 1])."))
    end
    noise_index = _checked_channel(channel) + 1
    return @inline function (increments, step)
        _checked_noise_index(noise_index, increments)
        (1 <= step <= length(nodes) - 1) || throw(BoundsError(nodes, step))
        @inbounds left = nodes[step]
        @inbounds right = nodes[step + 1]
        width = right - left
        _fill_drift_only!(increments, width)
        T = eltype(increments)
        @inbounds increments[noise_index] = T(force((left + right) / 2) * width)
        return nothing
    end
end

# the method on a non-uniform time grid (documented with the uniform one below)
function gaussian_force_increments(
        grid::AbstractVector{<:Real},
        amplitude::Real,
        center::Real,
        width::Real;
        channel::Integer = 1
)
    width > 0 ||
        throw(ArgumentError("The Gaussian width must be positive; got $width."))
    return force_increments(
        grid,
        t -> amplitude * exp(-0.5 * ((t - center) / width)^2);
        channel = channel
    )
end

"""
    harmonic_force_increments(dt, amplitude, frequency; phase = 0, channel = 1)

`f(t) = amplitude * sin(frequency * t + phase)`, through
[`force_increments`](@ref). `frequency` is angular.
"""
function harmonic_force_increments(
        dt::Real,
        amplitude::Real,
        frequency::Real;
        phase::Real = 0,
        channel::Integer = 1
)
    return force_increments(
        dt, t -> amplitude * sin(frequency * t + phase); channel = channel)
end

"""
    step_force_increments(dt, amplitude; onset = 0, channel = 1)

A Heaviside step: `f(t) = amplitude` for `t >= onset` and zero before, through
[`force_increments`](@ref).

Sampled at the step midpoint, so `onset` falling inside a step puts the whole
step on one side of the discontinuity rather than splitting it -- the same
first-order treatment the midpoint rule gives any jump.
"""
function step_force_increments(
        dt::Real,
        amplitude::Real;
        onset::Real = 0,
        channel::Integer = 1
)
    return force_increments(
        dt, t -> t >= onset ? amplitude : zero(amplitude); channel = channel)
end

"""
    gaussian_force_increments(dt, amplitude, center, width; channel = 1)
    gaussian_force_increments(grid::AbstractVector, amplitude, center, width; channel = 1)

A Gaussian force pulse, on a uniform step `dt` or on a non-uniform time `grid`,
`f(t) = amplitude * exp(-0.5 * ((t - center) / width)^2)`, through
[`force_increments`](@ref). `width` must be positive.
"""
function gaussian_force_increments(
        dt::Real,
        amplitude::Real,
        center::Real,
        width::Real;
        channel::Integer = 1
)
    width > 0 ||
        throw(ArgumentError("The Gaussian width must be positive; got $width."))
    return force_increments(
        dt,
        t -> amplitude * exp(-0.5 * ((t - center) / width)^2);
        channel = channel
    )
end

"""
    rectangular_force_increments(
        dt, amplitude, onset, duration; channel = 1)

A rectangular force pulse equal to `amplitude` on the half-open interval
`onset <= t < onset + duration` and zero elsewhere, through
[`force_increments`](@ref). `duration` must be positive.
"""
function rectangular_force_increments(
        dt::Real,
        amplitude::Real,
        onset::Real,
        duration::Real;
        channel::Integer = 1
)
    duration > 0 || throw(ArgumentError(
        "The rectangular-pulse duration must be positive; got $duration."))
    stop = onset + duration
    return force_increments(
        dt,
        t -> onset <= t < stop ? amplitude : zero(amplitude);
        channel = channel
    )
end

"""
    triangular_force_increments(dt, amplitude, period; channel = 1)

A zero-mean triangle wave of peak `amplitude` and the given `period`, through
[`force_increments`](@ref). It starts at zero, peaks at `period / 4`, and
returns through zero at `period / 2`.
"""
function triangular_force_increments(
        dt::Real,
        amplitude::Real,
        period::Real;
        channel::Integer = 1
)
    period > 0 ||
        throw(ArgumentError("The period must be positive; got $period."))
    quarter = period / 4
    half = period / 2
    slope = 4 * amplitude / period
    return force_increments(
        dt,
        t -> amplitude - slope * abs(mod(t + quarter, period) - half);
        channel = channel
    )
end

end # module
