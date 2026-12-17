"""
Module `FigureMetrics` — the numbers the example pages draw and print:
the matched-increment error
(`IncrementStream`, `pathwise_error`), the R1 relative error and its per-mode split
(`relative_error`, `modal_split`), the ensemble summary, the R8 knob table, the Welch spectra and
the stochastic backbone (`Spectra`), and the R5 amplitude map (`Amplitude`). The package keeps
the invariance residual and its samplers, the ensemble metrics, the controls and the
slave-mediated shift.

**Plots-free on purpose.** The figure builders (`Figures.jl`) draw what this module computes,
and the package suite (`test/`, which has no Plots) still asserts every number here by including
this file directly — a figure builder that computes a number is a defect, and a number no test
reaches is one nobody can check.
"""
module FigureMetrics

using LinearAlgebra
using Printf
using Random: AbstractRNG, default_rng
using MORFETransients
using MORFETransientsWords
using MORFETransientsWords: StochasticParametrisation, word_set, coefficients
import MORFETransientsWords           # the module name, for the qualified names below
# the one quantile, the ensemble metrics' own (`src/StochasticMetrics/EnsembleMetrics.jl`)
using MORFETransientsWords.WordValidation: _quantile

export IncrementStream, PathwiseError, pathwise_error, ensemble_summary, cubic_linear_ratio,
       RelativeError, relative_error, modal_split, print_knob_table,
       SpectralEstimate, bins_across, log_scatter, hann, welch_spectrum, ou_spectrum,
       EnsemblePSD, ensemble_psd, BackbonePoint, StochasticBackbone, stochastic_backbone,
       analytic_linear_psd, acceptance, peak_shift, transfer_scatter,
       AmplitudeMap, amplitude_map, physical_amplitude

# ---------------------------------------------------------------------------
# The figure metrics
# ---------------------------------------------------------------------------
#
# What a figure is allowed to draw, as against `StochasticMetrics.jl`'s residual
# at one point and `ResidualSampling.jl`'s where the sample points come from.
#
# **A figure builder that computes a number is a defect.** Everything a figure in
# `examples/` draws is computed here and asserted in `test/` without rendering anything.
# That is the rule that keeps the pages thin, and — more importantly — it is what makes
# every printed number checkable by a test rather than only by looking at a plot.
#
# Five metrics, and one of them is load-bearing in a way the others are not.
# `pathwise_error` is the primary validation quantity, and it *owns* the
# matched-increment precondition: two independently seeded increment streams produce a
# plausible-looking error that is really the distance between two unrelated
# realisations, and no reviewer can see the difference in a figure. So the precondition
# is enforced at the type level rather than checked by hand — see `IncrementStream`.

"""
    IncrementStream(increments; label = "")

A driving-increment matrix, tagged with an identity, so that two trajectories can be
asserted to have come from the **same realisation** rather than trusted to have.

`increments` is `(channels, n_steps)`: row 1 is `dt` and row `ℓ + 1` is Brownian letter
`ℓ`, the same convention `integrate_reduced!` and `propagate_coefficients!` take.

# Why this type exists at all

Anti-cheat rule 2 — the ROM and the FOM share increments — is the rule most likely to be
broken by accident, and the accident is silent. Add an ensemble loop that reseeds inside
it rather than outside, and every error curve in the figure set becomes the distance
between two unrelated Brownian paths: larger than the truth, smooth, plausible, and
converging to a nonzero constant that reads exactly like a truncation floor.

Passing raw matrices around cannot prevent that, because two different matrices are a
perfectly ordinary thing to have. What prevents it is [`pathwise_error`](@ref) refusing
anything but a shared `IncrementStream`, compared by **object identity** — `===` on the
wrapped array, not `==` on its contents. Identity rather than equality is deliberate:
two streams that happen to hold equal numbers because a seed was reused are still two
draws, and a metric that accepted them would be asserting something it had not checked.

`label` is carried only to make the error message name the two streams.
"""
struct IncrementStream{M <: AbstractMatrix}
    increments::M
    label::String
end

function IncrementStream(increments::AbstractMatrix; label::AbstractString = "")
    IncrementStream{typeof(increments)}(increments, String(label))
end

Base.size(stream::IncrementStream) = size(stream.increments)
n_steps(stream::IncrementStream) = size(stream.increments, 2)
n_channels(stream::IncrementStream) = size(stream.increments, 1)

# Identity, not equality. See the docstring: equal contents from two draws is still two
# draws, and this is the whole enforcement mechanism.
same_stream(a::IncrementStream, b::IncrementStream) = a.increments === b.increments

"""
    PathwiseError

What one realisation's pathwise comparison against the full-order model produced.

| Field | Meaning |
|:--|:--|
| `e2` | `E₂ = [∫‖X_ROM − X_FOM‖²dt / ∫‖X_FOM‖²dt]^{1/2}` |
| `einf` | `E∞ = maxₜ‖ΔX‖ / maxₜ‖X_FOM‖` |
| `numerator_2`, `denominator_2` | the two integrals, unnormalised |

Both are **ratios**, which is why [`ensemble_summary`](@ref) reports a median and a
quantile band rather than a mean: the sample mean of a ratio is set by whichever
realisation happened to have the smallest denominator.
"""
struct PathwiseError
    e2::Float64
    einf::Float64
    numerator_2::Float64
    denominator_2::Float64
end

@doc raw"""
    pathwise_error(rom_states, fom_states, dt, rom_stream, fom_stream) -> PathwiseError

Same-realisation pathwise error of a reduced trajectory against the full-order one.

```math
E_2 = \left[\frac{\int_0^T \|X_{\mathrm{ROM}} - X_{\mathrm{FOM}}\|^2 dt}
                 {\int_0^T \|X_{\mathrm{FOM}}\|^2 dt}\right]^{1/2},
\qquad
E_\infty = \frac{\max_t \|X_{\mathrm{ROM}}(t) - X_{\mathrm{FOM}}(t)\|}
                {\max_t \|X_{\mathrm{FOM}}(t)\|}
```

`rom_states` and `fom_states` are `(dimension, n_samples)` or
`(dimension, order, n_samples)`; the leading axes are flattened and the last one is
time. The time integrals are trapezoidal on a uniform `dt`.

# This function throws rather than computing a plausible number

`rom_stream` and `fom_stream` must be **the same** [`IncrementStream`](@ref) object.
If they are not, this throws, and it throws even when the two carry numerically equal
increments — see that type's docstring for why identity is the right test.

The reason is that the failure it prevents has no symptom. Two independently seeded
streams give an `E₂` that is smooth in `t`, larger than the truth, and flat in the word
level `L`: it looks exactly like a converged truncation floor, and every figure drawn
from it is wrong in a way that a reviewer reading the plot cannot detect. Making the
precondition a type makes the mistake unrepresentable instead of reviewable (T31).

The other half of T31: on a zero-noise collapse, where the ROM reproduces the FOM
exactly, this returns `0` exactly rather than a small number — there is no tolerance
anywhere in the computation.
"""
function pathwise_error(
        rom_states::AbstractArray,
        fom_states::AbstractArray,
        dt::Real,
        rom_stream::IncrementStream,
        fom_stream::IncrementStream
)
    same_stream(rom_stream, fom_stream) || throw(ArgumentError(
        "`pathwise_error` was given two different increment streams — " *
        "'$(rom_stream.label)' for the reduced trajectory and " *
        "'$(fom_stream.label)' for the full-order one. The pathwise error is a " *
        "same-realisation quantity: driven by two draws it measures the distance " *
        "between two unrelated Brownian paths, which is smooth, larger than the " *
        "truth, and flat in the word level — indistinguishable in a figure from a " *
        "converged truncation floor. Drive both propagators from one stream. " *
        "(The test is object identity, not equality: two streams holding equal " *
        "numbers because a seed was reused are still two draws.)"))

    rom = _as_time_matrix(rom_states, "rom_states")
    fom = _as_time_matrix(fom_states, "fom_states")
    size(rom) == size(fom) || throw(DimensionMismatch(
        "`rom_states` flattens to $(size(rom)) and `fom_states` to $(size(fom)). " *
        "They must be sampled on the same grid; if the full-order reference was run " *
        "at a finer step, subsample it onto the reduced grid before calling this."))
    n_samples = size(rom, 2)
    n_samples >= 2 || throw(ArgumentError(
        "A pathwise error needs at least two samples; got $n_samples."))

    step = Float64(dt)
    difference_squared = Vector{Float64}(undef, n_samples)
    reference_squared = Vector{Float64}(undef, n_samples)
    max_difference = 0.0
    max_reference = 0.0
    @inbounds for sample in 1:n_samples
        difference_accumulator = 0.0
        reference_accumulator = 0.0
        for component in axes(rom, 1)
            delta = abs2(rom[component, sample] - fom[component, sample])
            difference_accumulator += delta
            reference_accumulator += abs2(fom[component, sample])
        end
        difference_squared[sample] = difference_accumulator
        reference_squared[sample] = reference_accumulator
        max_difference = max(max_difference, sqrt(difference_accumulator))
        max_reference = max(max_reference, sqrt(reference_accumulator))
    end

    numerator = _trapezoid(difference_squared, step)
    denominator = _trapezoid(reference_squared, step)
    # `iszero` rather than a tolerance, so the zero-noise collapse returns exactly 0
    # and a genuinely zero reference is reported as `NaN` rather than as `Inf`.
    e2 = iszero(denominator) ? (iszero(numerator) ? 0.0 : NaN) :
         sqrt(numerator / denominator)
    einf = iszero(max_reference) ? (iszero(max_difference) ? 0.0 : NaN) :
           max_difference / max_reference
    return PathwiseError(e2, einf, numerator, denominator)
end

# Flatten every axis but the last into one component axis. `W`'s reconstructions are
# `(dimension, order, sample)` and a first-order model's are `(dimension, sample)`; the
# error is a norm over everything that is not time either way.
function _as_time_matrix(states::AbstractArray, name::AbstractString)
    ndims(states) == 2 && return states
    ndims(states) == 3 && return reshape(
        states, size(states, 1) * size(states, 2), size(states, 3))
    throw(ArgumentError(
        "`$name` has $(ndims(states)) axes; expected (dimension, n_samples) or " *
        "(dimension, order, n_samples)."))
end

function _trapezoid(values::AbstractVector{Float64}, dt::Float64)
    n = length(values)
    n < 2 && return 0.0
    total = 0.5 * (values[1] + values[n])
    @inbounds for index in 2:(n - 1)
        total += values[index]
    end
    return total * dt
end

"""
    ensemble_summary(values) -> NamedTuple

Median, inter-quartile band, mean and count of an ensemble of scalar measurements.

The band is the quartiles. It was a keyword and nothing ever passed one: the band is
read off a figure beside a median, and a band whose edges move between figures is not a
band a reader can compare across pages.

**The median is the headline and the mean is reported beside it, never instead of it.**
`E₂` is a ratio, and the sample mean of a ratio is dominated by whichever realisation
happened to have the smallest denominator — one quiet path in an ensemble of a hundred
can move the mean by an order of magnitude while moving the median not at all. That is
anti-cheat rule 12, and it is the reason this function exists rather than a `mean` call
at each site.

Non-finite entries are dropped and counted in `n_dropped`, so a band computed over
fewer realisations than were run says so instead of quietly narrowing.
"""
function ensemble_summary(values::AbstractVector{<:Real})
    finite = Float64[value for value in values if isfinite(value)]
    n_dropped = length(values) - length(finite)
    isempty(finite) && return (;
        median = NaN, lower = NaN, upper = NaN, mean = NaN,
        n = 0, n_dropped = n_dropped)
    sorted = sort(finite)
    return (;
        median = _quantile(sorted, 0.5),
        lower = _quantile(sorted, 0.25),
        upper = _quantile(sorted, 0.75),
        mean = sum(sorted) / length(sorted),
        n = length(sorted),
        n_dropped
    )
end

"""
    cubic_linear_ratio(displacements, K, kappa; dof = 1) -> Float64

The cubic restoring force over the linear one, on degree of freedom `dof`, **at the
instant the displacement vector is largest**: `kappa * |x_dof|^3 / |(K x)_dof|`, with `x`
the column of `displacements` of greatest norm.

`displacements` is `(n_dof, n_steps)` and may be complex — only its real part is read,
which is what a full-order trajectory stored in a complexified companion state needs.
Returns `NaN` when the linear force at the peak is zero, since the ratio has no value
there rather than an infinite one.

# What it is for

It is the number that says whether a rung of a sweep is a statement about a **nonlinear**
response or about a linear one, and it is read off the full-order trajectory rather than
predicted from the driver amplitude. Page 25's order sweep found its own answer through
it: at the specified 3x on the increments the ratio is 0.006–0.016, so the chain is
barely nonlinear and there is nothing on the polynomial axis for `p` to resolve — the
sweep was measuring the restart floor instead. Printing this beside every rung is what
made that visible, and it is why the metric is a precondition print rather than a result.

Read at the peak instant, not as a ratio of two maxima taken separately: those maxima can
occur at different times, and their ratio is then a number no state of the system ever
had.
"""
function cubic_linear_ratio(
        displacements::AbstractMatrix, K::AbstractMatrix, kappa::Real; dof::Integer = 1)
    x = real.(displacements)
    peak = argmax(vec(map(norm, eachcol(x))))
    at_peak = view(x, :, peak)
    linear = abs((K * at_peak)[dof])
    linear > 0 || return NaN
    return kappa * abs(at_peak[dof])^3 / linear
end

# ---------------------------------------------------------------------------
# The house rules, as functions
# ---------------------------------------------------------------------------
#
# Three of the redesign's numbered rules are arithmetic that every page was doing for
# itself, and each of the three was being done slightly differently on each page.
#
#   R1. every error is relative, with its denominator in the axis label  -> `relative_error`
#   R5. physical units on the amplitude axis                             -> `Amplitude.jl`
#   R8. the knob table closes every page                                 -> `print_knob_table`
#
# `relative_error` is deliberately *not* `pathwise_error`. That one owns the
# matched-increment precondition and refuses anything but one `IncrementStream` shared by
# both propagators, which is right for a stochastic pathwise claim and wrong for the
# deterministic driver battery, where there is no Brownian realisation to match and the two
# trajectories come from a prescribed force. Folding the two together would either weaken
# the precondition where it is load-bearing or invent one where there is nothing to
# enforce, so they stay separate and this one carries a different guarantee: identical
# sampling grids, checked, and never resampled.

"""
    RelativeError

One relative trajectory error, **with the number it was divided by**.

| Field | Meaning |
|:--|:--|
| `series` | `E(t) = ‖x_rom(t) − x_ref(t)‖ / max_t ‖x_ref(t)‖`, one entry per sample |
| `emax` | `max_t E(t)` |
| `e2` | `[∫‖x_rom − x_ref‖²dt / ∫‖x_ref‖²dt]^{1/2}` |
| `denominator` | `max_t ‖x_ref(t)‖` — the divisor of `series` and `emax` |
| `denominator_l2` | the time-RMS `[T⁻¹∫‖x_ref‖²dt]^{1/2}`, the divisor of `e2` |
| `label` | how a caller should name `denominator` on an axis |
| `norm` | `:l2` or `:linf`, the norm taken over components at fixed `t` |

The denominator is a field because an error panel that does not name its divisor is not
falsifiable: `E = 0.03` is a different claim depending on whether the reference peaked at
`10⁻³` of the blade's length or at the mesh's spectral radius, and only one of the two is
a statement about the reduced model. Printing it is one line at every call site, and
carrying it here is what makes that line possible without recomputing it.

`e2` has a **different** denominator from `emax`, which is why both are stored. A page that
labels an `E₂` axis with `max_t‖x_ref‖` has mislabelled it.
"""
struct RelativeError
    series::Vector{Float64}
    emax::Float64
    e2::Float64
    denominator::Float64
    denominator_l2::Float64
    label::String
    norm::Symbol
end

function Base.show(io::IO, ::MIME"text/plain", error::RelativeError)
    print(io, "RelativeError(", error.norm, "): Emax = ",
        round(error.emax; sigdigits = 6), ", E2 = ", round(error.e2; sigdigits = 6),
        "\n  denominator: ", error.label, " = ",
        round(error.denominator; sigdigits = 6),
        "\n  over ", length(error.series), " samples")
    return nothing
end

@doc raw"""
    relative_error(states_rom, states_ref; norm = :l2, times_rom = nothing,
                   times_ref = nothing, label = nothing) -> RelativeError

The redesign's rule R1 as one function: every error is relative, and its denominator comes
back with it.

```math
E(t) = \frac{\|x_{\mathrm{rom}}(t) - x_{\mathrm{ref}}(t)\|}{\max_t \|x_{\mathrm{ref}}(t)\|},
\qquad
E_{\max} = \max_t E(t),
\qquad
E_2 = \left[\frac{\int \|x_{\mathrm{rom}} - x_{\mathrm{ref}}\|^2 dt}
                 {\int \|x_{\mathrm{ref}}\|^2 dt}\right]^{1/2}
```

`states_rom` and `states_ref` are `(dimension, n_samples)` or
`(dimension, order, n_samples)`; every axis but the last is flattened, and the last one is
time. `norm` is the norm taken over the flattened components at fixed `t`: `:l2` (the
Euclidean norm, and the definition above) or `:linf`.

`E₂` needs no `Δt` argument. It is a ratio of two trapezoid sums on **one** uniform grid, so
the step cancels exactly; asking for it would be asking for a number that cannot change the
answer and can be given wrong.

# It refuses rather than resamples

Different sample counts throw, and so do different time vectors when both are supplied.
Interpolating a reference onto a reduced model's grid inside a metric hides which grid the
number belongs to and silently converts a sampling difference into an error: the caller
that wants a subsampled reference must say so at its own call site, where the choice is
visible. This is the same rule `pathwise_error` states for a finer full-order step.

Nothing here is seeded and nothing here draws: the two trajectories are the caller's, and
whatever realisation produced them is the caller's to name.
"""
function relative_error(
        states_rom::AbstractArray,
        states_ref::AbstractArray;
        norm::Symbol = :l2,
        times_rom::Union{Nothing, AbstractVector} = nothing,
        times_ref::Union{Nothing, AbstractVector} = nothing,
        label::Union{Nothing, AbstractString} = nothing
)
    norm in (:l2, :linf) || throw(ArgumentError(
        "`norm` is $(repr(norm)); the two defined norms over components are `:l2` " *
        "(the Euclidean norm of rule R1) and `:linf`."))

    rom = _as_time_matrix(states_rom, "states_rom")
    reference = _as_time_matrix(states_ref, "states_ref")
    size(rom) == size(reference) || throw(DimensionMismatch(
        "`states_rom` flattens to $(size(rom)) and `states_ref` to $(size(reference)). " *
        "A relative error is taken sample by sample on one grid and this function does " *
        "not resample: subsample the finer trajectory at the call site, where the " *
        "choice of grid is visible, rather than inside a metric."))
    n_samples = size(rom, 2)
    n_samples >= 2 || throw(ArgumentError(
        "A trajectory error needs at least two samples; got $n_samples."))

    if times_rom !== nothing && times_ref !== nothing
        length(times_rom) == n_samples || throw(DimensionMismatch(
            "`times_rom` has $(length(times_rom)) entries against $n_samples samples."))
        length(times_ref) == n_samples || throw(DimensionMismatch(
            "`times_ref` has $(length(times_ref)) entries against $n_samples samples."))
        times_rom == times_ref || throw(ArgumentError(
            "`times_rom` and `times_ref` are different time grids. A relative error " *
            "compares two trajectories at matched times; this function refuses to " *
            "resample one onto the other, because an interpolation performed inside a " *
            "metric is a sampling difference reported as a model error."))
    end

    difference_size = Vector{Float64}(undef, n_samples)
    reference_size = Vector{Float64}(undef, n_samples)
    @inbounds for sample in 1:n_samples
        difference = 0.0
        magnitude = 0.0
        if norm === :l2
            for component in axes(rom, 1)
                difference += abs2(rom[component, sample] - reference[component, sample])
                magnitude += abs2(reference[component, sample])
            end
            difference = sqrt(difference)
            magnitude = sqrt(magnitude)
        else
            for component in axes(rom, 1)
                difference = max(difference,
                    abs(rom[component, sample] - reference[component, sample]))
                magnitude = max(magnitude, abs(reference[component, sample]))
            end
        end
        difference_size[sample] = difference
        reference_size[sample] = magnitude
    end

    denominator = maximum(reference_size)
    # `iszero` rather than a tolerance: a reduced model that reproduces the reference
    # exactly returns exactly zero, and a reference that is identically zero is reported
    # as `NaN` rather than as a plausible `Inf`.
    series = if iszero(denominator)
        [iszero(gap) ? 0.0 : NaN for gap in difference_size]
    else
        difference_size ./ denominator
    end
    emax = maximum(series)

    # `Δt` is the same in both trapezoid sums and cancels, so it is taken as one; dividing
    # the reference sum by the record's `n − 1` steps turns what is left into the
    # **time-RMS** of `‖x_ref‖`, which is a number in the state's own units rather than one
    # that grows with the sample count.
    numerator_2 = _trapezoid([abs2(gap) for gap in difference_size], 1.0)
    denominator_2 = _trapezoid([abs2(size) for size in reference_size], 1.0)
    e2 = iszero(denominator_2) ? (iszero(numerator_2) ? 0.0 : NaN) :
         sqrt(numerator_2 / denominator_2)

    axis_label = label === nothing ?
                 (norm === :l2 ? "max_t ‖x_ref(t)‖₂" : "max_t ‖x_ref(t)‖∞") :
                 String(label)
    return RelativeError(series, emax, e2, denominator,
        sqrt(denominator_2 / (n_samples - 1)), axis_label, norm)
end

@doc raw"""
    modal_split(states_rom, states_ref, left_modes, B; eigenvalues = nothing,
                ranks = nothing) -> Vector{NamedTuple}

The per-mode error split: the same trajectory error as [`relative_error`](@ref), taken one
modal coordinate at a time.

```math
q(t) = X^{H} B_1 x(t), \qquad
\varepsilon_j = \frac{\max_t |q^{\mathrm{rom}}_j(t) - q^{\mathrm{ref}}_j(t)|}
                     {\max_t |q^{\mathrm{ref}}_j(t)|}
```

`left_modes` is `X`, the matrix whose columns are the left eigenvectors **in the order the
caller wants the rows reported in**; `B` is the pencil's mass-side operator `B₁`. Ordering
is the caller's because the natural order is a sort of the caller's own eigenvalues, and a
metric that re-sorted would report row 3 of something other than what the page's `|λ|`
column names.

Each entry is `(; rank, eigenvalue_modulus, max_reference, max_reduced, relative_error)`.
`max_reference` is the **denominator** of `relative_error` on that row — rule R1 applied per
mode, so a bar chart can print what each bar was divided by.

# Why this is the diagnosis and not a diagnostic

A trajectory error is one number and every axis of the model can produce it. Split by mode
it stops being one number: retained pairs tracked to a fraction of a percent beside slaved
pairs at `ε ≈ 1` is not a truncation that a higher order would move — `ε = 1` on a mode is
"predicting zero" on that mode, and a coordinate the reduction never carried is the only
thing that predicts zero at every order. That is the reading the knob table's first row
turns into a knob.

`eigenvalues` is optional; when it is `nothing` the `eigenvalue_modulus` field is `NaN`, so
a caller without a spectrum still gets the split rather than an error. `ranks` selects and
orders the reported rows and defaults to every column of `left_modes` — a caller comparing
conjugate pairs passes `1:2:11` and gets six rows, one per pair.
"""
function modal_split(
        states_rom::AbstractArray,
        states_ref::AbstractArray,
        left_modes::AbstractMatrix,
        B::AbstractMatrix;
        eigenvalues::Union{Nothing, AbstractVector} = nothing,
        ranks::Union{Nothing, AbstractVector{<:Integer}} = nothing
)
    rom = _as_time_matrix(states_rom, "states_rom")
    reference = _as_time_matrix(states_ref, "states_ref")
    size(rom) == size(reference) || throw(DimensionMismatch(
        "`states_rom` flattens to $(size(rom)) and `states_ref` to $(size(reference)); " *
        "a per-mode split is taken sample by sample on one grid."))
    size(B, 2) == size(rom, 1) || throw(DimensionMismatch(
        "`B` is $(size(B)) and the flattened states have $(size(rom, 1)) rows. The " *
        "projection is `X' * B * x`, so `B`'s second axis is the state dimension."))
    size(left_modes, 1) == size(B, 1) || throw(DimensionMismatch(
        "`left_modes` is $(size(left_modes)) and `B` is $(size(B)); the projection " *
        "`X' * B * x` needs as many rows in `X` as `B` has."))

    selected = ranks === nothing ? collect(axes(left_modes, 2)) : collect(ranks)
    for rank in selected
        rank in axes(left_modes, 2) || throw(ArgumentError(
            "Rank $rank is outside `left_modes`' $(size(left_modes, 2)) columns."))
    end
    if eigenvalues !== nothing
        length(eigenvalues) >= maximum(selected) || throw(DimensionMismatch(
            "`eigenvalues` has $(length(eigenvalues)) entries and rank " *
            "$(maximum(selected)) was asked for. The eigenvalues are indexed in the " *
            "same order as `left_modes`' columns."))
    end

    q_reference = left_modes' * B * reference
    q_reduced = left_modes' * B * rom

    rows = Vector{NamedTuple}(undef, length(selected))
    for (index, rank) in enumerate(selected)
        max_reference = maximum(abs, view(q_reference, rank, :))
        max_reduced = maximum(abs, view(q_reduced, rank, :))
        gap = maximum(abs, view(q_reference, rank, :) .- view(q_reduced, rank, :))
        # Same rule as `relative_error`: exactly zero on an exact reproduction, `NaN`
        # rather than `Inf` on a mode the reference never excites.
        error = iszero(max_reference) ? (iszero(gap) ? 0.0 : NaN) : gap / max_reference
        rows[index] = (;
            rank,
            eigenvalue_modulus = eigenvalues === nothing ? NaN :
                                 float(abs(eigenvalues[rank])),
            max_reference = float(max_reference),
            max_reduced = float(max_reduced),
            relative_error = float(error))
    end
    return rows
end

# ---------------------------------------------------------------------------
# The knob table
# ---------------------------------------------------------------------------

# Rule R8: the table closes every page, filled with **the page's own numbers**. So it is a
# printer over rows a page supplies rather than a stored table it prints — a fixed table
# would be a second copy of the specification's, going stale silently the first time a page
# measured something different from what the specification predicted, and the whole value of
# the table is that its right-hand column is a check the reader can run on the figure above
# it.

const _KNOB_COLUMNS = (:symptom, :cause, :knob, :check)
const _KNOB_HEADINGS = ("symptom on the figure", "what it is", "knob",
    "check that confirms it")

"""
    print_knob_table(io, rows; widths = (34, 30, 34, 30)) -> Nothing

Print the redesign's closing table: `symptom on the figure | what it is | knob | check that
confirms it`, one row per entry of `rows`.

Each row is a `NamedTuple` with the four fields `symptom`, `cause`, `knob` and `check`, all
of them strings; a row missing one throws and names the field, because a knob column with a
blank check is the row a reader cannot act on.

Cells are wrapped on spaces to `widths` and the columns are separated by two spaces, so the
output is plain ASCII apart from whatever the caller's own text carries — an example page's
`output.txt` is compared byte for byte against its committed copy, and a printer that chose
a width from the terminal would make that comparison depend on where it ran.

A word longer than its column is placed on its own line and left over-long rather than
broken: a hyphen inserted into `E_PSD` or `ΔT` would change what the cell says.
"""
function print_knob_table(
        io::IO,
        rows::AbstractVector;
        widths::NTuple{4, Int} = (34, 30, 34, 30)
)
    all(width -> width >= 8, widths) || throw(ArgumentError(
        "Column widths are $widths; the narrowest useful column is 8 characters."))
    cells = Vector{NTuple{4, String}}(undef, length(rows))
    for (index, row) in enumerate(rows)
        for column in _KNOB_COLUMNS
            hasproperty(row, column) || throw(ArgumentError(
                "Row $index has no `$column` field. A knob-table row is " *
                "`(; symptom, cause, knob, check)`: the check column is what makes the " *
                "knob actionable, so a row is not printed without one."))
        end
        cells[index] = ntuple(
            slot -> String(strip(string(getproperty(row, _KNOB_COLUMNS[slot])))), 4)
    end

    _print_knob_row(io, _KNOB_HEADINGS, widths)
    println(io, join((repeat("-", width) for width in widths), "  "))
    for (index, row) in enumerate(cells)
        index == 1 || println(io)
        _print_knob_row(io, row, widths)
    end
    return nothing
end

function print_knob_table(rows::AbstractVector; kwargs...)
    print_knob_table(stdout, rows; kwargs...)
end

function _print_knob_row(io::IO, row::NTuple{4, <:AbstractString}, widths::NTuple{4, Int})
    wrapped = ntuple(slot -> _wrap(row[slot], widths[slot]), 4)
    height = maximum(length, wrapped)
    for line in 1:height
        pieces = ntuple(
            slot -> rpad(line <= length(wrapped[slot]) ? wrapped[slot][line] : "",
                widths[slot]), 4)
        println(io, rstrip(join(pieces, "  ")))
    end
    return nothing
end

# Greedy wrap on spaces. An over-long word gets its own line rather than a hyphen: the cells
# carry symbols (`E_PSD`, `ΔT`, `ξ^{K+1}`) that a break would silently rename.
function _wrap(text::AbstractString, width::Int)
    words = split(text)
    isempty(words) && return [""]
    lines = String[]
    current = String(words[1])
    for word in Iterators.drop(words, 1)
        if length(current) + 1 + length(word) <= width
            current = current * " " * word
        else
            push!(lines, current)
            current = String(word)
        end
    end
    push!(lines, current)
    return lines
end

# Spectral estimation — the Welch estimator page 24 validates its reduced model against.
#
# An estimator is a numerical method, which the examples' rule 4 keeps out of a page; that
# is why it is here and not written inline on 24. It is deliberately the smallest thing
# that serves that page: one auto-spectrum, one window, one transform, and the closed form
# the estimator is accepted against before it is pointed at a model.
#
# # The normalisation, stated once and not made an option
#
# There is exactly one convention, and it is the one in which the closed forms below are
# written: **angular frequency in rad/s, two-sided, a density**. So
#
# ```
# Var(x) = (1 / 2π) ∫_{-π/Δt}^{π/Δt} S(ω) dω
# ```
#
# and an Ornstein–Uhlenbeck process `dr = −θ r dt + q ∘ dB` has
#
# ```
# S_rr(ω) = q² / (θ² + ω²) ,        Var(r) = q² / 2θ
# ```
#
# with **no factor of `2π` anywhere**. That is what `ou_spectrum` returns and what the
# estimator's acceptance check compares against.
#
# A convention error is a **constant factor**: invisible on the log–log axis a headline
# figure uses, and the whole panel on a ratio plot. It was a three-field type with eight
# reachable states, of which the tests reached three and no other caller reached any. One
# convention that a closed form pins is a stronger guarantee than three flags a caller has
# to get right, so the flags are gone and the identity above is the specification.

"""
    SpectralEstimate

One spectral estimate: its frequencies, its values, and **how many independent estimates
were averaged to make it**.

`n_averages` is a field rather than a comment because every statement anyone wants to make
about an estimate depends on it. The scatter of a log-spectral estimate is `≈ 0.434/√n`
decades, so a figure quoting a gate in decades without `n` beside it has not said whether
its own noise floor is inside the gate — `spec_headline_figures.md` §2.5 works that
arithmetic and finds `n = 8` giving `0.153` decades against a `±0.10` gate.

Resolution is bought with segment length and variance with `n`, and Welch trades one for
the other. `bins_across(estimate, width)` is what turns the first into the number a
pre-flight asserts, and `log_scatter(estimate)` the second.

Only what someone reads is stored. The segment length, the overlap and `Δt` were fields and
nothing ever read them back — `bins_across` recovers the resolution from the frequency
spacing, which is the form a caller actually wants.
"""
struct SpectralEstimate
    frequencies::Vector{Float64}
    values::Vector{Float64}
    n_averages::Int
end

"""
    bins_across(estimate, width) -> Float64

How many frequency bins span `width`, in the estimate's own frequency units.

`spec_headline_figures.md` §2.8 makes this a pre-flight assertion rather than a diagnostic:
two independent staging documents, on two different cars, both segmented their records to
about **1.6 bins** across the resonance whose height was the figure's subject. A resonance
at 1.6 bins is not resolved, it is smeared, and a broadband gate integrated over thousands
of bins cannot see that it happened.
"""
function bins_across(estimate::SpectralEstimate, width::Real)
    length(estimate.frequencies) >= 2 || return 0.0
    spacing = estimate.frequencies[2] - estimate.frequencies[1]
    return float(width) / spacing
end

"""
    log_scatter(estimate) -> Float64

The estimate's own 1σ scatter, in **decades**: `0.434 / √n_averages`.

An averaged periodogram is `S · χ²_{2n} / 2n`, whose log has standard deviation
`√(ψ'(n)) / ln 10`, and `0.434/√n` is that to within a percent for `n ≥ 4`. Drawn beside a
gate band it answers the question a log–log overlay cannot: whether the figure could fail
its own gate by sampling noise alone.
"""
log_scatter(estimate::SpectralEstimate) = 0.4343 / sqrt(estimate.n_averages)

# ---------------------------------------------------------------------------
# The transform
# ---------------------------------------------------------------------------

# An iterative radix-2 Cooley–Tukey, in place, ~30 lines.
#
# **Why not FFTW.** This package's `Project.toml` carries five dependencies and a comment
# arguing about the fifth; FFTW would add a binary artifact to a package whose only
# consumer of it is this file. Welch already forces the segment length to a power of two
# for the window's sake, so the radix-2 restriction costs nothing here. The transform is
# asserted against a direct `O(N²)` DFT in `test/`, which is the only property anyone needs
# from it — and if a future consumer wants FFTW's speed, `_fft!` is the one function to
# replace.
function _fft!(values::Vector{ComplexF64})
    n = length(values)
    n == 1 && return values
    ispow2(n) || throw(ArgumentError(
        "`_fft!` is radix-2 and got length $n. Welch pads to a power of two; a caller " *
        "reaching this with something else has bypassed `_segment_length`."))

    # Bit-reversal permutation.
    j = 0
    for i in 0:(n - 2)
        if i < j
            values[i + 1], values[j + 1] = values[j + 1], values[i + 1]
        end
        mask = n >> 1
        while mask <= j
            j -= mask
            mask >>= 1
        end
        j += mask
    end

    span = 1
    while span < n
        step = span << 1
        angle = -pi / span
        multiplier = ComplexF64(cos(angle), sin(angle))
        for start in 1:step:n
            twiddle = ComplexF64(1.0, 0.0)
            for offset in 0:(span - 1)
                low = start + offset
                high = low + span
                product = twiddle * values[high]
                values[high] = values[low] - product
                values[low] += product
                twiddle *= multiplier
            end
        end
        span = step
    end
    return values
end

"""
    hann(n) -> Vector{Float64}

The Hann window, `0.5(1 − cos(2πk/n))`, periodic rather than symmetric.

Periodic — dividing by `n`, not `n − 1` — because the window is being applied before a DFT,
which treats the segment as one period of a periodic signal. The symmetric form is for
filter design and leaks slightly more here.
"""
hann(n::Integer) = [0.5 * (1 - cos(2pi * k / n)) for k in 0:(Int(n) - 1)]

# ---------------------------------------------------------------------------
# The estimators
# ---------------------------------------------------------------------------

# Segments the record, applies the window, and returns the raw complex spectra of each
# segment together with the window's power. Every estimator below is a reduction over this.
function _segment_transforms(
        signal::AbstractVector{<:Real},
        segment_length::Int,
        overlap::Float64,
        window::Vector{Float64}
)
    n = length(signal)
    n >= segment_length || throw(ArgumentError(
        "The record has $n samples and the segment is $segment_length. A segment " *
        "longer than the record is a resolution claim the data cannot support."))
    stride = max(1, round(Int, segment_length * (1 - overlap)))
    starts = 1:stride:(n - segment_length + 1)
    transforms = Vector{Vector{ComplexF64}}(undef, length(starts))
    for (index, start) in enumerate(starts)
        buffer = Vector{ComplexF64}(undef, segment_length)
        @inbounds for k in 1:segment_length
            buffer[k] = window[k] * signal[start + k - 1]
        end
        transforms[index] = ispow2(segment_length) ? _fft!(buffer) : _dft(buffer)
    end
    return transforms
end

# The direct DFT of a segment whose length is not a power of two — reached only through
# `welch_spectrum(…; pow2 = false)`; `_fft!` stays radix-2 and keeps its guard.
function _dft(values::Vector{ComplexF64})
    n = length(values)
    out = zeros(ComplexF64, n)
    for k in 0:(n - 1)
        w = cis(-2pi * k / n)
        acc = zero(ComplexF64)
        wk = one(ComplexF64)
        @inbounds for j in 1:n
            acc += values[j] * wk
            wk *= w
        end
        out[k + 1] = acc
    end
    return out
end

function _frequencies(segment_length::Int, dt::Float64)
    half = segment_length ÷ 2
    return [2pi * k / (segment_length * dt) for k in 0:half]
end

# The scale that turns |X_k|² into a density: multiply by `Δt / (N · U)` with `U = mean(w²)`,
# which makes white noise of per-sample variance σ² read `σ²Δt` — and therefore makes
# `Var = (1/2π)∫_{-π/Δt}^{π/Δt} S dω` exact. The header derives it.
#
# The `2π` in the abscissa does **not** enter the amplitude. A density in `f` and a density
# in `ω` differ by `2π` in the *measure*, and the `1/2π` in the variance identity above is
# exactly that measure — folding it into the amplitude as well would double-count it. This
# is the constant a ratio panel exists to catch, so it is spelled out rather than assumed.
function _scale(segment_length::Int, dt::Float64, window::Vector{Float64})
    power = sum(abs2, window) / segment_length
    return dt / (segment_length * power)
end

"""
    welch_spectrum(signal, dt; segment_length = nothing, overlap = 0.5,
                   window = hann) -> SpectralEstimate

The Welch auto-spectrum of one record.

`segment_length = nothing` uses **the whole record as one segment**, which is the choice
`spec_headline_figures.md` §2.5 argues for on a high-`Q` model: resolution is bought only
with segment length, so splitting a fixed record to buy `n` ruins the resolution the
resonance needs. Buy the variance back with realisations instead, averaging the estimates a
caller already has, and the estimate keeps both.

`pow2 = false` keeps the whole record — the
resolution `1/T` of a short record (page 42's 2 s) instead of the power of two below it —
and transforms a segment of any length by a direct DFT (`O(n²)`, fine at a few thousand
samples). The default is unchanged.

Rounded **down** to a power of two rather than padded. Zero-padding a segment interpolates
the spectrum without adding information, which inflates the apparent bin count and would
make [`bins_across`](@ref) — a pre-flight assertion — report resolution the record does not
have.
"""
function welch_spectrum(
        signal::AbstractVector{<:Real},
        dt::Real;
        segment_length::Union{Nothing, Integer} = nothing,
        overlap::Real = 0.5,
        window = hann,
        pow2::Bool = true
)
    step = float(dt)
    n = pow2 ? _segment_length(length(signal), segment_length) :
        something(segment_length === nothing ? nothing : Int(segment_length), length(signal))
    taper = window(n)
    transforms = _segment_transforms(signal, n, float(overlap), taper)
    scale = _scale(n, step, taper)
    half = n ÷ 2
    values = zeros(Float64, half + 1)
    for transform in transforms
        @inbounds for k in 1:(half + 1)
            values[k] += abs2(transform[k])
        end
    end
    values .*= scale / length(transforms)
    return SpectralEstimate(_frequencies(n, step), values, length(transforms))
end

function _segment_length(available::Int, requested::Union{Nothing, Integer})
    requested === nothing && return prevpow(2, available)
    n = Int(requested)
    n <= available || throw(ArgumentError(
        "Segment length $n exceeds the $available samples available."))
    return prevpow(2, n)
end

"""
    ou_spectrum(omega, theta, q) -> Float64

The closed-form stationary spectrum of `dr = −θ r dt + q ∘ dB`:
`S_rr(ω) = q² / (θ² + ω²)`, with `Var(r) = q²/2θ`.

**This is not a convenience — it is the estimator's acceptance test.**
`spec_headline_figures.md` §2.4 check 0: estimate this before the estimator touches a model,
because "Welch on the full-order model reproduces the analytic curve" moves the estimator
and the model at once and a failure is unattributable. A Lorentzian has no master modes, no
parametrisation and no gauge in it, so a disagreement here is the estimator and nothing
else.
"""
ou_spectrum(omega::Real, theta::Real, q::Real) = q^2 / (theta^2 + omega^2)

# ---------------------------------------------------------------------------
# The ensemble estimate, and the resolution it refuses to fake
# ---------------------------------------------------------------------------
#
# `welch_spectrum` estimates one record. Two figures need the estimate over an ensemble —
# the PSD validation panel and the stochastic backbone — and both of them were about to
# fall into the same hole from opposite sides.
#
# The hole is that a Welch estimate of a resonance is only a measurement of that resonance
# when the segment resolves it, and **nothing in the estimate itself says whether it did**.
# Two independent measurements say what it costs. The suspension page's smoke configuration
# put `n_b = 0.63` bins across its body peak, so the peak on that figure is the window's
# shape and not the car's; and the blade's cached reference is two seconds long, which is a
# `0.5` Hz resolution against a `0.12` Hz half-power bandwidth — `n_b = 0.24`. Both numbers
# were found by someone computing `bins_across` by hand after the figure looked wrong.
#
# So this estimator asks for the peak's half-power bandwidth and **throws** when fewer than
# two bins span it. Not a warning: a warning on a long run scrolls past, the figure is drawn
# anyway, and a smeared peak is not visibly a smeared peak — it is a slightly broader peak
# at slightly the wrong height, which is exactly what a reduced model getting the damping
# wrong would also look like. The number cannot be recovered from the figure afterwards, so
# refusing to produce the figure is the only place the check can be made to bind.
#
# Two bins is the floor, not a target. Two bins across the half-power width is the coarsest
# sampling at which the peak's height and its width are separate numbers at all; anything a
# gate is read off wants several times that. `EnsemblePSD` therefore carries `bins_across`
# and the resolution rather than only asserting them, so a caption can print what the figure
# was actually resolved at instead of a reader having to trust that a check happened.

"""
    EnsemblePSD

An ensemble spectral estimate, **with the resolution it was measured at**.

| Field | Meaning |
|:--|:--|
| `estimate` | the combined [`SpectralEstimate`](@ref): frequencies, values, `n_averages` |
| `resolution` | the frequency spacing `Δω = 2π/(N Δt)`, in the estimate's own units |
| `bins_across` | how many bins span `peak_bandwidth` — the pre-flight's number |
| `peak_bandwidth` | the half-power bandwidth the estimate was accepted against |
| `n_records` | how many records `m` were combined |
| `reduction` | `:median` or `:mean`, how the records were combined |
| `scatter` | the 1σ scatter of **this** estimate, in decades |
| `effective_averages` | the `n` for which `0.4343/√n` equals `scatter` |

`reduction` defaults to `:median`, for the reason [`ensemble_summary`](@ref) gives about
ratios: one realisation that happened to wander puts a feature into a mean spectrum that no
realisation had, and on a log axis one bad seed in eight is a bump a reader will take for
physics.

**A median needs two corrections that a mean does not, and both are applied here.**

*The level.* A Welch estimate of `n` averaged segments is distributed as
`S · χ²_{2n}/(2n)`, whose median is not `S`. At `n = 1` the median is `S ln2` — the raw
median of a set of periodograms sits **0.16 decades low**, everywhere, which is a constant
factor: invisible on a log–log overlay and the whole of a ratio panel, the exact failure
this file's header is about. The combined values are divided by `median(χ²_{2n})/(2n)`,
computed from the even-degree closed form rather than approximated, so the level is the
mean's level and only the outlier sensitivity differs.

*The scatter.* `log_scatter(estimate)` is the **mean's** `0.4343/√n` and understates a
median's noise. The right number is `1/(2 f(m₀) √m)` with `f` the density of
`log₁₀(χ²_{2n}/2n)` at its median, which tends to `√(π/2) ≈ 1.253` times the mean's for
large `n` but is `1.44` times it at `n = 1`. That number is `scatter`, and
`effective_averages` is the `n` a caller should quote beside the figure.

`estimate.n_averages` remains the honest count of segment periodograms behind the estimate,
`Σ n_averages`, so it keeps the meaning [`SpectralEstimate`](@ref) gives it. Read `scatter`,
not `log_scatter(psd.estimate)`, whenever the reduction is `:median`.
"""
struct EnsemblePSD
    estimate::SpectralEstimate
    resolution::Float64
    bins_across::Float64
    peak_bandwidth::Float64
    n_records::Int
    reduction::Symbol
    scatter::Float64
    effective_averages::Float64
end

# `median(χ²_{2n}) / 2n`: the factor a median of `m` Welch estimates of `n` segments each
# sits below the true level. Even degrees of freedom have a closed-form CDF,
# `P(χ²_{2n} ≤ x) = 1 − e^{−x/2} Σ_{j<n} (x/2)^j / j!`, so the median is a bisection on an
# exact expression rather than a table or a Wilson–Hilferty approximation — which is 1.3 %
# out at `n = 1`, and 1.3 % is 0.006 decades against a ±0.1 decade gate.
function _chi2_median_ratio(n::Int)
    n >= 1 || throw(ArgumentError("A Welch estimate averages at least one segment."))
    # Beyond a few hundred segments the sum overflows and Wilson–Hilferty is exact to
    # better than 5e-4, which is 2e-4 decades.
    n > 200 && return (1 - 1 / (9n))^3
    function cdf(x)
        half = x / 2
        term = 1.0
        total = 1.0
        for j in 1:(n - 1)
            term *= half / j
            total += term
        end
        return 1 - exp(-half) * total
    end
    low, high = 0.0, 4.0 * n + 20.0
    for _ in 1:200
        middle = 0.5 * (low + high)
        cdf(middle) < 0.5 ? (low = middle) : (high = middle)
    end
    return 0.5 * (low + high) / (2n)
end

# The density of `log₁₀(χ²_{2n}/2n)` at its own median. `X ~ χ²_{2n}/2n` has density
# `n^n x^{n−1} e^{−nx} / Γ(n)`, and `Y = log₁₀ X` has `f_Y(y) = ln10 · x · f_X(x)`; in logs
# so that `n^n` does not overflow before `Γ(n)` divides it out.
function _log10_density_at_median(n::Int)
    ratio = _chi2_median_ratio(n)
    log_factorial = sum(log, 1:(n - 1); init = 0.0)
    return exp(log(log(10)) + n * log(n) - log_factorial + n * log(ratio) - n * ratio)
end

function Base.show(io::IO, ::MIME"text/plain", psd::EnsemblePSD)
    print(io, "EnsemblePSD(", psd.reduction, " over ", psd.n_records, " records, ",
        "n_averages = ", psd.estimate.n_averages, ")",
        "\n  resolution ", round(psd.resolution; sigdigits = 4),
        " per bin; ", round(psd.bins_across; sigdigits = 4),
        " bins across a bandwidth of ", round(psd.peak_bandwidth; sigdigits = 4),
        "\n  scatter ", round(psd.scatter; sigdigits = 3), " decades (1σ), ",
        "effective n = ", round(psd.effective_averages; sigdigits = 4))
    return nothing
end

"""
    ensemble_psd(records, node; dt, peak_bandwidth, segment_length = nothing,
                 overlap = 0.5, window = hann, reduction = :median,
                 minimum_bins = 2.0) -> EnsemblePSD

The spectrum of one state row over an ensemble of records, refused unless the record is long
enough to resolve the peak the caller named.

`records` is a vector of trajectories, one per realisation, each `(dimension, n_samples)` or
`(dimension, order, n_samples)`; `node` is the row of the flattened state to estimate. Every
record is estimated by [`welch_spectrum`](@ref) under the same segmentation and the
estimates are combined bin by bin — by the median, or by the mean with `reduction = :mean`.

`peak_bandwidth` is **required and has no default**. It is the half-power (full width at
half maximum) bandwidth of the peak the figure is about, in the same units as the estimate's
frequencies — for a mode of eigenvalue `λ` it is `2|Re λ|`. Fewer than `minimum_bins` bins
across it throws an `ArgumentError` naming the resolution, the bandwidth and the record
length that would fix it.

# Why this throws instead of warning

A peak sampled at under two bins is not a small error in a peak, it is the window's shape
drawn at the peak's location, and the resulting figure is a plausible one: a slightly
broader, slightly lower resonance, indistinguishable from a reduced model that got the
damping wrong. Neither the height nor the width can be recovered from it afterwards. A
warning would scroll past on a run that takes minutes and the figure would be drawn anyway;
this is the last point at which the record's length is still a fact anyone can act on.

The two records this was written from: a suspension page's smoke configuration at `0.63`
bins across its body peak, and a two-second blade reference at `0.24` bins across a
`0.12` Hz mode.

Nothing here draws a random number. The realisations are the caller's and were seeded where
they were generated, so there is no `rng` argument and no default seed to be silent about.
"""
function ensemble_psd(
        records::AbstractVector,
        node::Integer;
        dt::Real,
        peak_bandwidth::Real,
        segment_length::Union{Nothing, Integer} = nothing,
        overlap::Real = 0.5,
        window = hann,
        reduction::Symbol = :median,
        minimum_bins::Real = 2.0
)
    isempty(records) && throw(ArgumentError(
        "`ensemble_psd` was given no records. An ensemble estimate of nothing has no " *
        "resolution to report and no scatter to quote."))
    reduction in (:median, :mean) || throw(ArgumentError(
        "`reduction` is $(repr(reduction)); the two combinations defined here are " *
        "`:median` (the default) and `:mean`."))
    peak_bandwidth > 0 || throw(ArgumentError(
        "`peak_bandwidth` is $peak_bandwidth. It is the half-power bandwidth of the " *
        "peak the figure is about — `2|Re λ|` for a mode of eigenvalue `λ` — in the " *
        "same units as the estimate's frequencies, and it is what decides whether this " *
        "record can resolve that peak at all."))

    signals = Vector{Vector{Float64}}(undef, length(records))
    for (index, record) in enumerate(records)
        matrix = _as_time_matrix(record, "records[$index]")
        node in axes(matrix, 1) || throw(ArgumentError(
            "`node` is $node and record $index flattens to $(size(matrix, 1)) rows."))
        signals[index] = Float64[real(value) for value in view(matrix, node, :)]
    end
    reference_length = length(signals[1])
    for (index, signal) in enumerate(signals)
        length(signal) == reference_length || throw(DimensionMismatch(
            "Record 1 has $reference_length samples and record $index has " *
            "$(length(signal)). The estimates are combined bin by bin, which needs one " *
            "frequency grid; records of different lengths are different grids."))
    end

    estimates = [welch_spectrum(signal, dt; segment_length, overlap, window)
                 for signal in signals]
    grid = estimates[1].frequencies
    n_bins = length(grid)
    per_record = estimates[1].n_averages
    combined = Vector{Float64}(undef, n_bins)
    buffer = Vector{Float64}(undef, length(estimates))
    for bin in 1:n_bins
        for (index, estimate) in enumerate(estimates)
            buffer[index] = estimate.values[bin]
        end
        combined[bin] = if reduction === :median
            _quantile(sort(buffer), 0.5)
        else
            sum(buffer) / length(buffer)
        end
    end
    # The median of `χ²_{2n}/2n` is not one, so an uncorrected median of Welch estimates is
    # a constant factor low — 0.16 decades at `n = 1`. Divided out here rather than left for
    # a caller to notice, because on a log axis a constant factor is a rigid shift.
    reduction === :median && (combined ./= _chi2_median_ratio(per_record))
    n_averages = sum(estimate.n_averages for estimate in estimates)
    estimate = SpectralEstimate(grid, combined, n_averages)

    spacing = n_bins >= 2 ? grid[2] - grid[1] : NaN
    bins = bins_across(estimate, peak_bandwidth)
    if !(bins >= minimum_bins)
        segment = 2 * (n_bins - 1)
        needed = ceil(Int, minimum_bins * 2pi / (peak_bandwidth * float(dt)))
        throw(ArgumentError(
            "This record resolves $(round(bins; sigdigits = 3)) bins across the " *
            "requested half-power bandwidth of $peak_bandwidth, against a floor of " *
            "$minimum_bins. The segment is $segment samples at Δt = $dt, giving " *
            "$(round(spacing; sigdigits = 4)) per bin. A peak sampled below two bins " *
            "is the window's shape drawn at the peak's location: its height and its " *
            "width are not separately measurable, and the figure it produces is a " *
            "slightly broader, slightly lower resonance that cannot be told apart from " *
            "a model with the wrong damping. Resolution is bought only with segment " *
            "length — about $needed samples per segment here — never with more seeds, " *
            "which buy variance instead."))
    end

    # Quoting the mean's `0.4343/√n` beside a median understates the figure's own noise
    # floor, which is the one number a gate band has to be read against. The median of `m`
    # samples has scatter `1/(2 f(m₀) √m)` on the density of the log-estimate.
    scatter = if reduction === :median
        1 / (2 * _log10_density_at_median(per_record) * sqrt(length(records)))
    else
        log_scatter(estimate)
    end
    return EnsemblePSD(estimate, spacing, bins, float(peak_bandwidth),
        length(records), reduction, scatter, (0.4343 / scatter)^2)
end

# ---------------------------------------------------------------------------
# The stochastic backbone
# ---------------------------------------------------------------------------
#
# The deterministic backbone curve plots a resonance's frequency against the amplitude it
# was measured at, and a softening nonlinearity bends it to the left. Its random-vibration
# counterpart plots the **PSD peak's** frequency against the response RMS over a sweep of
# noise intensity: the same curve, measured on a system with no periodic forcing in it
# anywhere, which is the claim a random-vibration figure exists to make.
#
# The measurement it depends on is the peak's location, and the peak moves by less than a
# bin over the sweep it is drawn from. A bin-argmax backbone is therefore a staircase whose
# steps are the estimator's resolution and whose apparent slope is set by where the peak
# happened to fall relative to the grid — a figure that would show a softening bend on a
# linear system and a straight line on a softening one, depending on the sweep. So the peak
# is located by fitting a parabola in `log₁₀ S` through the argmax and its two neighbours,
# which is exact for a Gaussian peak, second-order for any smooth one, and resolves a
# fraction of a bin.
#
# The band is an argument and the edge is an error. An argmax that lands on the first or
# last bin of the search band means the peak the caller is asking about is outside the band
# — the parabola has no neighbour on one side, and the "peak frequency" that would be
# returned is the band's edge, which then tracks the band rather than the physics.

"""
    BackbonePoint

One point of a stochastic backbone: `(; intensity_rms, peak_frequency, peak_value,
peak_bin, sub_bin_shift, resolution)`.

`sub_bin_shift` is where the interpolated peak sits relative to the bin it was found in, in
bins, and it is stored because it is the diagnostic for the failure this metric exists to
avoid: a whole sweep whose shifts are all near zero is a staircase, and its bend is the
grid's rather than the model's.
"""
const BackbonePoint = NamedTuple{
    (:intensity_rms, :peak_frequency, :peak_value, :peak_bin, :sub_bin_shift,
        :resolution),
    Tuple{Float64, Float64, Float64, Int, Float64, Float64}}

"""
    StochasticBackbone

A stochastic backbone: the PSD peak frequency against the response RMS, over a sweep of
noise intensity.

| Field | Meaning |
|:--|:--|
| `rms` | the response RMS of each point, in the caller's own units |
| `peak_frequency` | the sub-bin PSD peak frequency of each point |
| `points` | the full [`BackbonePoint`](@ref) of each, in sweep order |
| `resolution` | the frequency spacing the peaks were located on |
| `band` | the frequency interval the peaks were searched in |

`peak_frequency` and `rms` are the two axes of the figure and are stored as plain vectors so
a caller plots `backbone.rms` against `backbone.peak_frequency` without unpacking anything.
"""
struct StochasticBackbone
    rms::Vector{Float64}
    peak_frequency::Vector{Float64}
    points::Vector{BackbonePoint}
    resolution::Float64
    band::Tuple{Float64, Float64}
end

function Base.show(io::IO, ::MIME"text/plain", backbone::StochasticBackbone)
    print(io, "StochasticBackbone over ", length(backbone.rms), " intensities",
        "\n  band ", round(backbone.band[1]; sigdigits = 4), " … ",
        round(backbone.band[2]; sigdigits = 4),
        " at ", round(backbone.resolution; sigdigits = 4), " per bin")
    for point in backbone.points
        print(io, "\n  rms ", round(point.intensity_rms; sigdigits = 5),
            "  →  peak ", round(point.peak_frequency; sigdigits = 6),
            "  (bin ", point.peak_bin, " ",
            point.sub_bin_shift >= 0 ? "+" : "-",
            round(abs(point.sub_bin_shift); sigdigits = 3), ")")
    end
    return nothing
end

"""
    stochastic_backbone(estimates, rms; band = nothing) -> StochasticBackbone

The random-vibration backbone: the PSD peak frequency of each estimate against the response
RMS it was measured at.

`estimates` is a vector of [`SpectralEstimate`](@ref) or [`EnsemblePSD`](@ref), one per noise
intensity, all on one frequency grid; `rms` is the matching vector of response RMS values —
the rattle space, the tip displacement, whichever quantity the page's amplitude axis is in.
The two must be the same length and the pairing is positional, which is the sweep's own
order.

`band` restricts the peak search to `(low, high)` in the estimates' frequency units and
defaults to the whole grid. A page sweeping one resonance passes the band around it;
otherwise the argmax is free to jump to a different mode partway through the sweep and draw
a backbone that connects two different peaks.

The peak is located to a fraction of a bin by a parabola through `log₁₀ S` at the argmax and
its two neighbours. On a bin grid alone the peak of a softening resonance moves by less than
one bin over a whole intensity sweep, so a bin-argmax backbone is a staircase: its steps are
the estimator's resolution and its slope is an artefact of where the peak fell relative to
the grid. Each point's `sub_bin_shift` is returned so a caller can see that the
interpolation did work rather than assume it.

# What it refuses

An argmax on the first or last bin of the search band throws: the parabola has no neighbour
on one side, and the peak frequency that would be reported is the band's edge, which then
moves with the band instead of with the model. Estimates on different frequency grids throw
for the same reason `ensemble_psd` refuses records of different lengths — one backbone is
one grid.

Nothing here is random: both arguments are measurements the caller already made, so there is
no `rng` and no default seed.
"""
function stochastic_backbone(
        estimates::AbstractVector,
        rms::AbstractVector{<:Real};
        band::Union{Nothing, Tuple{<:Real, <:Real}} = nothing
)
    length(estimates) == length(rms) || throw(DimensionMismatch(
        "$(length(estimates)) estimates against $(length(rms)) RMS values. The pairing " *
        "is positional and is the sweep's own order, so the two must be the same length."))
    isempty(estimates) && throw(ArgumentError(
        "`stochastic_backbone` was given no estimates; a backbone of one point is a " *
        "point and of none is nothing."))

    spectra = [estimate isa EnsemblePSD ? estimate.estimate : estimate
               for estimate in estimates]
    grid = spectra[1].frequencies
    for (index, spectrum) in enumerate(spectra)
        spectrum.frequencies == grid || throw(DimensionMismatch(
            "Estimate $index is on a different frequency grid from estimate 1. One " *
            "backbone is one grid: peaks located on two grids are two measurements " *
            "whose difference is partly the grids'."))
    end
    length(grid) >= 3 || throw(ArgumentError(
        "The frequency grid has $(length(grid)) bins; a sub-bin peak needs an argmax " *
        "with a neighbour on each side."))
    spacing = grid[2] - grid[1]

    low, high = band === nothing ? (first(grid), last(grid)) :
                (float(band[1]), float(band[2]))
    low < high || throw(ArgumentError(
        "`band` is ($low, $high); the search interval must be non-empty and increasing."))
    window = findall(frequency -> low <= frequency <= high, grid)
    length(window) >= 3 || throw(ArgumentError(
        "The band ($low, $high) contains $(length(window)) bins of a grid spaced " *
        "$(round(spacing; sigdigits = 4)) apart. Locating a peak inside it needs at " *
        "least three."))

    points = Vector{BackbonePoint}(undef, length(spectra))
    for (index, spectrum) in enumerate(spectra)
        length(spectrum.values) == length(grid) || throw(DimensionMismatch(
            "Estimate $index has $(length(spectrum.values)) values on a grid of " *
            "$(length(grid)) frequencies."))
        offset = argmax(view(spectrum.values, window))
        bin = window[offset]
        if bin == first(window) || bin == last(window)
            throw(ArgumentError(
                "Estimate $index peaks on bin $bin, an edge of the search band " *
                "($low, $high). The parabola has no neighbour on one side there, and " *
                "the frequency that would be returned is the band's edge — a backbone " *
                "whose points track the band rather than the model. Widen the band, or " *
                "the peak this sweep is about is not the one inside it."))
        end
        left, centre, right = (log10(spectrum.values[bin - 1]),
            log10(spectrum.values[bin]), log10(spectrum.values[bin + 1]))
        # Vertex of the parabola through three equally spaced points, in bins from the
        # centre. Exact for a Gaussian peak — whose log is a parabola — and second order
        # for any smooth one. The denominator is the curvature and vanishes on three
        # collinear points, which is a flat top rather than a peak.
        curvature = left - 2centre + right
        shift = isfinite(curvature) && !iszero(curvature) ?
                0.5 * (left - right) / curvature : 0.0
        # A vertex further than half a bin from the argmax contradicts the argmax, which
        # happens on a noisy near-flat top; the bin itself is the honest answer there.
        abs(shift) > 0.5 && (shift = 0.0)
        points[index] = (;
            intensity_rms = float(rms[index]),
            peak_frequency = grid[bin] + shift * spacing,
            peak_value = float(spectrum.values[bin]),
            peak_bin = bin,
            sub_bin_shift = float(shift),
            resolution = float(spacing))
    end

    return StochasticBackbone(
        [point.intensity_rms for point in points],
        [point.peak_frequency for point in points],
        points, float(spacing), (low, high))
end

# =============================================================================
# Reading an estimated spectrum against the linear analytic one
# =============================================================================

"""
    analytic_linear_psd(K, C, M, fv, row, omegas; q) -> Vector{Float64}

The displacement PSD of the **linear** system `(K, C, M)` driven by white noise of
intensity `q` along `fv`, read at `row`, on the frequency grid `omegas`.

`q^2 |H(ω) fv|²_row` with `H(ω) = (K − ω²M + iωC)⁻¹`, one dense solve per frequency. It is
the closed form an estimated spectrum is *accepted against*: a Welch estimate has no
absolute scale a reader can check, and this supplies one for the band where the response
is linear.
"""
function analytic_linear_psd(K, C, M, fv, row::Integer, omegas; q::Real)
    values = zeros(Float64, length(omegas))
    rhs = ComplexF64.(fv)
    for (k, w) in enumerate(omegas)
        A = ComplexF64.(K) .- (w^2) .* ComplexF64.(M) .+ (im * w) .* ComplexF64.(C)
        x = lu(A) \ rhs
        values[k] = q^2 * abs2(x[row])
    end
    return values
end

"""
    acceptance(psd, K, C, M, fv, row, band; q, n_frequencies = 40) -> NamedTuple

How much of an estimated spectrum sits inside its own scatter of the analytic linear one,
over `band`.

The test is per frequency and two-sided — `10^±scatter`, with `scatter` the estimator's own
`log_scatter` and not a chosen tolerance — and `accepted` requires **two thirds** of the
sampled frequencies to be inside. The grid is thinned to about `n_frequencies` points
because a dense solve per frequency is the cost here and neighbouring bins of a Welch
estimate are not independent, so testing all of them would report the same evidence many
times.

Returns the ratios themselves alongside the verdict, so a page can print where the
disagreement is rather than only that there is some.
"""
function acceptance(psd, K, C, M, fv, row::Integer, band::Tuple{<:Real, <:Real};
        q::Real, n_frequencies::Int = 40)
    grid = psd.estimate.frequencies
    inside_band = findall(w -> band[1] <= w <= band[2], grid)
    thinned = inside_band[1:max(1, cld(length(inside_band), n_frequencies)):end]
    analytic = analytic_linear_psd(K, C, M, fv, row, grid[thinned]; q)
    ratio = psd.estimate.values[thinned] ./ analytic
    scatter = psd.scatter
    inside = count(r -> 10.0^(-scatter) <= r <= 10.0^scatter, ratio)
    return (; sigma = q, omega = grid[thinned], ratio, scatter, inside,
        effective_averages = psd.effective_averages, n = length(ratio),
        median = sort(ratio)[cld(length(ratio), 2)],
        accepted = inside >= cld(2 * length(ratio), 3))
end

"""
    peak_shift(backbone) -> NamedTuple

How far a backbone's spectral peak moved between its first and last amplitude, in rad/s and
in **bins** of the estimator that measured it.

`resolution` is returned beside the shift because a shift in rad/s means nothing without
the bin width it is being compared against, and the two must not be able to arrive from
different runs. `resolved` is the tenth-of-a-bin threshold below which only the *direction*
of the shift may be quoted, not its size.
"""
function peak_shift(backbone)
    delta = backbone.peak_frequency[end] - backbone.peak_frequency[1]
    bins = delta / backbone.resolution
    return (; rad_s = delta, bins, resolution = backbone.resolution,
        resolved = abs(bins) >= 0.1, leftward = delta < 0)
end

"""
    transfer_scatter(u, f, dt; band, detrend = true) -> NamedTuple

The **transfer function per bin** under a broadband drive: `|U(ω)| / |F(ω)|` on the discrete
frequency grid, restricted to `band = (ω_min, ω_max)` in rad/s.

`u` is the response and `f` the forcing **as it enters the same equation** — the two must be
one input–output pair of one record, on one time grid of step `dt`. Returns
`(; omega, amplitude, resolution, n, kept, dropped)`.

# Why a ratio and not the response's own spectrum

The paper's Fig. 3 scatter is a transfer function, and that is what makes it sit on the
frequency-response curve *by construction* for a linear model at any drive level: divide the
response by the drive and the drive's own spectrum cancels. A page that draws the response
alone is offset by the input spectrum — a curve that is the FRC's shape times whatever the
forcing happened to be — and no choice of `σ` closes that gap, because it is not a scale
factor. The denominator closes it exactly. This is the defect `C-3bis` carried: it drew a
Welch amplitude of the response and was never divided by the input.

# What the estimator does and does not do

There is **no windowing and no averaging**: this is one periodogram of one record, and the
scatter across bins *is* the estimate's variance rather than something to be smoothed away.
That is the point — the figure draws one dot per (seed, bin) and lets the reader see the
spread, where a Welch average would draw a smooth line whose width is a choice. Use
[`welch_spectrum`](@ref) when a smooth spectral density is what is wanted.

The record is truncated to the largest power of two at or below its length, because the
transform here is radix-2 (see `_fft!` on why this package carries no FFTW). `n` is the
length used and `dropped` the number of samples that fell off the end; a caller that cares
pads its record instead. Resolution is `2π / (n·dt)`, and it is returned rather than left to
be recomputed: a shift in rad/s means nothing without the bin width beside it.

`detrend` removes each series' mean before transforming. A record with a non-zero mean puts
its whole offset in bin 1 and leaks it across the low bins; the band this is used in never
contains bin 1, but the leakage does reach it.
"""
function transfer_scatter(u::AbstractVector, f::AbstractVector, dt::Real;
        band::Tuple{<:Real, <:Real}, detrend::Bool = true)
    length(u) == length(f) || throw(DimensionMismatch(
        "`u` has $(length(u)) samples and `f` has $(length(f)). A transfer function is " *
        "one input-output pair of ONE record: two lengths are two records."))
    dt > 0 || throw(ArgumentError("`dt` is $dt; a sampling step is positive."))
    first(band) < last(band) || throw(ArgumentError(
        "`band` is $(band); it is (ω_min, ω_max) in rad/s and must be increasing."))
    total = length(u)
    n = prevpow(2, total)
    n >= 4 || throw(ArgumentError(
        "the record has $total samples, which leaves $n after the radix-2 truncation; " *
        "a transfer function needs at least four."))

    response = ComplexF64.(@view u[1:n])
    force = ComplexF64.(@view f[1:n])
    if detrend
        response .-= sum(response) / n
        force .-= sum(force) / n
    end
    _fft!(response)
    _fft!(force)

    resolution = 2pi / (n * dt)
    half = n ÷ 2
    omega = Float64[]
    amplitude = Float64[]
    for bin in 1:half            # bin 1 is the mean and is never in a band of interest
        w = bin * resolution
        (first(band) <= w <= last(band)) || continue
        drive = abs(force[bin + 1])
        # A bin the drive never reached has no transfer function — reporting `Inf` there
        # would put a point at the top of every log axis it is drawn on and read as a
        # resonance. It is dropped, and `kept` says how many survived.
        drive > 0 || continue
        push!(omega, w)
        push!(amplitude, abs(response[bin + 1]) / drive)
    end
    return (; omega, amplitude, resolution, n, kept = length(omega),
        dropped = total - n)
end

# Rule R5: physical units on the amplitude axis.
#
# `|z|` is not a length. It is the modulus of a complex master coordinate in whatever
# normalisation the eigensolver happened to return, so `|z| = 0.03` says nothing until it is
# multiplied by a mode shape and divided by a structure — and the same solve, renormalised,
# gives a different `|z|` for the same physical motion. Every amplitude axis therefore
# carries `max|φ₁ z₁| / L`, and the scale that converts the one into the other is printed
# once per page rather than folded silently into an axis label.
#
# # The factor of two
#
# A complex master pair contributes `z₁φ₁ + z̄₁φ̄₁ = 2 Re(φ₁ z₁)` to the physical
# displacement, so the peak physical displacement is `2|φ₁||z₁|` and `factor = 2.0` is the
# physical convention. `factor = 1.0` is the paper's formula, which plots `|φ₁ z₁|/L`
# without the conjugate partner. Both are in use, they differ by exactly a factor of two on
# a log axis, and neither is a default anyone should have to guess — so it is an argument,
# it is stored in the returned map, and the map prints it.

"""
    AmplitudeMap

The map `|z| ↦ physical amplitude`, together with everything needed to print it.

| Field | Meaning |
|:--|:--|
| `scale` | the number `s` in `amplitude = s · |z|` |
| `mode_peak` | `‖φ₁‖∞`, the peak of the mode shape over the rows it was taken over |
| `reference_length` | `L`, the length the amplitude is reported as a fraction of |
| `factor` | 1 for `|φ₁z₁|/L`, 2 for the physical `2Re(φ₁z₁)` |
| `row` | the state row the peak was taken at, or `nothing` for the sup over all rows |
| `label` | the axis label this map produces |

Callable: `map(z)` returns the amplitude of a modal coordinate or of a whole trajectory of
one, and `show` prints the single line rule R5 asks each page to print once.
"""
struct AmplitudeMap
    scale::Float64
    mode_peak::Float64
    reference_length::Float64
    factor::Float64
    row::Union{Nothing, Int}
    label::String
end

(map::AmplitudeMap)(z::Number) = map.scale * abs(z)
(map::AmplitudeMap)(z::AbstractArray) = map.scale * maximum(abs, z)

function Base.show(io::IO, ::MIME"text/plain", map::AmplitudeMap)
    print(io, map.label, " = ", round(map.scale; sigdigits = 6), " · |z₁|",
        "\n  ‖φ₁‖∞ = ", round(map.mode_peak; sigdigits = 6),
        ", L = ", round(map.reference_length; sigdigits = 6),
        ", factor = ", map.factor,
        map.row === nothing ? ", peak over all rows" : ", at row $(map.row)")
    return nothing
end

@doc raw"""
    physical_amplitude(z, mode_shape, length; factor = 2.0) -> Float64

The amplitude axis of rule R5:

```math
\frac{\max |\varphi_1 z_1|}{L}
     \;=\; \mathrm{factor} \cdot \frac{\|\varphi_1\|_\infty \max_t |z_1(t)|}{L}
```

`z` is one master coordinate — a scalar or a whole trajectory of one — `mode_shape` is the
linear displacement column `φ₁` over whatever rows the amplitude is claimed at, and
`length` is `L`. `factor = 2.0` is the physical displacement `2Re(φ₁z₁)` of a complex
conjugate pair; `factor = 1.0` is the paper's `|φ₁z₁|/L`. The two differ by a factor of two
everywhere, which on a log axis is a rigid shift and therefore invisible unless it is
stated — so it is stated.

The maximum over `z` and the maximum over `φ₁` separate exactly, because `|φ₁(x) z₁(t)|` is
a product of a function of `x` and a function of `t`; that is why this is a scalar
multiplication and not a matrix–vector product over the mesh.

`length` must be positive and `mode_shape` non-empty; a zero `L` would report `Inf` as an
amplitude, which is the one value an amplitude axis cannot be read as a claim about.
"""
function physical_amplitude(
        z,
        mode_shape::AbstractArray,
        length::Real;
        factor::Real = 2.0
)
    isempty(mode_shape) && throw(ArgumentError(
        "`mode_shape` is empty; `‖φ₁‖∞` is not defined on no rows."))
    length > 0 || throw(ArgumentError(
        "The reference length is $length. An amplitude is reported as a fraction of a " *
        "positive length; a zero or negative `L` reports `Inf` or a sign as an amplitude."))
    factor > 0 || throw(ArgumentError(
        "`factor` is $factor; the two conventions in use are 1 (the paper's " *
        "`|φ₁z₁|/L`) and 2 (the physical `2Re(φ₁z₁)`)."))
    peak = maximum(abs, mode_shape)
    magnitude = z isa Number ? abs(z) : maximum(abs, z)
    return float(factor) * peak * magnitude / float(length)
end

"""
    amplitude_map(W; row = nothing, reference_length = 1.0, factor = 2.0,
                  order = 1, coordinate = 1, label = nothing) -> AmplitudeMap

The map `|z| ↦ physical amplitude` read straight off a solved parametrisation's **linear**
coefficient, so that a page states its amplitude conversion once and every axis on it uses
the same number.

`W` is a solved parametrisation, or anything carrying `W.poly.coefficients` and
`W.poly.multiindex_set` — the deterministic and the stochastic coefficient arrays differ
only in whether a trailing word axis is present, and the linear column is the same slot in
both. `coordinate` chooses which master coordinate the linear multiindex belongs to
(`[1,0,…]` for the first), `order` chooses the displacement block of a second-order model,
and `row` restricts `‖φ₁‖∞` to one state row instead of the sup over all of them — a page
reporting a named node's displacement passes its row, a page reporting the structure's peak
does not.

Throws if the linear multiindex is absent from `W`'s set. That is not a missing convenience:
a parametrisation whose set has no `[1,0,…]` column has no linear coefficient, and the
amplitude conversion it would silently be given is `0`, which puts every point of every
amplitude axis at the origin.

Nothing here is stochastic, so nothing here takes an `rng`: the map is a deterministic
function of the solved coefficients, and a page whose amplitude axis moved between two runs
of the same solve would be reporting a defect, not a realisation.
"""
function amplitude_map(
        W;
        row::Union{Nothing, Integer} = nothing,
        reference_length::Real = 1.0,
        factor::Real = 2.0,
        order::Integer = 1,
        coordinate::Integer = 1,
        label::Union{Nothing, AbstractString} = nothing
)
    reference_length > 0 || throw(ArgumentError(
        "`reference_length` is $reference_length; an amplitude is reported as a " *
        "fraction of a positive length."))
    factor > 0 || throw(ArgumentError("`factor` is $factor; the conventions are 1 and 2."))

    poly = W.poly
    exponents = poly.multiindex_set.exponents
    n_variables = length(first(exponents))
    coordinate in 1:n_variables || throw(ArgumentError(
        "`coordinate` is $coordinate and the parametrisation has $n_variables " *
        "variables."))
    linear = ntuple(index -> index == coordinate ? 1 : 0, n_variables)
    slot = findfirst(exponent -> Tuple(exponent) == linear, exponents)
    slot === nothing && throw(ArgumentError(
        "The linear multiindex $(collect(linear)) is not in `W`'s multiindex set, so " *
        "this parametrisation carries no linear coefficient for coordinate " *
        "$coordinate. The amplitude conversion such a set would give is exactly zero, " *
        "which places every point of every amplitude axis at the origin."))

    coefficients = poly.coefficients
    order in axes(coefficients, 2) || throw(ArgumentError(
        "`order` is $order and the coefficient array has $(size(coefficients, 2)) " *
        "order blocks."))
    # The linear column, over whichever axes remain. A stochastic `W` carries a trailing
    # word axis; the linear displacement is the empty word, which is the first entry of
    # every `WordSet`.
    column = ndims(coefficients) == 4 ? view(coefficients, :, order, slot, 1) :
             view(coefficients, :, order, slot)
    if row === nothing
        peak = maximum(abs, column)
    else
        row in axes(column, 1) || throw(ArgumentError(
            "`row` is $row and the state has $(length(column)) rows."))
        peak = abs(column[row])
    end
    iszero(peak) && throw(ArgumentError(
        "The linear coefficient is identically zero " *
        (row === nothing ? "over every row" : "at row $row") *
        ", so the amplitude conversion would be zero and every amplitude would be " *
        "reported at the origin."))

    scale = float(factor) * peak / float(reference_length)
    axis = label === nothing ? "max|φ₁ z₁| / L" : String(label)
    return AmplitudeMap(scale, float(peak), float(reference_length), float(factor),
        row === nothing ? nothing : Int(row), axis)
end

end # module
