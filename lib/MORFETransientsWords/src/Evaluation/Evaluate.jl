# =============================================================================
# The strategies
# =============================================================================

"""
    EvaluationStrategy

How a solved pair is turned into a trajectory. Two concrete strategies — [`Windowed`](@ref),
the signature chart read over the whole path, and [`Integrated`](@ref), the `(z, q)` chart's reduced SDE
stepped as one coupled system — named so that a page selects one instead of composing it.

They are *not* two approximations of one thing ranked by accuracy. `Windowed` contracts the
chart against the signature of the whole path, one window from the start, its truncation
governed by `μ = ρ(A)·T` — the reader of charts whose words carry memory (the single-master
chart, a fitted chart);
`Integrated` steps the kept band as state and reads the chart's empty word.
"""
abstract type EvaluationStrategy end

@doc raw"""
    Windowed(; rows = nothing, words = true)

The signature chart read over **one window, the whole path**: the signature accumulates by
streaming Chen concatenation from the first step to the last and is never reset, so the reduced
coordinates live on one continuous chart and the truncation error is governed by `μ = ρ(A)·T`
over the whole horizon. There is no restart period: a restarted reading is a model of the thesis,
not an option of the evaluator.

# `rows`

Reconstruct only these physical rows. A reading of a tip needs three rows of an 8 910-row
manifold; reconstructing all of them at every step to read three would be most of the
online cost on the blade. The reduced path
is untouched — `R` does not see the rows — and `states` comes back `(length(rows), ORD, n + 1)`,
indexed by position in `rows`.

# `words`

`words = false` zeroes every cross term `W_{γ,I}` (`|γ| ≥ 1, |I| ≥ 1`) before the evaluation
([`zero_cross_terms`](@ref)): the deterministic chart on the reduced flow with the full `R`, a control that shows what
the words of `W` add.
"""
struct Windowed <: EvaluationStrategy
    rows::Union{Nothing, Vector{Int}}
    words::Bool
end

function Windowed(; rows::Union{Nothing, AbstractVector{<:Integer}} = nothing, words::Bool = true)
    return Windowed(rows === nothing ? nothing : collect(Int, rows), words)
end

# `Windowed(Inf)` (the one window, written as a duration) is still accepted, for callers that
# have not dropped the argument (example pages 10, 11, 24b, 25 and 28); any finite window is the removed
# restart option.
function Windowed(window::Real; kwargs...)
    isinf(window) && window > 0 || throw(ArgumentError(
        "`Windowed($window)`: the restart option was removed; the evaluator reads one " *
        "window over the whole path. Call `Windowed(; rows, words)`."))
    return Windowed(; kwargs...)
end

@doc raw"""
    Integrated(chart; rows = nothing)

The evaluator of a master-set chart: the chart's reduced SDE on `y = (z, q)` stepped as **one
coupled system**, and the full state reconstructed from the chart on `rows`. `chart` is a solved pair —
`(W, R)` or anything with fields `W` and `R` — and is meant to be a [`MasterSet`](@ref MORFETransientsWords.WordParametrisationMethod.MasterSet) chart: `z` the
master pair, `q` the kept transverse pairs, every letter word bordered on every kept row (so `W`'s
letter words hold only the content outside the kept band and the kept band's letter content is in `R`).

**The step.** The reduced path is [`integrate_reduced_trajectory`](@ref)'s exponential Stratonovich–Heun
on the whole of `R`: the linear drift `Λ` (the kept coordinates' eigenvalues — every one of them,
`z` and `q`) integrated exactly by `e^{ΛΔt}` (an exponential Heun step with `φ₁` weights, `WordIntegration/StepOperators.jl`;
not a Lawson step), the chart's polynomial coupling `R(z, q)` —
`q` acting on `z` and `z` on `q` — and the letters through `φ₁(ΛΔt)` on the trapezoid. The letters are
read through the signature, carried over the whole record (the kept band is state: no memory is left
for a window to hold), so a deep `R` — the Lévy area of two white letters — is read at every word;
a level-one `R` reads only the increments.

**The reconstruction.** `U = W_∅(y)` on `rows`: the chart's empty word. No word coefficient of `W` is
read: on a `MasterSet` chart there is none on the kept band (every letter word borders on every kept
row), so the content outside the kept band that the letter words carry is not reconstructed.

**Special cases, by the chart it is handed.** On `deterministic_shadow(W, R; noise_column = :full)` of
a `MasterSet` chart (the words deleted, the projected forcing kept) it is R2\*, the multi-master
deterministic chart; on the single-master shadow it is deterministic MORFE with projected forcing (R1);
on a `MasterSet` chart whose `q` is every transverse pair it is the modal SDE of the whole state.

`rows` restricts the reconstruction (the reduced path does not see it). The `Trajectory` carries the
whole `y = (z, q, external)` in `z`; there is no signature history and no closure history.
"""
struct Integrated{T, WT, RT} <: EvaluationStrategy
    W::WT
    R::RT
    rows::Union{Nothing, Vector{Int}}
    graph::Matrix{T}                 # (n_out·ORD, nmon): W_{γ,∅} on the output rows
end

_chart_pair(chart::Tuple) = (chart[1], chart[2])
_chart_pair(chart) = (chart.W, chart.R)

function Integrated(chart; rows::Union{Nothing, AbstractVector{<:Integer}} = nothing)
    W, R = _chart_pair(chart)
    W isa StochasticParametrisation && R isa StochasticReducedDynamics ||
        throw(ArgumentError(
            "`Propagated(chart)` takes a solved pair: `(W, R)` or anything with fields `W` and `R`; got " *
            "$(typeof(W)) and $(typeof(R))."))
    word_set(W.poly) == word_set(R.poly) || throw(ArgumentError(
        "`W` and `R` carry different word sets; they come from one solve."))
    C = W.poly.coefficients
    n, ord, nmon = size(C, 1), size(C, 2), size(C, 3)
    kept = rows === nothing ? collect(1:n) : collect(Int, rows)
    all(r -> 1 <= r <= n, kept) ||
        throw(ArgumentError("`rows` must lie in 1:$n; got $kept."))
    T = promote_type(eltype(C), ComplexF64)
    block(word) = Matrix{T}(vcat((C[kept, o, :, word] for o in 1:ord)...))
    graph = block(EMPTY_WORD_ID)
    return Integrated{T, typeof(W), typeof(R)}(W, R, rows === nothing ? nothing : kept, graph)
end

# =============================================================================
# The result
# =============================================================================

"""
    Trajectory

One evaluation, with everything the metrics and the figures read and nothing they have to
recompute.

| Field | Shape | What it is |
|:--|:--|:--|
| `times` | `steps + 1` | the sample times, `range(0, n·dt; length = n+1)` |
| `z` | `(NVAR, steps + 1)` | the reduced path, column 1 the initial state |
| `states` | `(N, ORD, steps + 1)` | the reconstruction |
| `signatures` | `(n_words, steps + 1)` or `nothing` | the history the propagator itself used |
| `strategy` | — | the strategy this came from, kept so a figure can label itself |
| `provenance` | — | `(driver_id, seed, dt, …)`; `Integrated` adds `k`, the kept transverse pairs (externals not counted) |

**`states` carries the model's own `(dimension, order)` block layout at every sample**, so
a first-order model's reconstruction is `(N, 1, steps + 1)` and a second-order model's is
`(N, 2, steps + 1)` — slice `[:, 1, :]` for the displacements and `[:, 2, :]` for the
velocities, which is the layout `reconstruct_trajectory` and the second-order full-order
reference already return. Nothing is collapsed on the
way out: a page that wants a matrix takes `[:, 1, :]` itself, as it does today, and
`pathwise_error` accepts the three-axis form directly.

**`signatures` is the propagator's own history and is never recomputed.** A trajectory and
a signature history that disagree are a defect with no symptom, and the propagator returns the
pair for that reason.
"""
struct Trajectory{T <: Number, S <: EvaluationStrategy, P <: NamedTuple}
    times::Vector{Float64}
    z::Matrix{T}
    states::Array{T, 3}
    signatures::Union{Nothing, Matrix{T}}
    strategy::S
    provenance::P
end

# The two propagation paths allocate their own element types -- `IntegrationCache`'s for
# the reduced path, `CoefficientPropagationCache`'s for a resummed reconstruction -- and
# on every model in the tree both are `ComplexF64`, so this promotion is the identity and
# `convert` returns the same arrays. It is here because "both are ComplexF64 today" is a
# fact about the models, not about the code, and a `Trajectory` whose `z` and `states`
# disagreed on element type would fail to construct several frames from the cause.
function _trajectory(
        times, z, states, signatures, strategy, provenance)
    T = promote_type(eltype(z), eltype(states))
    return Trajectory(
        times,
        convert(Matrix{T}, z),
        convert(Array{T, 3}, states),
        signatures === nothing ? nothing : convert(Matrix{T}, signatures),
        strategy, provenance)
end

function Base.show(io::IO, trajectory::Trajectory)
    n = length(trajectory.times)
    print(io, "Trajectory(", nameof(typeof(trajectory.strategy)), ", ",
        size(trajectory.states, 1), "×", size(trajectory.states, 2), " states over ",
        n, " samples)")
    return nothing
end

# =============================================================================
# `evaluate_trajectory`
# =============================================================================

@doc raw"""
    evaluate_trajectory(W, R, driver, y0; strategy, dt = driver.dt) -> Trajectory
    evaluate_trajectory(W, R, increments::AbstractMatrix, y0; strategy, dt, …)
        -> Trajectory

Run one of the package's evaluators on a solved pair and a driving path.

  - `W`, `R` — the solved parametrisation and reduced dynamics, from one solve. They carry
    one word set, and a pair carrying two is refused by `IntegrationCache` rather than
    reconciled.
  - `driver` — anything carrying an `increments` matrix, a `dt`, and optionally a `name`
    and a `seed`; `examples/common/Drivers.jl`'s `DriverSpec` is one. The matrix method is
    the same call with no assumption about the type.
  - `y0` — the initial reduced state, length `NVAR`. It includes the frozen external
    coordinates: a model carrying a noise scale `σ` has `y0[end] = σ` and never `0` unless
    the intent is to switch the forcing off.

# Keywords

  - `strategy` — required; [`Windowed`](@ref) or [`Integrated`](@ref). There is no default:
    which evaluator a page runs is the page's subject often enough that guessing it is the
    wrong service. The rows to reconstruct are the strategy's.
  - `dt` — the integration step. Defaults to the driver's own, or for the matrix method to
    `increments[1, 1]`, which *is* `dt`: row one of an increment matrix is the drift
    channel. A `dt` that differs from any row-one entry (by more than `1e-12 max(|dt|, 1)`)
    is refused: the propagators step with row one, and `dt` only builds `times`.
  - `driver_id`, `seed` — recorded in `provenance`. Taken from the driver when there is
    one.
  - `every` — an output stride (default `1`): the chart is evaluated, and the `Trajectory`
    returned, on the samples `1:every:(n_steps + 1)` only; the reduced path is integrated at
    every step as before. With the strategy's `rows` this is the output-only evaluator — a
    declared set of DOFs at a declared rate. The returned columns are the full evaluator's to
    the bit.

# What is guaranteed about the numbers

Nothing here is a new integrator. `Windowed` is exactly

```julia
z, signatures = integrate_reduced(R, y0, increments, cache)
states = reconstruct_trajectory(W, z, signatures, cache)
```

`Integrated` is `integrate_reduced_trajectory` on the whole record followed by the
reconstruction its docstring states. A page routed through `evaluate_trajectory` prints the digits
the composition prints.

# The reduced state is re-seeded from itself and from nothing else

`z` is never re-anchored from the full-order state, from a projection of one, or from an anchor trajectory — the guard table
of `examples/25_transients_validation/main.jl` exists because that is the specific way this
figure set has been made to look right while being wrong.
"""
function evaluate_trajectory(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        increments::AbstractMatrix{<:Number},
        y0::AbstractVector;
        strategy::EvaluationStrategy,
        dt::Real = _default_dt(increments),
        driver_id = nothing,
        seed = nothing,
        every::Integer = 1
)
    n_steps = size(increments, 2)
    every >= 1 || throw(ArgumentError("`every` must be at least 1; got $every."))
    n_steps >= 1 || throw(ArgumentError(
        "`increments` has no steps; it is $(size(increments)) and must be " *
        "`(channels, n_steps)` with `n_steps ≥ 1`."))
    dt > 0 || throw(ArgumentError("`dt` must be positive; got $dt."))
    # `dt` builds `times` only: the propagators step with row one (audit row 1), so the two must agree
    spread = maximum(x -> abs(real(x) - dt), @view increments[1, :])
    spread <= 1e-12 * max(abs(dt), one(dt)) || throw(ArgumentError(
        "`dt` = $dt is not row one of the increment matrix (the drift channel, the step every propagator integrates " *
        "with): it differs by $(spread). `times` would not be the integrated times; build the increments with row one = `dt`."))
    # `range(...; length = n_steps + 1)` and not `0:dt:total`, which yields `n_steps + 1`
    # points only when `dt` divides the horizon exactly in binary floating point --
    # `0:0.1:1.0` does not. This is `examples/common/Drivers.jl`'s `times` convention
    # verbatim, so a page's own time axis and a `Trajectory`'s are the same numbers rather
    # than two roundings of them.
    times = collect(range(0.0, Float64(dt) * n_steps; length = n_steps + 1))
    every == 1 && return _evaluate(
        strategy, W, R, increments, y0, Float64(dt), times, driver_id, seed)
    return _evaluate(strategy, W, R, increments, y0, Float64(dt), times,
        driver_id, seed, 1:every:(n_steps + 1))           # a range: its step is the provenance's `every` (audit row 16)
end

function evaluate_trajectory(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics,
        driver,
        y0::AbstractVector;
        strategy::EvaluationStrategy,
        dt::Real = _driver_dt(driver),
        driver_id = _driver_id(driver),
        seed = _driver_seed(driver),
        every::Integer = 1
)
    return evaluate_trajectory(W, R, _driver_increments(driver), y0;
        strategy, dt, driver_id, seed, every)
end

# Row 1 of an increment matrix is the drift channel and *is* `dt` — `DriverSpec` checks
# that on construction, calling a non-constant row a transposed matrix. Reading it here is
# what lets the matrix method have the same default as the driver method rather than
# demanding a keyword the caller would copy from the matrix anyway.
function _default_dt(increments::AbstractMatrix)
    dt = real(increments[1, 1])
    # Reading one entry is only correct if the drift row is constant. A driver built by
    # `force_increments(grid, …)` on a non-uniform grid has a varying row-one, and taking
    # its first entry silently re-times the whole trajectory — every later time is wrong
    # and nothing complains. Refuse that rather than integrate it.
    row = @view increments[1, :]
    if !isempty(row)
        spread = maximum(abs, real.(row) .- dt)
        spread <= 1e-12 * max(abs(dt), one(dt)) || throw(ArgumentError(
            "`evaluate_trajectory` needs a uniform time grid: row one of the increment " *
            "matrix is the drift channel and must be a constant `dt`, but it varies by " *
            "$(spread) around $(dt). Build the increments on a uniform grid (an explicit `dt` must " *
            "equal row one as well)."))
    end
    return dt
end

# The four accessors that stand in for a driver protocol. `src/` may not name `DriverSpec`
# — it lives in `examples/common/` — so a driver is whatever answers these. `increments`
# and `dt` are required and say so; `name` and `seed` are provenance and default to
# `nothing`, because a hand-built driver has neither and should not have to invent them.
function _driver_increments(driver)
    hasproperty(driver, :increments) || throw(ArgumentError(
        "`evaluate_trajectory` was handed a driver of type $(typeof(driver)) with no " *
        "`increments` field. A driver here is anything carrying an `(m + 1) × n_steps` " *
        "increment matrix and a `dt`; pass the matrix itself if you have no such object."))
    return driver.increments
end

function _driver_dt(driver)
    hasproperty(driver, :dt) || throw(ArgumentError(
        "`evaluate_trajectory` was handed a driver of type $(typeof(driver)) with no " *
        "`dt` field. Pass `dt` explicitly, or pass the increment matrix, whose first " *
        "row is the drift channel."))
    return driver.dt
end

_driver_id(driver) = hasproperty(driver, :name) ? driver.name : nothing
_driver_seed(driver) = hasproperty(driver, :seed) ? driver.seed : nothing

# -----------------------------------------------------------------------------
# `Windowed` — the contraction evaluator
# -----------------------------------------------------------------------------

function _evaluate(
        strategy::Windowed, W, R, increments, y0, dt, times, driver_id, seed, columns = nothing)
    W_used, R_used = strategy.words ? (W, R) : (b = zero_cross_terms(W, R); (b.W, b.R))
    W_used = strategy.rows === nothing ? W_used : _restrict_rows(W_used, strategy.rows)
    cache = IntegrationCache(W_used, R_used)
    z, signatures = integrate_reduced(R_used, y0, increments, cache)
    # the output stride: the chart on the returned samples only
    columns === nothing ||
        (z = z[:, columns]; signatures = signatures[:, columns]; times = times[columns])
    states = reconstruct_trajectory(W_used, z, signatures, cache)
    provenance = columns === nothing ? (; driver_id, seed, dt, words = strategy.words) :
                 (;
        driver_id, seed, dt, words = strategy.words, every = step(columns))
    return _trajectory(times, z, states, signatures, strategy, provenance)
end

# -----------------------------------------------------------------------------
# `Integrated` — the (z, q) chart stepped as one coupled system
# -----------------------------------------------------------------------------

function _evaluate(
        strategy::Integrated, W, R, increments, y0, dt, times, driver_id, seed, columns = nothing)
    (strategy.W === W || strategy.W.poly.coefficients == W.poly.coefficients) &&
    (strategy.R === R || strategy.R.poly.coefficients == R.poly.coefficients) ||
        throw(ArgumentError(
            "`Propagated` was built on another chart than the `(W, R)` handed to `evaluate_trajectory`."))
    n_steps = size(increments, 2)
    T = eltype(strategy.graph)
    cache = IntegrationCache(T, W, R)
    z = integrate_reduced_trajectory(R, y0, increments, cache)
    columns === nothing || (z = z[:, columns]; times = times[columns])
    rows = strategy.rows === nothing ? size(W.poly.coefficients, 1) : length(strategy.rows)
    ord = size(W.poly.coefficients, 2)
    states = Array{T, 3}(undef, rows, ord, size(z, 2))
    _reconstruct_propagated!(states, strategy, z)
    band = master_modes(W)
    n_kept = size(R)                                   # ROM: the masters, without the external rows (audit row 17)
    n_z = band === nothing ? n_kept : band.n_z
    provenance = (; driver_id, seed, dt, k = (n_kept - n_z) ÷ 2)
    columns === nothing || (provenance = merge(provenance, (; every = step(columns))))   # audit row 16
    return _trajectory(times, z, states, nothing, strategy, provenance)
end

# `U = W_∅(y)` on the strategy's rows at every sample: one monomial fill, one gemv.
function _reconstruct_propagated!(
        states::AbstractArray{T, 3}, strategy::Integrated, z::AbstractMatrix) where {T}
    mset = strategy.W.poly.multiindex_set
    monomials = Vector{T}(undef, length(mset))
    powers = [Vector{T}(undef, Int(e) + 1) for e in strategy.W.poly.max_exponents]
    out = Vector{T}(undef, size(strategy.graph, 1))
    n_out = size(states, 1)
    for s in axes(states, 3)
        fill_monomials!(monomials, powers, mset, view(z, :, s))
        mul!(out, strategy.graph, monomials)
        @inbounds for o in axes(states, 2), i in 1:n_out

            states[i, o, s] = out[(o - 1) * n_out + i]
        end
    end
    return states
end
