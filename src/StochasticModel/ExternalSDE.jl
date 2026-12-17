# ---------------------------------------------------------------------------
# External coordinates with their own stochastic dynamics
# ---------------------------------------------------------------------------
#
# The general external system, as against `LoadScale.jl`'s degenerate one. An
# `ExternalSystem` already carries a drift `dr = g(r) dt`; this file adds the diffusion
# that makes it an SDE, and nothing else. It knows about words and coefficients only
# through the one matrix `CoefficientSeeding.jl` reads off it.
#
# Why the frozen scale coordinate is part of the object rather than the caller's
# business: see the docstring of `StochasticExternalSystem`. It is the same design
# decision as `LoadScale.jl`, taken once more one level up.

@doc raw"""
    StochasticExternalSystem(drift, diffusion; scale_coordinate = external_system_size(drift))

External coordinates driven by their own Stratonovich SDE

```math
d\theta = g(\theta)\,dt + Q\,\sigma \circ dB,
\qquad d\sigma = 0,\quad \sigma_0 = 1 .
```

`drift` is the MORFE `ExternalSystem` carrying `g`; `diffusion` is `Q`, one row per
external coordinate and one column per Brownian channel. `scale_coordinate` names the
frozen coordinate `σ` that carries the additive diffusion, and it defaults to the last
external coordinate.

# Why a frozen coordinate appears in an *additive* diffusion

`Q` is constant, and a constant has no monomial to carry it. That is exactly the
degree-zero problem that produced the deleted "bigraded halo": admit a degree-zero
coefficient and `|γ + eᵢ - β|` climbs the monomial
degree, the word recurrence stops being triangular, and a parallel machinery has to be
built to hold the pieces. `LoadContribution` refuses degree-zero terms for that reason
and names the noise-scale coordinate as their replacement; this type takes the same
decision one level up. Writing `Q ∘ dB` as `Q σ ∘ dB` with `dσ = 0, σ₀ = 1` makes the
seeded reduced coefficient

```math
R_{\theta\text{-row},\; e_\sigma,\; (\ell)} \;=\; Q_{\cdot,\ell}
```

a *degree-one* coefficient at a *one-letter* word. Nothing in the transport, in the
level-1 support of `R`, or in the activity masks changes, and both evaluators stay valid.

The consequence for a caller is that a stochastic external system always carries its own
scale coordinate: `external_system_size` counts it. [`external_sde`](@ref) appends it for
you.

# One scale coordinate per driven row

`row_scales[r]` names the frozen coordinate row `r`'s diffusion is seeded at — the
monomial `e_{row_scales[r]}` its reduced coefficient `R_{r, e_{row_scales[r]}, (ℓ)} = Q_{rℓ}`
is written at — and is `0` for a row with no diffusion. By default every driven row is
seeded at the one `scale_coordinate`, which ties every external coordinate's noise scale to
the same σ: on the turbine blade the speed parameter θ's diffusion then rides the *gust's* σ,
and an evaluation at σ ≠ σ₀ rescales the speed noise with the gust.
`row_scales` lets θ carry a frozen scale of its own, so a σ-scan at fixed θ leaves the θ
channel unchanged; [`external_sde`](@ref)`(…; separate_scales = true)` builds that layout.
`scale_coordinate` stays the system's default scale — the last coordinate, the σ an
additive `load_scale_channel` reads.

# Validation

Every scale coordinate — the default one and every entry of `row_scales` — must really be
frozen: zero eigenvalue, zero row in the drift polynomial, and a zero row of its own in
`Q`. A scale coordinate that moved would make the seeded coefficient a function of time,
and the seeding writes it once. A row with a nonzero diffusion must name a scale.

`LOAD_SCALE_SYSTEM` is the `Q = 0` case of this type, and the package still spells it
that way: a model with no external diffusion takes exactly the code path it took before
this type existed.
"""
struct StochasticExternalSystem{N_EXT, T, D}
    drift::D
    diffusion::Matrix{T}
    scale_coordinate::Int
    row_scales::Vector{Int}
end

function StochasticExternalSystem(
        drift::ExternalSystem{N_EXT},
        diffusion::AbstractMatrix;
        scale_coordinate::Integer = N_EXT,
        row_scales::Union{Nothing, AbstractVector{<:Integer}} = nothing
) where {N_EXT}
    size(diffusion, 1) == N_EXT || throw(DimensionMismatch(
        "The external diffusion has $(size(diffusion, 1)) rows; the external system " *
        "has $N_EXT coordinates."))
    size(diffusion, 2) >= 1 || throw(ArgumentError(
        "The external diffusion needs at least one Brownian channel; got a " *
        "$(size(diffusion, 1))x$(size(diffusion, 2)) matrix. A driftless external " *
        "system is `ExternalSystem` on its own."))
    scale = Int(scale_coordinate)
    1 <= scale <= N_EXT || throw(ArgumentError(
        "scale_coordinate must be in 1:$N_EXT; got $scale."))
    _assert_frozen_scale(drift, diffusion, scale, N_EXT)
    # The per-row assignment: by default every row with a diffusion is seeded at the one
    # default scale; a row without one names no scale.
    rows = row_scales === nothing ?
           [any(!iszero, @view(diffusion[r, :])) ? scale : 0 for r in 1:N_EXT] :
           collect(Int, row_scales)
    length(rows) == N_EXT || throw(DimensionMismatch(
        "`row_scales` has $(length(rows)) entries; the external system has $N_EXT " *
        "coordinates (one entry per row, 0 for a row without diffusion)."))
    for r in 1:N_EXT
        driven = any(!iszero, @view(diffusion[r, :]))
        if rows[r] == 0
            driven && throw(ArgumentError(
                "External coordinate $r carries a diffusion row but `row_scales[$r]` names " *
                "no frozen scale coordinate for it."))
            continue
        end
        1 <= rows[r] <= N_EXT || throw(ArgumentError(
            "`row_scales[$r]` = $(rows[r]) is not an external coordinate in 1:$N_EXT."))
        rows[r] == r && throw(ArgumentError(
            "External coordinate $r names itself as its own scale coordinate; a scale " *
            "coordinate is frozen and a driven row is not."))
        driven || continue
        rows[r] == scale || _assert_frozen_scale(drift, diffusion, rows[r], N_EXT)
    end
    stored = Matrix(diffusion)
    return StochasticExternalSystem{N_EXT, eltype(stored), typeof(drift)}(
        drift, stored, scale, rows)
end

function _assert_frozen_scale(drift, diffusion, scale, N_EXT)
    iszero(drift.eigenvalues[scale]) || throw(ArgumentError(
        "External coordinate $scale is named as a frozen noise scale, but its " *
        "eigenvalue is $(drift.eigenvalues[scale]). The scale coordinate carries the " *
        "additive diffusion as a degree-one monomial and the seeding writes it once, " *
        "so it must satisfy `dsigma = 0`."))
    all(iszero, @view(drift.linear_matrix[scale, :])) || throw(ArgumentError(
        "External coordinate $scale is named as a frozen noise scale, but the drift's " *
        "linear matrix has a nonzero row there. See the eigenvalue message above: the " *
        "scale coordinate must satisfy `dsigma = 0`."))
    all(iszero, @view(drift.first_order_dynamics.coefficients[scale, :])) ||
        throw(ArgumentError(
            "External coordinate $scale is named as a frozen noise scale, but the " *
            "drift polynomial has a nonzero row there. The scale coordinate must " *
            "satisfy `dsigma = 0`."))
    all(iszero, @view(diffusion[scale, :])) || throw(ArgumentError(
        "External coordinate $scale is named as a frozen noise scale, but it carries " *
        "its own diffusion row. `dsigma = 0` has no diffusion: the scale coordinate is " *
        "what makes the *other* rows' additive diffusion degree one."))
    return nothing
end

"""
    external_sde(eigenvalues, diffusion; separate_scales = false) -> StochasticExternalSystem

The common case, with the frozen scale coordinate appended for you.

`eigenvalues` are the decoupled linear rates of the *driven* external coordinates and
`diffusion` is their additive diffusion, `length(eigenvalues)` rows by one column per
Brownian channel. The returned system has `length(eigenvalues) + 1` coordinates: the
last one is the frozen `σ` of [`StochasticExternalSystem`](@ref), with a zero diffusion
row of its own.

An Ornstein–Uhlenbeck coordinate of rate `κ` and intensity `q` on channel one is

```julia
external_sde((-kappa,), reshape([q], 1, 1))
```

and the reduced initial state then carries `θ₀` and `σ₀ = 1` in its two external entries.

**`separate_scales = true` gives every driven coordinate a frozen scale of its own**:
the layout is then `(θ_1 … θ_N, σ_1 … σ_N, σ)` — `2N + 1` coordinates — with row
`r` seeded at its own `σ_r` (`row_scales[r] = N + r`) and the last coordinate `σ` the
default scale an additive `load_scale_channel` reads. The OU coordinate above then
carries `(θ₀, σ_θ = 1, σ₀)`, its diffusion `q σ_θ` frozen whatever `σ` is set to.
"""
function external_sde(
        eigenvalues::NTuple{N, <:Number},
        diffusion::AbstractMatrix;
        separate_scales::Bool = false
) where {N}
    size(diffusion, 1) == N || throw(DimensionMismatch(
        "`diffusion` has $(size(diffusion, 1)) rows; `eigenvalues` names $N driven " *
        "external coordinates."))
    T = promote_type(ComplexF64, eltype(diffusion))
    if separate_scales
        drift = ExternalSystem(ntuple(
            i -> i <= N ? ComplexF64(eigenvalues[i]) : ComplexF64(0), Val(2N + 1)))
        padded = zeros(T, 2N + 1, size(diffusion, 2))
        @views padded[1:N, :] .= diffusion
        rows = vcat([any(!iszero, @view(diffusion[r, :])) ? N + r : 0 for r in 1:N],
            zeros(Int, N + 1))
        return StochasticExternalSystem(drift, padded; scale_coordinate = 2N + 1,
            row_scales = rows)
    end
    drift = ExternalSystem(ntuple(
        i -> i <= N ? ComplexF64(eigenvalues[i]) : ComplexF64(0), Val(N + 1)))
    padded = zeros(T, N + 1, size(diffusion, 2))
    @views padded[1:N, :] .= diffusion
    return StochasticExternalSystem(drift, padded; scale_coordinate = N + 1)
end

function external_sde(eigenvalues::AbstractVector, diffusion::AbstractMatrix; kwargs...)
    external_sde(Tuple(eigenvalues), diffusion; kwargs...)
end

"""
    external_drift(system::StochasticExternalSystem) -> ExternalSystem

The deterministic half, unchanged — the same object the base model carries.
"""
external_drift(system::StochasticExternalSystem) = system.drift

"""
    external_diffusion(system::StochasticExternalSystem) -> AbstractMatrix
    external_diffusion(model::StochasticFullOrderModel) -> Union{Nothing, AbstractMatrix}

`Q`, one row per external coordinate and one column per Brownian channel. On a model it
is `nothing` when the model has no external diffusion, which is every model built before
[`StochasticExternalSystem`](@ref) existed and every one built without it since.
"""
external_diffusion(system::StochasticExternalSystem) = system.diffusion

"""
    load_scale_coordinate(system::StochasticExternalSystem) -> Int

Which external coordinate is the frozen `σ` that carries the additive diffusion — the
system's default scale. A row seeded elsewhere says so in [`row_scale_coordinates`](@ref).
"""
load_scale_coordinate(system::StochasticExternalSystem) = system.scale_coordinate

"""
    row_scale_coordinates(system::StochasticExternalSystem) -> Vector{Int}

For every external coordinate, the frozen coordinate its diffusion row is seeded at
(`0` for a row without diffusion). See `StochasticExternalSystem`'s "one scale coordinate
per driven row".
"""
row_scale_coordinates(system::StochasticExternalSystem) = system.row_scales

"""
    row_scale_factors(system::StochasticExternalSystem, external_state) -> Vector

The factor each diffusion row is multiplied by in the SDE the reduced model integrates:
`external_state[row_scales[r]]` for a driven row, `1` for a row without diffusion. The
reference side multiplies `Q` by this, row by row, so both sides integrate one equation.
"""
function row_scale_factors(system::StochasticExternalSystem, external_state::AbstractVector)
    return [s == 0 ? one(eltype(external_state)) : external_state[s]
            for s in system.row_scales]
end

external_system_size(::StochasticExternalSystem{N_EXT}) where {N_EXT} = N_EXT
load_count(system::StochasticExternalSystem) = size(system.diffusion, 2)

# ---------------------------------------------------------------------------
# Integrating the external SDE — the reference side
# ---------------------------------------------------------------------------

@doc raw"""
    external_ou_step!(next, midpoint, current, system, increment, time_step) -> next

One step of the external Stratonovich SDE

```math
d\theta = A\theta\,dt + Q\,\sigma \circ dB ,
```

written **exactly** for the linear drift `A` this type stores, and evaluated at the
midpoint for the caller that needs a force there.

`A` is diagonal in the stored basis (`ExternalSystem` triangularises on construction and
`external_sde` builds a purely diagonal system), so the step is per coordinate

```math
\theta_e^{n+1} = e^{\lambda_e \Delta t}\,\theta_e^{n}
 + \varphi_1(\lambda_e \Delta t)\sum_\ell Q_{e\ell}\,\Delta B^\ell ,
\qquad \varphi_1(x) = (e^x - 1)/x ,
```

with `midpoint` the same expression at `Δt/2` and half the increment. The kick is carried
through `φ₁(λΔt)`, **the same segment map `ModalClosure.jl` applies to the slave modes and
`OnlineIntegration.jl` to the reduced state** — the increment is read as a uniform rate over
the segment and transported by `e^{λ(Δt − s)}`, which is exact for a piecewise-linear path.
An undecayed kick (`Q ΔB`, no `φ₁`) against the reduced side's Heun `Q ΔB (1 + λΔt/2)`
leaves a θ-consistency gap of exactly `Δt/(2τ_c)` (5.000e-4 on the blade's OU input, every
seed). `increment` is the
propagator's own per-step column — entry 1 is `dt`, entries `2:end` are the Brownian
letters — so **the reference and the ROM read the same path**, which is the whole point of
serialising increments rather than re-rolling them.

The scale coordinate needs no special case: its eigenvalue is zero and its row of `Q` is
zero, both checked when the system is constructed, so `e^{0Δt}σ + 0 = σ`.

Nothing here is called unless `integrate_full_order` is given `evolve_external = true`;
the default path does not touch the external state and is bit-identical to what it was
before this function existed.
"""
function external_ou_step!(
        next::AbstractVector,
        midpoint::AbstractVector,
        current::AbstractVector,
        lambda,
        Q::AbstractMatrix,
        increment::AbstractVector,
        time_step::Real
)
    n_ext = length(current)
    length(next) == n_ext && length(midpoint) == n_ext || throw(DimensionMismatch(
        "`next` and `midpoint` must have length $n_ext."))
    size(Q, 2) == length(increment) - 1 || throw(DimensionMismatch(
        "`Q` has $(size(Q, 2)) Brownian column(s); the increment carries " *
        "$(length(increment) - 1) letter(s) beside `dt`."))
    @inbounds for e in 1:n_ext
        kick = zero(eltype(next))
        half = zero(eltype(next))
        for l in axes(Q, 2)
            kick += Q[e, l] * increment[l + 1]
            half += Q[e, l] * increment[l + 1] / 2
        end
        x = lambda[e] * time_step
        decay = exp(x)
        half_decay = exp(x / 2)
        next[e] = decay * current[e] + _phi1(x) * kick
        midpoint[e] = half_decay * current[e] + _phi1(x / 2) * half
    end
    return next
end

# `φ₁(x) = (exp(x) - 1) / x`, evaluated without cancellation at the origin: the exact convolution
# gain of a constant input rate over one step (also the modal closure's).
function _phi1(x)
    abs(x) <= sqrt(eps(real(float(one(x))))) &&
        return one(x) + x / 2 + x^2 / 6
    return expm1(x) / x
end

# The convenience form, for a caller holding the system itself. `integrate_full_order` does
# not: `StochasticFullOrderModel` stores the padded `Q` and the drift lives on the base
# model's `ExternalSystem`, so the reference side passes the two pieces — and scales `Q` by
# the scale coordinate itself. **This form does the same**, because the equation the
# docstring states is `dθ = Aθ dt + Q σ ∘ dB`: `_seed_external_diffusion!` writes `Q` into
# `R` at the monomial `e_σ`, so the reduced model's θ carries the scale coordinate as a
# factor, and a caller reproducing "the θ the structure saw" must too. Handing the raw `Q`
# to the per-coordinate step integrates a different SDE — a θ series `1/σ₀` times the one
# `integrate_full_order` integrates beside the structure. `σ` is read from
# `current` once: the scale coordinate is frozen (zero eigenvalue, zero diffusion row, both
# checked at construction), so its value is the same at every step.
function external_ou_step!(
        next::AbstractVector,
        midpoint::AbstractVector,
        current::AbstractVector,
        system::StochasticExternalSystem,
        increment::AbstractVector,
        time_step::Real
)
    # Row by row: each driven row is scaled by ITS frozen scale coordinate; with
    # the default layout every row reads the same σ and this is the old `Q .* σ`.
    factors = row_scale_factors(system, current)
    return external_ou_step!(next, midpoint, current,
        external_drift(system).eigenvalues, external_diffusion(system) .* factors,
        increment, time_step)
end
