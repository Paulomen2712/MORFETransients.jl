# The invariance residual sampled into norms: the full state, the master-pair projection, per
# channel and per row (`stochastic_invariance_error_norms`). Split from `ResidualSampling.jl`, which
# holds the sampling laws it draws with.

# The force-space projector onto the kept modes, `B Y (XᴴBY)⁻¹ Xᴴ`, as its two thin
# factors — `(BY, (XᴴBY)⁻¹Xᴴ)` — so it is never formed as an `n × n` matrix. The residual is a
# force (`B·LHS − RHS`), so this is the projector that commutes with the modal split of the
# state: `Xᴴ r` are the residual's modal coordinates.
function _residual_projection_operator(model, W::StochasticParametrisation{ORD}, projector) where {ORD}
    projector isa Tuple && length(projector) == 2 || throw(ArgumentError(
        "a projection needs `(Y, X)`: the state-lifted right and left modes (n·ORD × k) of the band."))
    Y, X = projector
    n = size(W.poly.coefficients, 1)
    size(Y, 1) == n * ORD && size(X) == size(Y) || throw(DimensionMismatch(
        "the projector's modes are $(size(Y)) and $(size(X)); the state has n·ORD = $(n * ORD) rows."))
    base = deterministic_model(model)
    BY = Matrix{ComplexF64}(undef, size(Y))
    block = Matrix{ComplexF64}(undef, n, ORD)
    for j in axes(Y, 2)
        stochastic_B!(block, reshape(ComplexF64.(Y[:, j]), n, ORD), base)
        BY[:, j] .= vec(block)
    end
    gram = Matrix{ComplexF64}(X)' * BY
    return (; BY, coordinates = gram \ Matrix{ComplexF64}(X)')
end

# the residual projected on the band, in place (every channel)
function _project_residual!(residual::AbstractArray{<:Any, 3}, modal)
    for channel in axes(residual, 3)
        r = vec(view(residual, :, :, channel))
        r .= modal.BY * (modal.coordinates * r)
    end
    return residual
end

# the master pair's projection operator of a chart that carries its band
function _band_operators(model, W::StochasticParametrisation)
    band = master_modes(W)
    band === nothing && return nothing
    return (;
        masters = _residual_projection_operator(
        model, W, (band.right[:, 1:band.n_z], band.left[:, 1:band.n_z])))
end

function _projection_summary(pointwise, channel_pointwise)
    n = length(pointwise)
    return (; median = nan_median(pointwise), pointwise,
        by_channel = [sqrt(sum(abs2, @view channel_pointwise[:, c]) / n)
                      for c in axes(channel_pointwise, 2)],
        channel_pointwise)
end

"""
    stochastic_invariance_error_norms(model, W, R; n_samples = 200, amplitude = 1.0, path_amplitude = nothing, scales = nothing,
        return_samples = false, rng, coordinate_weights = nothing, path_steps = RESIDUAL_PATH_STEPS) -> NamedTuple

The invariance residual of the chart `W` with the reduced dynamics `R` against the full-order `model` (the stochastic
invariance equation of Chapter 4 of the thesis), sampled at `n_samples` random points of the reduced state at `amplitude` and random driving paths
(`path_amplitude`, default from `amplitude`, or the windows of `scales::ResidualScales`): the residual norms — total, relative, per
noise channel and per row of the first-order form — their medians, and with `return_samples` the samples themselves.
`path_steps = RESIDUAL_PATH_STEPS` (16): the steps of each sampled driving path.

Evaluate `‖residual‖₂` over a cloud of `(z, path)` samples, both scaled by
`amplitude`. Returns `max`, `mean`, `rms`, the raw `pointwise` norms, and
`by_channel` -- the RMS norm of each Stratonovich channel separately, which is
what says whether a defect is in the drift or in a particular noise field.

# The relative fields

`relative` and `by_channel_relative` divide by the size of the largest term the
invariance equation asserts cancels at that same `(z, J)` -- a backward error.
An absolute residual is a number nobody has a threshold for; a backward error
has exactly one, `eps`, and it is the only form in which channels carrying
different physical units can be ranked against each other.

**And its roundoff floor stops moving.** The absolute floor is
`1e3 * eps * maximum(abs, W)`, which on the turbine blade is 6.2e15 and grows by
1e17 across the word ladder -- which is why that page had to widen its amplitude
sweep upward into territory where the expansion is not valid. The relative floor
is `1e3 * eps` at every rung. Normalising removes the reason the ladder had to be
widened at all.

`term_scale` is the mean denominator per channel, reported so a relative number
can always be turned back into the absolute one it came from.

# `by_row`

`(ORD, channels)`. The residual of an `NthOrderModel{ORD}` has `ORD` rows per
channel, and the companion relations `dU_k = U_{k+1} dt` are **not** the dynamic
equation -- they need not vanish at the same order in `|z|`. Norming over both
and fitting one slope reports whichever row is worse, which for the turbine
blade is the companion row: 2.198 against the dynamic row's 3.497, with the
norm over both fitting 2.381 and the prediction being 4. **Anyone fitting a rate
for `ORD > 1` should split by row first.**

The path realises `W`'s own word grading rather than a fixed Wiener one. A
channel whose letter weighs half the drift letter's is driven as a Wiener
process, `sqrt(dt) * N(0, 1)` per step; every other channel is driven as a
bounded-variation path, `O(dt)` per step and scaled so the accumulated
increment is `amplitude^(letter weight)`. A word of degree `d` therefore
carries a signature of size `amplitude^d` under the default `[2, 1, ..., 1]`
weights and under a bounded-variation grading alike.

`z` is sampled over all `NVAR` reduced coordinates, the prescribed external
block included.

# `return_samples`

`false` by default, and on that path the returned tuple is exactly the one
documented above -- same fields, same values, same type. Passing `true` appends
four fields and changes nothing else:

  * `z_pointwise` -- per-sample `‖z̃‖`, the **master** radius `norm(z[1:size(R)])`.
    The prescribed external block is excluded on purpose: it is not a coordinate
    the expansion is asked to converge in, so including it would put a fixed
    offset under an abscissa that is supposed to go to zero.
  * `residual_pointwise` -- the per-sample residual **arrays**, `(dimension, ORD,
    channels)`, not their norms.
  * `state_pointwise` -- per-sample `‖W(z, J)‖`, the reconstructed state the residual
    was taken at. It is the denominator that turns `L(s̄)⁻¹E` into a *relative*
    physical-state error, which house rule R1 requires of anything drawn.
  * `rayleigh_pointwise` -- per-sample `z̃ᴴ f(z̃) / z̃ᴴ z̃` on the master block, `f` being
    the reduced drift field. Its median over a cloud is the `s̄` at which `L(s̄)` is
    factorised once per cloud rather than once per sample.

`state_pointwise` and `rayleigh_pointwise` re-evaluate `W` and `R` at the sample rather
than reading them out of `stochastic_invariance_error_residual`, which does not return them.
Same functions, same arguments, same numbers -- it is a repeated evaluation, not a second
measurement, and it costs roughly a second residual evaluation per sample. That is why all
four fields sit behind one keyword that is off by default.

Together they are what an error-against-amplitude panel needs and cannot
reconstruct from norms: the abscissa, and an `E` that can still be hit with
`L(s̄)⁻¹` to get a physical-state error. Sampling them from a second sampler in
`examples/` would give a figure whose residuals are a *different measurement*
from every other residual on the page, which is the thing worth avoiding here.

`residual_pointwise` holds `n_samples` dense arrays. At the default 200 that is
fine for a figure and wasteful for a sweep, which is why it is off by default.

# The master-pair projection

The fields above norm the whole residual (the **full state**). A chart solved by
`solve_cohomological_problem` carries its band (`MasterModes`), and then every sample's
residual is also projected — the force-space projector `B Y (XᴴBY)⁻¹ Xᴴ` of the master modes — on
the **master pair** (`z`): `masters`, `(; median, pointwise, by_channel, channel_pointwise)` with
`channel_pointwise[sample, channel]`; `nothing` on a chart built outside the solver.

# `coordinate_weights`

`nothing` (default) draws every reduced coordinate at `amplitude`, bit-for-bit as before. A vector
of positive integers, one per reduced coordinate, draws coordinate `j` at `amplitude^weights[j]` —
the graded sampler a weighted chart needs: for a `MasterSet` chart pass
`master_set_coordinate_weights(ms, p; n_external)`, so `q = O(a^p)`, the scale the chart's `q`-degree-one
truncation assumes. The same random draws are scaled, so a weighted and an unweighted cloud share
their samples.

# `amplitude` and `path_amplitude` are two different cuts

By default the path is scaled by `amplitude` too, so one number grades both the
evaluation point and the driving path. That is the right coupling for
`stochastic_invariance_error_convergence`: its rate is then the combined
truncation order under the word set's own grading, which is the **degree** cut.

Passing `path_amplitude` holds the path at a fixed scale while `amplitude` sweeps
the point. That is the **amplitude** cut, and it is a genuinely different
measurement: it fits the polynomial order of the residual in `|z|` alone, with the
word axis held still. Sweeping both and calling the result an amplitude cut would report
the same number the degree cut already reports.
"""
function stochastic_invariance_error_norms(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation{ORD, NVAR},
        R::StochasticReducedDynamics;
        n_samples::Int = 200,
        amplitude::Real = 1.0,
        path_amplitude::Union{Nothing, Real} = nothing,
        scales::Union{Nothing, ResidualScales} = nothing,
        return_samples::Bool = false,
        rng::AbstractRNG = default_rng(),
        coordinate_weights = nothing,
        path_steps::Int = RESIDUAL_PATH_STEPS
) where {ORD, NVAR}
    # `scales` fixes the path from its window. `scales.amplitudes` is a ladder and this
    # function evaluates one point, so `amplitude` is still the caller's to choose.
    path_amplitude = _resolve_path(scales, path_amplitude)
    # The graded point; `nothing` is the draw of before, bit for bit.
    point_weights = _validated_coordinate_weights(coordinate_weights, NVAR)
    # the master pair's projection, when the chart carries its band
    band = _band_operators(model, W)
    word_set = W.poly.word_set
    channels = load_count(model) + 1
    # `nothing` scales the path with the point, which is what every existing caller
    # wants and what the convergence sweep's *degree* cut measures. Naming a fixed
    # `path_amplitude` decouples them, which is what an *amplitude* cut needs — see the
    # note below on why the two are different measurements.
    path_scale = path_amplitude === nothing ? amplitude : path_amplitude

    z = zeros(ComplexF64, NVAR)
    # The master block. `stochastic_invariance_error_residual` splits `z` at the same index --
    # `z[(size(R) + 1):NVAR]` is its prescribed external block -- so this is that split
    # read from the same place rather than a second convention.
    master = size(R)::Int
    z_pointwise = Vector{Float64}(undef, n_samples)
    state_pointwise = Vector{Float64}(undef, n_samples)
    rayleigh_pointwise = Vector{ComplexF64}(undef, n_samples)
    residual_pointwise = return_samples ? Vector{Array{ComplexF64, 3}}() : nothing
    return_samples && sizehint!(residual_pointwise, n_samples)
    # Reused across samples so the extra fields do not allocate per sample either.
    reconstructed = return_samples ?
                    zeros(ComplexF64, size(W.poly.coefficients, 1), ORD) : nothing
    pointwise = Vector{Float64}(undef, n_samples)
    relative_pointwise = Vector{Float64}(undef, n_samples)
    channel_squares = zeros(Float64, channels)
    channel_relative_squares = zeros(Float64, channels)
    row_squares = zeros(Float64, ORD, channels)
    scales = zeros(Float64, channels)
    scale_sums = zeros(Float64, channels)
    projected = band === nothing ? nothing :
                (; masters = (zeros(n_samples), zeros(n_samples, channels)))

    # Once per call, not once per sample. `Float64` is the element type the per-sample
    # construction resolved to: the sampled path is real, and the plan's own default is
    # `promote_type(eltype(X), Float64)`.
    plan = SignaturePlan(word_set)
    chen_cache = ChenCache(Float64, plan)

    for sample in 1:n_samples
        _sample_stochastic_point!(z, amplitude, rng, point_weights)
        increments = _sample_increments(word_set, path_scale, path_steps, rng)
        signatures = _signatures_of(increments, plan, chen_cache)
        residual = stochastic_invariance_error_residual(
            model, W, R, z, signatures; scales = scales)
        if band !== nothing
            for (name, op) in pairs(band)
                r = _project_residual!(copy(residual), op)
                total, per_channel = projected[name]
                total[sample] = norm(r)
                for channel in 1:channels
                    per_channel[sample, channel] = norm(@view r[:, :, channel])
                end
            end
        end

        z_pointwise[sample] = norm(@view z[1:master])
        if return_samples
            monomials = _monomial_values(W, z)
            fill!(reconstructed, 0)
            _contract_words!(reconstructed, W, monomials, signatures)
            state_pointwise[sample] = norm(reconstructed)
            # The drift channel of the reduced field, contracted against `z̃` on the master
            # block only: the external block is prescribed, not evolved, so it has no rate
            # to contribute. `dot` would mean widening this module's `LinearAlgebra`
            # import, which is a second file; the explicit sum is the same number.
            reduced = WordParametrisationMethod.evaluate_with_signatures(
                R, z, signatures)
            numerator = zero(ComplexF64)
            denominator = 0.0
            for j in 1:master
                numerator += conj(z[j]) * reduced[j, 1]
                denominator += abs2(z[j])
            end
            rayleigh_pointwise[sample] = denominator > 0 ?
                                         numerator / denominator : zero(ComplexF64)
        end
        # `stochastic_invariance_error_residual` allocates a fresh array per call and does not
        # retain it, so this stores rather than aliases; `convert` is a no-op when `T` is
        # already `ComplexF64`, which it is whenever `W`'s coefficients are.
        return_samples && push!(residual_pointwise,
            convert(Array{ComplexF64, 3}, residual))

        pointwise[sample] = norm(residual)
        # The total's denominator is the norm over the per-channel scales, so the total
        # relative error is the total residual measured against the total term size -- not
        # an average of ratios, which would weight a tiny channel as heavily as the drift.
        relative_pointwise[sample] = _safe_relative(
            pointwise[sample], sqrt(sum(abs2, scales)))

        for channel in 1:channels
            channel_norm = norm(@view residual[:, :, channel])
            channel_squares[channel] += channel_norm^2
            channel_relative_squares[channel] += _safe_relative(channel_norm, scales[channel])^2
            scale_sums[channel] += scales[channel]
            for row in 1:ORD
                row_squares[row, channel] += norm(@view residual[:, row, channel])^2
            end
        end
    end

    norms = (
        max = maximum(pointwise),
        mean = sum(pointwise) / n_samples,
        rms = sqrt(sum(abs2, pointwise) / n_samples),
        # BF9 showed the RMS at the top of a 9.34-decade cloud: 4 of 32 samples above it,
        # median three decades below. A median is what makes the quoted number an average
        # rather than a max in disguise, and it is free here where it is not free from the
        # stored artifact -- `pointwise` is kept only at the probe amplitude.
        median = nan_median(pointwise),
        pointwise = pointwise,
        by_channel = sqrt.(channel_squares ./ n_samples),
        relative = sqrt(sum(abs2, relative_pointwise) / n_samples),
        relative_median = nan_median(relative_pointwise),
        relative_pointwise = relative_pointwise,
        by_channel_relative = sqrt.(channel_relative_squares ./ n_samples),
        by_row = sqrt.(row_squares ./ n_samples),
        term_scale = scale_sums ./ n_samples,
        masters = projected === nothing ? nothing :
                  _projection_summary(projected.masters...)
    )
    # Merged rather than branched into two literals, so there is one place where a field
    # is named and the default path cannot drift from the sampled one.
    return_samples || return norms
    return merge(norms,
        (z_pointwise = z_pointwise, residual_pointwise = residual_pointwise,
            state_pointwise = state_pointwise,
            rayleigh_pointwise = rayleigh_pointwise))
end
