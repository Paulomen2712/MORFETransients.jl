# The first-order Stratonovich–Heun reference, transcribed.
#
# **This is a copy, and it is deliberate.** The live definition is
# `examples/common/Runs.jl:594-728`; once it is in
# `src/FullOrderReference/FullOrderReference.jl`, the three functions below
# should be deleted and the package's own `integrate_full_order` called instead. Until
# then the alternative is for this test directory to `include` the examples layer, which
# drags in a plotting stack and an HDF5 binary that a package test must not need.
#
# The transcription is verbatim apart from the name (`heun_first_order`, so that it cannot
# be confused with the package function) and the dropped docstring.

using LinearAlgebra: lu, ldiv!
using MORFE.FullOrderModel: NthOrderModel

function heun_first_order(
        model,
        y0::AbstractVector,
        increments::AbstractMatrix{<:Number};
        substeps::Integer = 1,
        external_state = nothing
)
    base = deterministic_model(model)
    model_order(model) == 1 || throw(ArgumentError(
        "`heun_first_order` handles first-order models; this one is order " *
        "$(model_order(model))."))
    B0 = hasproperty(base, :B0) ? base.B0 : base.linear_terms[1]
    B1 = hasproperty(base, :B1) ? base.B1 : base.linear_terms[2]
    external_size = external_system_size(base)
    if external_size > 0
        external_state === nothing && throw(ArgumentError(
            "This model has $external_size external coordinate(s); pass " *
            "`external_state`."))
    end
    substeps >= 1 || throw(ArgumentError("`substeps` must be at least 1."))

    dimension = model_dimension(model)
    channels = load_count(model) + 1
    steps = size(increments, 2)
    factorisation = lu(Matrix{ComplexF64}(B1))
    state = Vector{ComplexF64}(y0)
    trajectory = Matrix{ComplexF64}(undef, dimension, steps + 1)
    @views trajectory[:, 1] .= state

    stage = similar(state)
    slope = similar(state)
    corrector = similar(state)
    work = similar(state)
    increment = zeros(ComplexF64, channels)

    for step in 1:steps
        @inbounds for channel in 1:channels
            increment[channel] = increments[channel, step] / substeps
        end
        for _ in 1:Int(substeps)
            _heun_slope!(slope, work, model, base, factorisation,
                state, increment, B0, external_state)
            @. stage = state + slope
            _heun_slope!(corrector, work, model, base, factorisation,
                stage, increment, B0, external_state)
            @. state = state + (slope + corrector) / 2
        end
        @views trajectory[:, step + 1] .= state
    end
    return trajectory
end

function _heun_slope!(
        slope, scratch, model, base, factorisation, state, increment, B0,
        external_state)
    fill!(slope, zero(eltype(slope)))
    fill!(scratch, zero(eltype(scratch)))
    scratch .= -B0 * state
    for order in 2:max_degree(model)
        MORFETransients.StochasticModel.evaluate_nonlinear_terms!(
            scratch, base, order, (state,), external_state)
    end
    @. slope += scratch * increment[1]
    for letter in 1:(length(increment) - 1)
        fill!(scratch, zero(eltype(scratch)))
        for order in 0:max_degree(model)
            evaluate_load_force_terms!(
                scratch, model, letter, order, (state,), external_state)
        end
        @. slope += scratch * increment[letter + 1]
    end
    ldiv!(factorisation, slope)
    return slope
end

# The companion lift of a second-order model, as a first-order stochastic model on the
# stacked state `[x; ẋ]`. `linear_first_order_matrices` returns `(A, B)` for `B U̇ = A U`,
# and `NthOrderModel` takes `(B₀, B₁)` for `B₁ U̇ = -B₀ U`, hence `-A`.
# The lifted *nonlinear* terms cannot be derived from the second-order ones: a
# `MultilinearMap` is a closure over an index layout, and `(3, 0)` on two blocks and `(3,)`
# on one stacked vector are different closures. The caller supplies them — the drift's as
# `nonlinear_terms`, each channel's as one entry of `noise_nonlinear_terms` — and the
# linear blocks, which *are* derivable, are lifted here.
function companion_lift(
        model::StochasticFullOrderModel{2};
        nonlinear_terms = (),
        noise_nonlinear_terms = ntuple(_ -> (), load_count(model))
)
    base = deterministic_model(model)
    A, B = MORFE.FullOrderModel.linear_first_order_matrices(base)
    dimension = model_dimension(base)
    lifted_base = if base.external_system === nothing
        # An empty nonlinear tuple cannot carry the order, so the linear-only constructor
        # spells it (order 1 for two linear operators).
        isempty(nonlinear_terms) ?
        NthOrderModel((Matrix{ComplexF64}(-A), Matrix{ComplexF64}(B))) :
        NthOrderModel((Matrix{ComplexF64}(-A), Matrix{ComplexF64}(B)), nonlinear_terms)
    else
        isempty(nonlinear_terms) ?
        linear_model((Matrix{ComplexF64}(-A), Matrix{ComplexF64}(B)), base.external_system) :
        MORFE.FullOrderModel.NthOrderModel(
            (Matrix{ComplexF64}(-A), Matrix{ComplexF64}(B)),
            nonlinear_terms, base.external_system)
    end
    diffusions = map(1:load_count(model)) do letter
        noise = load_contribution(model, letter)
        block = zeros(ComplexF64, 2 * dimension, 2 * dimension)
        @views block[(dimension + 1):end, 1:dimension] .= noise.linear_terms[1]
        @views block[(dimension + 1):end, (dimension + 1):end] .= noise.linear_terms[2]
        LoadContribution(lifted_base;
            linear_terms = (block,), nonlinear_terms = noise_nonlinear_terms[letter])
    end
    return StochasticFullOrderModel(lifted_base, Tuple(diffusions))
end
