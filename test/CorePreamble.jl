# The core's test preamble: MORFE's module aliases, the core's `StochasticModel`, and the two helpers
# that read no word. The word axis's preamble, `lib/MORFETransientsWords/test/TestPreamble.jl`, includes this file first.
using Random: MersenneTwister

const MI = MORFE.Multiindices
const FOM = MORFE.FullOrderModel
const MLM = MORFE.MultilinearMaps
const MLT = MORFE.MultilinearTerms
const RES = MORFE.Resonance
const PM = MORFE.ParametrisationMethod
const PO = MORFE.ParametrisationObjects

const SFOM = MORFETransients.StochasticModel

# The core's internals the tests call by name (not exported), imported here (moved from TestPreamble.jl's list).
using MORFETransients: path_increments, triangular_force_increments, external_ou_step!,
                       load_scale_coordinate, row_scale_coordinates, row_scale_factors,
                       ReferenceWithFloor

function brownian_matrix(n_steps, dt; seed = 4)
    increments = zeros(Float64, 2, n_steps)
    increments[1, :] .= dt
    increments[2, :] .= sqrt(dt) .* randn(MersenneTwister(seed), n_steps)
    return increments
end

function scalar_term(coefficient, arity)
    body = arity == 2 ?
           (res, a, b) -> (res[1] += coefficient * a[1] * b[1]) :
           (res, a, b, c) -> (res[1] += coefficient * a[1] * b[1] * c[1])
    return MLM.MultilinearMap(
        body; multiindex = (arity,), order = 1,
        multiplicity_external = 0, fully_asymmetric = false)
end
