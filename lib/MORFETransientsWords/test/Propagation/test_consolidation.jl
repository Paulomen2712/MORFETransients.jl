module ConsolidationTests

# What `evaluate_trajectory` runs is the composition it names, to the bit.
#   `Windowed(; rows, words)` is `integrate_reduced` + `reconstruct_trajectory` (one window);
#   `words = false` is the same evaluation on
#   `zero_cross_terms`; `rows` is a slice of the full reconstruction. `Integrated(chart; rows)`
#   is `integrate_reduced_trajectory` over one window and the rows of `W_∅(y)`. `Windowed(h; closure)` is measured against the row-A control
#   (`propagate_modal` with the feedback off, `test/Support/`) and the gap reported: the two share
#   the linear slave modes and differ in the integrator and in the restart of the words.

using LinearAlgebra
using Random: MersenneTwister
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector
using Printf

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))
include(joinpath(@__DIR__, "chain_fixture.jl"))

const EPS = 0.3
const DT, N_STEPS = 0.002, 1000
function increments_for(chain; seed = 7, rate = 0.5, gust_scale = 0.05)
    inc = brownian_matrix(N_STEPS, DT; seed)
    inc[2, :] .*= gust_scale
    times = DT .* (0:(N_STEPS - 1))
    return vcat(inc, reshape(rate .* cos.(3 .* times) .* DT, 1, :))
end
function pairs_modes(chain, pairs)
    let slots = vcat([[2p - 1, 2p] for p in pairs]...)
        CP.ModalSubspace(chain.values[slots], chain.right[:, slots], chain.left[:, slots], chain.base)
    end
end
gap(a, b) = maximum(abs, a .- b) / max(maximum(abs, b), eps())

chain = chain_model(; multiplicative = EPS, localised = true, kappa2 = 0.2)
sol = chain_solution(chain; order = 3, word_degree = 4)
inc = increments_for(chain)
y0 = ComplexF64[0.02, 0.02, 1.0]

# the composition `Windowed` names, by hand
function by_hand(W, R)
    cache = IntegrationCache(W, R)
    z, signatures = integrate_reduced(R, y0, inc, cache)
    return z, reconstruct_trajectory(W, z, signatures, cache)
end

@testset "Windowed(h; words, rows) is the composition it names, to the bit" begin
    # one window (the finite-`h` cases went with the restart option)
    g = evaluate_trajectory(sol.W, sol.R, inc, y0; strategy = Windowed(), dt = DT)
    z, states = by_hand(sol.W, sol.R)
    @test g.states == states && g.z == z
    @test g.provenance.words == true
    c = evaluate_trajectory(
        sol.W, sol.R, inc, y0; strategy = Windowed(; words = false), dt = DT)
    bz = zero_cross_terms(sol.W, sol.R)
    d = evaluate_trajectory(bz.W, bz.R, inc, y0; strategy = Windowed(), dt = DT)
    @test c.states == d.states && c.provenance.words == false
    @test c.states != g.states                       # the cross terms are read by the windowed reader
    @test_throws ArgumentError Windowed(-1.0)
    @test_throws ArgumentError Windowed(0.0)
    # rows
    r = evaluate_trajectory(
        sol.W, sol.R, inc, y0; strategy = Windowed(; rows = [1, 4]), dt = DT)
    full = evaluate_trajectory(sol.W, sol.R, inc, y0; strategy = Windowed(), dt = DT)
    @test r.states == full.states[[1, 4], :, :] && r.z == full.z
end

@testset "Propagated(chart; rows) is the chart's integrate_reduced_trajectory and its reconstruction" begin
    # the composition, by hand: the reduced path over one window, the rows of W_∅(y)
    t = evaluate_trajectory(
        sol.W, sol.R, inc, y0; strategy = Integrated(sol; rows = [1, 2]), dt = DT)
    cache = IntegrationCache(sol.W, sol.R)
    z = integrate_reduced_trajectory(sol.R, y0, inc, cache)
    @test t.z == z
    mono(y) = [prod(y .^ e) for e in sol.W.poly.multiindex_set.exponents]
    by_hand = cat(
        (coefficients(sol.W)[[1, 2], :, :, WD.EMPTY_WORD_ID][:, 1, :] * mono(z[:, s])
        for s in axes(z, 2))...;
        dims = 2)
    @test maximum(abs, t.states[:, 1, :] .- by_hand) <= 1e-14 * maximum(abs, by_hand)
    @test t.signatures === nothing
    # rows are a slice of the full reconstruction (to round-off: the row block's gemv sums in its own order)
    full = evaluate_trajectory(sol.W, sol.R, inc, y0; strategy = Integrated(sol), dt = DT)
    @test maximum(abs, full.states[[1, 2], :, :] .- t.states) <=
          1e-14 * maximum(abs, t.states) && full.z == t.z
    # another chart is refused
    other = chain_solution(chain; order = 3, word_degree = 2)
    @test_throws ArgumentError evaluate_trajectory(
        other.W, other.R, inc, y0; strategy = Integrated(sol), dt = DT)
end

end # module
