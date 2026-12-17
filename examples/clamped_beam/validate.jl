# validate.jl (clamped beam): checks the walkthrough's numbers against the stored ones; a failed check ends with an error.
#
#     julia --project=examples examples/clamped_beam/validate.jl               about five minutes
#     julia --project=examples examples/clamped_beam/validate.jl full=yes      also runs the full model again (about ten minutes)
#
# 1. The part without loads is MORFE.jl's: the coefficients of R on this mesh, against MORFE.jl's own build.
# 2. The reduced model's error against the stored run of the full model, and the one with the load projected.
# 3. (full=yes) The full model's run, made again, against the stored one.
using Test
const STORED_ERROR_WORDS, STORED_ERROR_PROJECTED = 0.0371, 0.0757
include(joinpath(@__DIR__, "walkthrough.jl"))

@testset "the clamped beam against its stored numbers" begin
    W, R_morfe = parametrise(model, spectral, 5; options = ParametrisationOptions(; show_progress = false))
    degree = [sum(e) for e in R_morfe.poly.multiindex_set.exponents]
    ours, theirs = R.poly.coefficients, R_morfe.poly.coefficients
    odd = isodd.(degree)                           # the beam is symmetric about its mid-plane: the even coefficients are zero but for round-off
    deviation = maximum(abs.(ours[:, odd] .- theirs[:, odd])[k] / abs(theirs[:, odd][k]) for k in eachindex(theirs[:, odd]) if theirs[:, odd][k] != 0)
    println("R of the beam against MORFE.jl's: largest relative difference of a coefficient ", deviation)
    @test R.poly.multiindex_set.exponents == R_morfe.poly.multiindex_set.exponents
    @test deviation < 1.0e-8
    @test maximum(abs, ours[:, .!odd]) < 1.0e-12 && maximum(abs, theirs[:, .!odd]) < 1.0e-12
    @test error_words ≈ STORED_ERROR_WORDS rtol = 5.0e-3
    @test error_projected ≈ STORED_ERROR_PROJECTED rtol = 5.0e-3
    if "full=yes" in ARGS
        again = run_full_model(beam, hammer_load, readout, hammer, DURATION; dt = STEP, substeps = SUBSTEPS)
        @test again ≈ full rtol = 1.0e-6
    end
end
