# test/fit_steps/runtests.jl — the identification ("the fit", Chapter 7 of the thesis; `MORFETransients.Identification.identify`,
# src/Fitting/FittedParametrisation.jl), one test set per step of the chapter.
# Not in the package's default run. On request:
#     julia --project=test test/runtests.jl fit                          the whole group, from the package's runner
#     julia --project=test test/fit_steps/runtests.jl                    the same group alone
#     FIT_FILES=1,4,s julia --project=test test/fit_steps/runtests.jl    only some files (1-6 = the steps, s = the swimmer)
#     (r = refinement flags, x = rejected trial steps, t = the truncation specification,
#      v = the gauge row and the identified model's invariants,
#      b = the damping bound and the choice on validation records of Chapter 8)
# Every model is analytic (the two masses, a single cubic oscillator) and simulated in the tests (fit_models.jl), with fixed
# seeds; only the swimmer's regression reads stored records, and it is skipped when they are missing.
using Test, LinearAlgebra, Random, Statistics, MORFETransients
isdefined(@__MODULE__, :FP) || @eval const FP = MORFETransients.Identification

include("fit_models.jl")

const _FIT_FILES = [("1", "test_fit_1_records.jl"), ("2", "test_fit_2_linear.jl"),
    ("3", "test_fit_3_masters.jl"),
    ("4", "test_fit_4_resonant.jl"), ("5", "test_fit_5_words.jl"), (
        "6", "test_fit_6_stage.jl"),
    ("r", "test_fit_refine.jl"), ("x", "test_fit_rejected_step.jl"), ("t", "test_fit_truncation_spec.jl"),
    ("v", "test_fit_review_1214.jl"), ("b", "test_damping_bound.jl"),
    ("s", "test_fit_swimmer_regression.jl")]
const _FIT_SEL = let s = strip(get(ENV, "FIT_FILES", ""))
    isempty(s) ? [k for (k, _) in _FIT_FILES] : String.(strip.(split(s, ",")))
end

@testset "Chapter 7: the identification, step by step" begin
    for (k, f) in _FIT_FILES
        k in _FIT_SEL || continue
        t0 = time()
        include(f)
        @info "fit_steps: $f done in $(round(time() - t0; digits = 1)) s"
    end
end
