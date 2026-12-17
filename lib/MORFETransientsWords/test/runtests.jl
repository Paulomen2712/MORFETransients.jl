using MORFE
using MORFETransients
using MORFETransientsWords
using Test
using Random
using LinearAlgebra
using SparseArrays

# Same `GROUP` gating as the parent package: `GROUP=words_and_polynomials julia
# --project=test test/runtests.jl` runs one group, and the unset default runs all of them.
const GROUP = get(ENV, "GROUP", "all")

should_run(group) = GROUP == "all" || GROUP == group

# The slow group: the files measured at more than a minute each (per file, on the full suite). They run only
# when asked for — `julia --project=test test/runtests.jl slow` or `Pkg.test(test_args = ["slow"])`, with or without
# `GROUP`, or `SLOW_TESTS=1` — and keep their place in their group when they do.
const RUN_SLOW = "slow" in ARGS || get(ENV, "SLOW_TESTS", "0") == "1"
function include_slow(path)
    RUN_SLOW ? include(path) :
    (@info "slow group, not run (pass `slow` to run it): $path"; nothing)
end

# The extension's suite: the word axis's
# tests, in groups. Run under the core's test environment, which lists both packages:
#     julia --project=test lib/MORFETransientsWords/test/runtests.jl          (every group; `slow` adds the slow files)
#     GROUP=words_and_polynomials julia --project=test lib/MORFETransientsWords/test/runtests.jl
# The core's suite is test/runtests.jl (the product chart, the evaluator, the kernel-route fit, the full-order reference,
# statistics).
const RUN_FULL = true
# (the group `retired` ran retired/test_ensemble_metrics.jl, which needs the absent retired/ folder of the package; removed; the retired tests
# left the repository)

RUN_FULL && @testset "MORFETransients Tests" begin
    if should_run("parametrisation")
        @testset "Parametrisation" begin
            include("Parametrisation/test_parametrisation.jl")
            include("Parametrisation/test_assembly.jl")
            include("Parametrisation/test_lower_order_couplings.jl")
            include_slow("Parametrisation/test_cohomological_problem.jl")
            include_slow("Parametrisation/test_analytic_examples.jl")
            include("Parametrisation/test_deep_r_memory_in_chart.jl")
            # The equivalence test for stochastic external systems: it is here rather than in
            # `references/` because it compares two `src/` constructions against each other
            # rather than checking a page's printed number.
            include_slow("Parametrisation/test_external_sde.jl")
            include("Parametrisation/test_solve_cost_counts.jl")
            # Page 28's hand-derived level-1 parametric coefficients on the
            # single-master chart.
            include("Parametrisation/test_parametric_level1.jl")
            # The tower-decay diagnostic, and the additive tower (A_⊥)^k Π_⊥ B⁻¹ G it reads.
            include("Parametrisation/test_tower_decay.jl")
            # Every deep and mixed word coefficient of page 20's chart against
            # the independent Chen–Fliess / shuffle oracle, slot by slot (to 1e-10; ≈ 2 min).
            include_slow("Parametrisation/test_word_oracle.jl")
            # The one truncation rule `joint_order = N` — sub-series, the rectangle alias, the ε-slope.
            include("Parametrisation/test_joint_truncation.jl")
            # The multi-master chart y = (z, q) — S1–S3 and gate G2
            # (q-linear slots against MORFE's multi-master solve), and gate G1 (k = all on the
            # linear chain: the single-master chart with the tower moved into R_q).
            include_slow("Parametrisation/test_masters_chart.jl")
            include_slow("Parametrisation/test_masters_gate1.jl")
            # G1, G2 and G4 once more on the MasterSet chart (Windowed carries (z, q)).
            include("Parametrisation/test_masters_wired.jl")
            # The MasterSet solve's letter words against the chart-gauge ablation.
            include("Parametrisation/test_kept_letters.jl")
        end
        @testset "Stochastic metrics" begin
            include_slow("Validation/test_invariance_error.jl")
            include("Validation/test_multichannel_and_order.jl")
            # The five figure metrics: T24, T25, T26 and T31. They are here rather than
            # in `test/examples/` because they are `src/` code — the whole point of the
            # metrics not living in a figure builder is that they are assertable without
            # a plotting stack.
            include("Validation/test_metrics.jl")
            # The cloud projected on the kept modes or the tail,
            # and the ladder wrapper `cloud_ladder`.
            include("Validation/test_cloud_subspace.jl")
            # The two readings a page takes of its own sweep, kept in `src/`: `log_slope`
            # and `cubic_linear_ratio`. Both are asserted on synthetic data with a
            # known answer, which is what a metric in `examples/` could not be.
            include("Validation/test_sweep_readings.jl")
            # The spectral estimator, shared by the
            # blade and the car examples. Asserted against closed forms — the OU
            # Lorentzian, Parseval, a first-order filter's transfer function — rather
            # than against another estimate, because an estimator validated against the
            # model it is used to test cannot visibly fail.
            include("Metrics/test_spectra.jl")
        end
        # The spectrum from the coefficients and its estimator, against the Python prototype's fixtures.
        @testset "Reduced propagation" begin
            include("Propagation/test_reduced_propagation.jl")
        end
        # The word chart in product form: its tests are the core suite (test/core); the comparisons with the retired modal kernel
        # chart are in test/retired (group `retired`).
        # The implicit-midpoint step by Newton's method on an assembled tangent, and the tangent's check.
        # The deep-R runtime —
        # `integrate_reduced_trajectory!` with `R` above word level one (A2) against the plain
        # (z, J) Heun loop (A3), the `:deep` solve through it (A5) — and `src/Fitting/`'s T1–T3, T5, T6
        # on the same oracle loop. Both files run standalone too; their top-level names are
        # prefixed (`deep_*`, `fit_*`, `oracle_*`), so including them here clashes with nothing.
        @testset "Deep-R runtime" begin
            include_slow("Reduced/test_deep_r_runtime.jl")
        end
        @testset "Coefficient propagation" begin
            include_slow("Propagation/test_coefficient_propagation.jl")
            include_slow("Propagation/test_modal_propagation.jl")
            # The one evaluator, `Integrated(chart)` — the (z, q) chart stepped as one coupled
            # system; the gates Continuous on the linear chain and channel off ⇒ deterministic MORFE, and its own
            # (R2* on the shadow, q acting on z).
            # `test_coefficient_propagation.jl` and `test_modal_propagation.jl` test the oracle and
            # the row-A control themselves, which live in `Support/TestEvaluators.jl`.
            include_slow("Propagation/test_propagated.jl")
            # E1a: the parametric return block.
            include("Propagation/test_masters_restart.jl")
            # `Windowed(h; words)` and `Integrated` behind `evaluate_trajectory` — bit-identical
            # to the paths they name; the closure measured against them.
            include("Propagation/test_consolidation.jl")
        end
        # The controls of the multiplicative chapter.
        @testset "Controls" begin
            include("Propagation/test_controls.jl")
            # Which evaluators read the cross terms. One cross
            # term is moved by +1.0; `propagate_modal` and `Continuous` (test oracles) are
            # bit-identical, `Windowed` moves.
            include("Propagation/test_evaluators_read_words.jl")
        end
        # The evaluation strategies. The last testset is a record block on page 25's own
        # configuration and costs about 160 s.
        @testset "Evaluation strategies" begin
            include_slow("Propagation/test_evaluate.jl")
        end
    end
    # The dense validation behind the example pages. Separate from `parametrisation`
    # because it is keyed to a published example rather than to a source module: a page
    # whose printed claim stops holding should fail here by name.
    if should_run("references")
        @testset "Example references" begin
            # Demo 07 first, because it is the calibration: the only quantitative
            # theory-versus-measurement comparison in the repository, on a closed form,
            # with no solver and no model in it. A failure here means the convergence
            # claim every page below cites is not holding, which is a different and
            # larger fact than any one page failing.
            # `01`-`04` are combinatorial counts and exact algebraic identities -- no
            # measured threshold appears in any of them.
            include("references/test_example_01.jl")
            include("references/test_example_02.jl")
            include("references/test_example_03.jl")
            include("references/test_example_04.jl")
            include("references/test_example_05.jl")
            include("references/test_example_06.jl")
            include("references/test_example_07.jl")
            # 11 before the applied pages: it is the smallest fixture in the set, and
            # its first testset asserts two *exact* properties — the load's norm shares
            # and the internal-resonance detunings — so a failure there is a construction
            # defect and not a tolerance, which is worth seeing before anything larger.
            include_slow("references/test_example_11.jl")
            # 24 and 25: the bounded-variation coverage. Adding a reference file here is part of
            # writing one.
            include("references/test_example_24.jl")
            include_slow("references/test_example_25.jl")
            # 25b: the capped word ladder (≤ 2 driver letters, L = 11) on set B — the coefficients'
            # norm per word length and the four inputs' errors pinned.
            # 25b and 28 read page 28's recorded signal (examples/28_multiplicative_chain/data/record_bv_2026-09-15.csv)
            # and 28 also page 28's stored results; neither is in this repository or in the data bundle. The record's maker
            # script (data/make_record.jl of the older package) needs examples/common/Common.jl and StableRNGs, which are
            # gone, so it cannot make the record again: both tests are skipped, and counted as broken, until the files come back.
            record_28 = normpath(joinpath(@__DIR__, "..", "..", "..", "examples", "28_multiplicative_chain", "data",
                "record_bv_2026-09-15.csv"))
            if isfile(record_28)
                include("references/test_example_25b.jl")
            else
                @info "references/test_example_25b.jl skipped: page 28's record $record_28 is missing"
                @test_skip isfile(record_28)
            end
            include("references/test_example_27.jl")
            # Page 28's three-row ablation (references/test_example_28.jl) pinned page 28's stored results, which are not in this
            # repository: moved to test/retired/references/ (README.md there).
        end
    end
    # The FEM gates.
    # Skipped unless `FEM_GATES=1`, and then only under `--project=examples` (the Ferrite
    # stack); see `test/FEM/runtests.jl`.
    if should_run("fem")
        @testset "FEM gates" begin
            include("FEM/runtests.jl")
        end
    end
    if should_run("words_and_polynomials")
        @testset "Words and polynomials" begin
            @testset "Words" begin
                include("Words/test_words.jl")
                include("Words/test_review_1214.jl")   # word_degree and the WordSet index
                include("Words/test_review_1214_b2.jl")   # addendum 2: L05-08, L06-17, L06-11, L08-11/14/20, audit library 2
            end
            @testset "Word factorisations" begin
                include("Words/test_word_factorisations.jl")
            end
            # Chapter 4 on the two masses: a convolution against its series in time letters, and the shuffle identities.
            @testset "The two masses: convolutions and shuffles" begin
                include("Words/test_two_masses_letters.jl")
            end
            # The shuffle counters' width is the word set's.
            @testset "Shuffle counters" begin
                include("Words/test_shuffle_counter.jl")
            end
            # The `word_rule` keyword and the one rule that restricts, `:input`. Two
            # of its four testsets run a solve, which is why this line and not
            # auto-discovery — the claim being asserted is that the solver and the
            # metrics need no change, so their absence from this group would be the
            # part of the claim nothing checked.
            @testset "Word rules" begin
                include("Words/test_word_rules.jl")
            end
            # Theorem A — time-leading words are zero; the builder drops
            # them where the closure allows and the solver writes the rest as zeros.
            @testset "Theorem A" begin
                include("Words/test_theorem_a.jl")
            end
            # Shuffle counts beyond Int64 (the solver's Int128 plans on long word sets) are
            # decoded and assembled as Float64; A(72, 2) solves and agrees with A(64, 2) on its words.
            @testset "Long-word multiplicities" begin
                include_slow("Words/test_long_word_multiplicity.jl")
            end
            @testset "StratonovichPolynomials" begin
                include("StratonovichPolynomials/test_stratonovich_polynomials.jl")
            end
            @testset "Finite-window signature API" begin
                include("StratonovichPolynomials/test_window_signatures.jl")
            end
        end
    end
end
