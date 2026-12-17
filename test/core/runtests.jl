# The core suite: the product chart's method, its letters and hits,
# the stochastic model, the full-order reference, statistics and the kernel-route fit.
#     julia --project=test test/core/runtests.jl                          (the arch regression skipped)
#     FEM_GATES=1 julia --project=examples test/core/runtests.jl          (with the arch regression)
# `test/runtests.jl` runs it by default (`slow`: the full-order reference's slow files; `retired`: the retired modules).
using Test

@testset "Core" begin
    t0 = time()
    @testset "product chart (three-mass chain)" begin
        include(joinpath(@__DIR__, "test_core_product_chart.jl"))
    end
    @testset "letters (four-mass chain)" begin
        include(joinpath(@__DIR__, "test_core_letters.jl"))
    end
    @testset "arch" begin
        include(joinpath(@__DIR__, "test_core_arch.jl"))
    end
    # beyond MORFE.jl's assumptions: non-symmetric operators, inner resonances, velocity and acceleration sensors
    @testset "non-symmetric operators (true left modes)" begin
        include(joinpath(@__DIR__, "test_core_nonsymmetric.jl"))
    end
    @testset "the bordered solve at exact inner resonances" begin
        include(joinpath(@__DIR__, "test_core_bordered.jl"))
    end
    @testset "velocity and acceleration sensors" begin
        include(joinpath(@__DIR__, "test_core_sensors.jl"))
    end
    # MORFE.jl models: terms of any degree, a MORFEFerrite model, models of order 1 and 3
    @testset "multilinear terms of any degree (MORFE.jl model, against its own parametrisation)" begin
        include(joinpath(@__DIR__, "test_core_morfe_degree.jl"))
    end
    @testset "a MORFEFerrite model as it is (the arch through both paths)" begin
        include(joinpath(@__DIR__, "test_core_morfe_fem.jl"))
    end
    @testset "loads and sensors at a place of a mesh, and MORFE.jl's call on an assembled model" begin
        include(joinpath(@__DIR__, "..", "ext", "test_ferrite_entry.jl"))
    end
    @testset "models of order 1 and 3 (MORFE.jl models in second-order form)" begin
        include(joinpath(@__DIR__, "test_core_morfe_order.jl"))
    end
    # the native order-p build and the invariance residual
    @testset "the kept fields and the invariance residual" begin
        include(joinpath(@__DIR__, "test_core_residual.jl"))
    end
    @testset "the native order-p build: the general path, first-order form" begin
        include(joinpath(@__DIR__, "test_core_native.jl"))
    end
    @testset "the native order-p build on MORFE.jl models (against the rewrite and MORFE.jl)" begin
        include(joinpath(@__DIR__, "test_core_native_morfe.jl"))
    end
    @testset "a MORFE.jl model with loads: MORFE.jl's call, runs in time, reading the result" begin
        include(joinpath(@__DIR__, "test_front_door.jl"))
    end
    @testset "the native order-p build: a load that multiplies the slices" begin
        include(joinpath(@__DIR__, "test_core_native_letters.jl"))
    end
    @testset "the native order-p build: real eigenvalues in the kernel (step 2f)" begin
        include(joinpath(@__DIR__, "test_core_native_real_kernel.jl"))
    end
    # the rest of the core
    @testset "the stochastic model" begin
        include(joinpath(@__DIR__, "..", "Model", "test_stochastic_model.jl"))
    end
    @testset "the full-order reference" begin
        include(joinpath(@__DIR__, "..", "Propagation", "test_full_order_reference.jl"))
        include(joinpath(@__DIR__, "..", "Propagation", "test_reference_floor.jl"))
        include(joinpath(@__DIR__, "..", "FullOrderReference", "test_newton_midpoint.jl"))
    end
    @testset "statistics" begin
        include(joinpath(@__DIR__, "..", "Statistics", "test_statistics.jl"))
    end
    @testset "the product chart against its word form" begin
        include(joinpath(@__DIR__, "..", "Propagation", "test_product_chart_word_form.jl"))
    end
    @testset "the two masses of the thesis (Chapters 3 to 5)" begin
        include(joinpath(@__DIR__, "test_thesis_two_masses.jl"))
    end
    @testset "the two masses: the statements of Chapter 4" begin
        include(joinpath(@__DIR__, "test_thesis_two_masses_ch4.jl"))
    end
    @testset "master sets, many masters, the instant of a hit" begin
        include(joinpath(@__DIR__, "test_core_hit_instant.jl"))
        include(joinpath(@__DIR__, "test_core_many_masters.jl"))
        include(joinpath(@__DIR__, "test_core_master_rule.jl"))
        include(joinpath(@__DIR__, "test_core_admissible_sets.jl"))
        include(joinpath(@__DIR__, "test_core_decay_condition.jl"))
    end
    # brought back from test/set_aside (13 December 2026, the test review's section (d)): the only tests of pruning, the block sizes,
    # the selection rules, four build and run options, the spectrum from the chart's own kernels and two kernel-route fit files
    @testset "pruning, block sizes and the selection rules" begin
        include(joinpath(@__DIR__, "test_core_pruning.jl"))
        include(joinpath(@__DIR__, "test_core_block_sizes.jl"))
        include(joinpath(@__DIR__, "test_core_selection.jl"))
    end
    @testset "options: the kernel's readout rule, the outer-resonance test, the screen's window, the blow-up stop" begin
        include(joinpath(@__DIR__, "test_core_kernel_readout.jl"))
        include(joinpath(@__DIR__, "test_core_outer_option.jl"))
        include(joinpath(@__DIR__, "test_core_screen_option.jl"))
        include(joinpath(@__DIR__, "test_core_stop_options.jl"))
    end
    # the review of 14 December 2026: wrong results without an error in candidate_1213b (S07-23, S07-14, S07-31, S08-01, S10-02,
    # S02-01, S05-01)
    @testset "the review of 14 December 2026" begin
        include(joinpath(@__DIR__, "test_review_1214.jl"))
        include(joinpath(@__DIR__, "test_review_1214_b2.jl"))   # addendum 2: S01-31, SR1-01, SR2-06, SR4-01, SR4-19, S09-27, S03-30, audit 10/22/29/35
    end
    @info "core suite: $(round(time() - t0; digits = 1)) s"
end
