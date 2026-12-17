module StochasticCohomologicalProblemTests

using LinearAlgebra
using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

# The solver decomposes a target word once per target-word loop and threads the
# result down; these helpers take that decomposition, not a raw id.
target_of(W, id) = SPM._target_word(W.poly.word_set, Int(id))

function linear_fixture(base_kind::Symbol)
    A = ComplexF64[-0.2 0.0; 0.0 -1.0]
    B = Matrix{ComplexF64}(I, 2, 2)
    base = if base_kind == :first
        NthOrderModel((-A, B))
    elseif base_kind == :nd_order
        NthOrderModel((-A, B))
    else
        error("unknown base kind")
    end
    noise_matrix = ComplexF64[0.1 0.0; 0.4 -0.05]
    noise = LoadContribution(base; linear_terms = (noise_matrix,))
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(1, 2; min_degree = 1)
    eigenvalues = SVector{1, ComplexF64}(-0.2)
    modes = reshape(ComplexF64[1, 0], 2, 1)
    left_modes = copy(modes)
    resonance_set = empty_resonance_set(mset, 1)
    linear_id = monomial_id(mset, SVector(1))
    RES.set_resonance!(resonance_set, 1, linear_id, true)
    return (;
        base,
        model,
        mset,
        eigenvalues,
        modes,
        left_modes,
        resonance_set,
        linear_id
    )
end

function solve_fixture(
        fixture;
        max_word_degree,
        word_degree_caps = nothing,
        letter_weights = nothing,
        deterministic_solution = nothing
)
    return solve_cohomological_problem(
        fixture.model,
        fixture.mset,
        fixture.eigenvalues,
        fixture.modes,
        fixture.left_modes,
        fixture.resonance_set;
        max_word_degree,
        word_degree_caps,
        letter_weights,
        deterministic_solution,
        show_progress = false
    )
end

function deterministic_spectral_data(fixture)
    return SpectralData(;
        diagonal = fixture.eigenvalues,
        right_modes = fixture.modes,
        left_modes = fixture.left_modes)
end

@testset "Per-monomial word-degree caps: the vector form" begin
    mset = all_multiindices_up_to(1, 5; min_degree = 1)
    resolved(caps; default = 10) = SPM._monomial_word_degree_caps(mset, default, caps)
    @test resolved(nothing) == fill(10, 5)
    @test resolved([10, 10, 2, 2, 2]) == [10, 10, 2, 2, 2]
    @test resolved(caps_from_anchors(mset, 10, Dict(1 => 10, 3 => 2))) == [10, 10, 2, 2, 2]
    @test_throws ArgumentError resolved(Dict(1 => 2))                  # the anchors were retired (H-4)
    @test_throws ArgumentError resolved([10, 10, 2, 2])                # one cap per monomial
    @test_throws ArgumentError resolved([10, 10, 2, 2, -1])
    @test_throws ArgumentError resolved([10, 10, 2, 2, 11])
    @test_throws ArgumentError resolved([2, 2, 3, 3, 3])               # increasing with the degree
end

@testset "Stochastic deterministic initialization" begin
    fixture = linear_fixture(:nd_order)
    deterministic_W, deterministic_R = MORFE.solve_parametrisation(   # MORFE `main`'s deterministic solve
        fixture.base,
        fixture.mset,
        deterministic_spectral_data(fixture),
        fixture.resonance_set;
        options = MORFE.ParametrisationOptions(show_progress = false)
    )
    W_snapshot = copy(deterministic_W.poly.coefficients)
    R_snapshot = copy(deterministic_R.poly.coefficients)

    W_internal, R_internal = solve_fixture(fixture; max_word_degree = 3)
    W_seeded, R_seeded = solve_fixture(
        fixture;
        max_word_degree = 3,
        deterministic_solution = (deterministic_W, deterministic_R)
    )
    @test W_internal.poly.coefficients ≈ W_seeded.poly.coefficients
    @test R_internal.poly.coefficients ≈ R_seeded.poly.coefficients
    @test deterministic_W.poly.coefficients == W_snapshot
    @test deterministic_R.poly.coefficients == R_snapshot

    word_set = W_seeded.poly.word_set
    empty_id = word_id(word_set, empty_word())
    drift_id = word_id(word_set, Word(0))
    mixed_drift_id = word_id(word_set, Word(1, 0))

    @test iszero(w_coefficient(W_seeded, fixture.linear_id, drift_id))
    @test r_coefficient(R_seeded, fixture.linear_id, drift_id) ==
          deterministic_R.poly.coefficients[:, fixture.linear_id]
    @test w_coefficient(W_seeded, fixture.linear_id, empty_id) ==
          deterministic_W.poly.coefficients[:, :, fixture.linear_id]
    # Word(0) is the untouched seed, while a longer word ending in zero is a
    # genuine child and is solved normally.
    @test norm(w_coefficient(
        W_seeded, fixture.linear_id, mixed_drift_id)) > 100eps()

    W_level_zero, R_level_zero = solve_fixture(
        fixture;
        max_word_degree = 0,
        deterministic_solution = (deterministic_W, deterministic_R)
    )
    level_zero_words = W_level_zero.poly.word_set
    level_zero_empty = word_id(level_zero_words, empty_word())
    level_zero_drift = word_id(level_zero_words, Word(0))
    for id in eachindex(level_zero_words)
        if id != level_zero_empty
            @test iszero(@view W_level_zero.poly.coefficients[:, :, :, id])
        end
        if id != level_zero_drift
            @test iszero(@view R_level_zero.poly.coefficients[:, :, id])
        end
    end
end

@testset "Word-degree truncation" begin
    fixture = linear_fixture(:nd_order)
    W, _ = solve_fixture(fixture; max_word_degree = 2)
    word_set = W.poly.word_set

    @test Set(word_set) == Set(Word[
        empty_word(), Word(1), Word(0), Word(1, 1)
    ])
    @test all(id -> degree(word_set, id) <= 2, eachindex(word_set))
    @test isnothing(WD.find_in_set(word_set, Word(1, 0)))
    @test isnothing(WD.find_in_set(word_set, Word(0, 1)))
    @test isnothing(WD.find_in_set(word_set, Word(0, 0)))
end

@testset "Per-monomial word truncation through the public solve" begin
    fixture = linear_fixture(:nd_order)
    max_word_degree = 3
    uniform_W, uniform_R = solve_fixture(fixture; max_word_degree)
    empty_W, empty_R = solve_fixture(
        fixture; max_word_degree,
        word_degree_caps = caps_from_anchors(fixture.mset, max_word_degree, Dict{
            Int, Int}()))
    anchored_uniform_W, anchored_uniform_R = solve_fixture(
        fixture; max_word_degree,
        word_degree_caps = caps_from_anchors(fixture.mset, max_word_degree, Dict(2 => 3)))

    @test coefficients(empty_W) == coefficients(uniform_W)
    @test coefficients(empty_R) == coefficients(uniform_R)
    @test coefficients(anchored_uniform_W) == coefficients(uniform_W)
    @test coefficients(anchored_uniform_R) == coefficients(uniform_R)

    default_cache = SPM._build_stochastic_solve_cache(
        fixture.model,
        uniform_W,
        uniform_R,
        fixture.left_modes,
        nothing,
        fixture.resonance_set;
        max_word_degree
    )
    anchored_cache = SPM._build_stochastic_solve_cache(
        fixture.model,
        anchored_uniform_W,
        anchored_uniform_R,
        fixture.left_modes,
        nothing,
        fixture.resonance_set;
        max_word_degree,
        word_degree_caps = caps_from_anchors(fixture.mset, max_word_degree, Dict(2 => 3))
    )
    @test anchored_cache.activity.active_coefficients ==
          default_cache.activity.active_coefficients

    # A one-degree drop per monomial order is dependency-closed, so every
    # retained coefficient agrees with the uniform solve exactly.
    closed_caps = caps_from_anchors(fixture.mset, max_word_degree, Dict(1 => 3, 2 => 2))
    closed_W, closed_R = solve_fixture(
        fixture; max_word_degree, word_degree_caps = closed_caps)
    resolved_caps = SPM._monomial_word_degree_caps(
        fixture.mset, max_word_degree, closed_caps)
    for monomial_id in eachindex(fixture.mset.exponents)
        for word_id in eachindex(closed_W.poly.word_set)
            if degree(closed_W.poly.word_set, word_id) <=
               resolved_caps[monomial_id]
                @test w_coefficient(closed_W, monomial_id, word_id) ==
                      w_coefficient(uniform_W, monomial_id, word_id)
                @test r_coefficient(closed_R, monomial_id, word_id) ==
                      r_coefficient(uniform_R, monomial_id, word_id)
            else
                @test iszero(w_coefficient(closed_W, monomial_id, word_id))
                @test iszero(r_coefficient(closed_R, monomial_id, word_id))
            end
        end
    end

    # Steeper drops are allowed as an explicit approximation. They still
    # enforce their storage/activity contract even though retained values need
    # not equal the uniform solve.
    steep_caps = caps_from_anchors(fixture.mset, max_word_degree, Dict(1 => 1))
    steep_W, steep_R = solve_fixture(
        fixture; max_word_degree, word_degree_caps = steep_caps)
    steep_resolved = SPM._monomial_word_degree_caps(
        fixture.mset, max_word_degree, steep_caps)
    drift_word_id = word_id(steep_W.poly.word_set, Word(0))
    for monomial_id in eachindex(fixture.mset.exponents)
        for word_id in eachindex(steep_W.poly.word_set)
            degree(steep_W.poly.word_set, word_id) <=
            steep_resolved[monomial_id] && continue
            @test iszero(w_coefficient(steep_W, monomial_id, word_id))
            # Word(0) is the deterministic reduced-dynamics seed and remains
            # present for bookkeeping even when a cap is below degree 2.
            if word_id != drift_word_id
                @test iszero(
                    r_coefficient(steep_R, monomial_id, word_id))
            end
        end
    end
end

@testset "A grading chooses which words are solved, and nothing else" begin
    # The weights enter the solve at exactly one point: which words the truncation
    # retains. Every coefficient the two solves share must therefore agree to the
    # last bit -- not approximately, since it is the same arithmetic on the same
    # words in the same dependency order.
    fixture = linear_fixture(:first)
    wiener_W, wiener_R = solve_fixture(fixture; max_word_degree = 4)
    heavy_W, heavy_R = solve_fixture(
        fixture; max_word_degree = 4, letter_weights = [2, 2])

    wiener_set = wiener_W.poly.word_set
    heavy_set = heavy_W.poly.word_set
    @test heavy_set.letter_weights == [2, 2]
    @test wiener_set.letter_weights == default_letter_weights(1)

    # Weighing the single channel 2 instead of 1 halves the retained level, so the
    # heavy set is a strict subset: exactly the words of at most two letters — less the
    # time-leading ones (Theorem A): at two letters no `x·u` fits under the cap.
    @test Set(heavy_set.words) ⊆ Set(wiener_set.words)
    @test length(heavy_set) < length(wiener_set)
    @test all(w -> length(w) <= 2, heavy_set.words)
    @test Set(heavy_set.words) ==
          Set(w for w in wiener_set.words if length(w) <= 2 && !is_time_leading(w))

    for monomial_id in eachindex(fixture.mset.exponents)
        for (heavy_id, word) in enumerate(heavy_set.words)
            wiener_id = WD.find_in_set(wiener_set, word)::Int
            @test w_coefficient(heavy_W, monomial_id, heavy_id) ==
                  w_coefficient(wiener_W, monomial_id, wiener_id)
            @test r_coefficient(heavy_R, monomial_id, heavy_id) ==
                  r_coefficient(wiener_R, monomial_id, wiener_id)
        end
    end
end

@testset "Degree traversal respects prefix dependencies" begin
    fixture = linear_fixture(:nd_order)
    W, _ = solve_fixture(fixture; max_word_degree = 3)
    word_set = W.poly.word_set
    visited = Int[]
    for word_degree in 0:3
        for target_word_id in WD.word_ids_at_degree(word_set, word_degree)
            push!(visited, target_word_id)
            word = word_set[target_word_id]
            isempty(word) && continue
            parent_id = Int(word_set.prefix_ids[target_word_id])
            @test parent_id > 0
            @test degree(word_set, parent_id) < word_degree
        end
    end
    @test sort(visited) == collect(eachindex(word_set))
end

@testset "Externally supplied deterministic solution validation" begin
    fixture = linear_fixture(:nd_order)
    other_mset = all_multiindices_up_to(1, 1; min_degree = 1)
    other_W, other_R = create_parametrisation_method_objects(
        other_mset,
        1,
        2,
        1,
        0,
        ComplexF64
    )
    @test_throws ArgumentError solve_fixture(
        fixture;
        max_word_degree = 1,
        deterministic_solution = (other_W, other_R)
    )
end

@testset "First-order and ND-order-one equivalence" begin
    first_fixture = linear_fixture(:first)
    nd_order_fixture = linear_fixture(:nd_order)

    W_first, R_first = solve_fixture(first_fixture; max_word_degree = 2)
    W_nd_order, R_nd_order = solve_fixture(nd_order_fixture; max_word_degree = 2)

    @test W_first.poly.word_set == W_nd_order.poly.word_set
    @test W_first.poly.multiindex_set == W_nd_order.poly.multiindex_set
    @test W_first.poly.coefficients ≈ W_nd_order.poly.coefficients
    @test R_first.poly.coefficients ≈ R_nd_order.poly.coefficients
end

@testset "Second-order coefficient border solve" begin
    base = NthOrderModel((
        reshape(ComplexF64[1], 1, 1),
        reshape(ComplexF64[3], 1, 1),
        reshape(ComplexF64[2], 1, 1)
    ))
    noise = LoadContribution(
        base;
        linear_terms = (
            reshape(ComplexF64[0.4], 1, 1),
            reshape(ComplexF64[-0.1], 1, 1)
        )
    )
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(1, 1; min_degree = 1)
    eigenvalues = SVector{1, ComplexF64}(-1)
    modes = reshape(ComplexF64[1], 1, 1)
    mode_derivatives = reshape(ComplexF64[-1], 1, 1, 1)
    left_mode_derivatives = left_eigenmode_orders_from_slice(
        base.linear_terms, modes, eigenvalues)[:, 1:1, :]
    resonance_set = empty_resonance_set(mset, 1)
    RES.set_resonance!(resonance_set, 1, 1, true)

    @test_throws ArgumentError solve_cohomological_problem(
        model,
        mset,
        eigenvalues,
        modes,
        modes,
        resonance_set;
        master_modes_derivatives = mode_derivatives,
        max_word_degree = 1,
        show_progress = false
    )
    @test_throws DimensionMismatch solve_cohomological_problem(
        model,
        mset,
        eigenvalues,
        modes,
        modes,
        resonance_set;
        master_modes_derivatives = mode_derivatives,
        left_modes_derivatives = zeros(ComplexF64, 1, 2, 1),
        max_word_degree = 1,
        show_progress = false
    )

    supplied_left_blocks = reshape(ComplexF64[7], 1, 1, 1)
    left_state_modes = SPM._left_state_modes(
        base, modes, supplied_left_blocks, ComplexF64)
    @test left_state_modes[:, 1:1, :] == supplied_left_blocks
    @test left_state_modes[:, 2, :] == modes

    W, R = solve_cohomological_problem(
        model,
        mset,
        eigenvalues,
        modes,
        modes,
        resonance_set;
        master_modes_derivatives = mode_derivatives,
        left_modes_derivatives = left_mode_derivatives,
        max_word_degree = 1,
        show_progress = false
    )
    noise_word_id = word_id(W.poly.word_set, Word(1))

    @test size(W.poly.coefficients) == (1, 2, 1, 3)
    @test w_coefficient(W, 1, noise_word_id) ≈
          reshape(ComplexF64[0.5, -0.25], 1, 2)
    @test r_coefficient(R, 1, noise_word_id) ≈ ComplexF64[-0.5]
end

function border_fixture()
    A = Matrix(Diagonal(ComplexF64[-0.2, -0.3, -1.0]))
    B = Matrix{ComplexF64}(I, 3, 3)
    base = NthOrderModel((-A, B))
    noise_matrix = ComplexF64[2.0 0.0 0.0
                              3.0 0.0 0.0
                              5.0 0.0 0.0]
    noise = LoadContribution(base; linear_terms = (noise_matrix,))
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(2, 1; min_degree = 1)
    eigenvalues = SVector{2, ComplexF64}(-0.2, -0.3)
    modes = ComplexF64[1 0; 0 1; 0 0]
    left_modes = copy(modes)
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 3, 2, 0, ComplexF64)
    e1_id = monomial_id(mset, SVector(1, 0))
    e2_id = monomial_id(mset, SVector(0, 1))
    deterministic_W.poly.coefficients[:, 1, e1_id] .= modes[:, 1]
    deterministic_W.poly.coefficients[:, 1, e2_id] .= modes[:, 2]
    deterministic_R.poly.coefficients[1, e1_id] = eigenvalues[1]
    deterministic_R.poly.coefficients[2, e2_id] = eigenvalues[2]
    return (;
        model,
        mset,
        eigenvalues,
        modes,
        left_modes,
        deterministic_solution = (deterministic_W, deterministic_R),
        e1_id,
        expected_rhs = noise_matrix * modes[:, 1]
    )
end

function solve_border(fixture, active_targets)
    resonance_set = empty_resonance_set(fixture.mset, 2)
    for target in active_targets
        RES.set_resonance!(resonance_set, target, fixture.e1_id, true)
    end
    return solve_cohomological_problem(
        fixture.model,
        fixture.mset,
        fixture.eigenvalues,
        fixture.modes,
        fixture.left_modes,
        resonance_set;
        max_word_degree = 1,
        deterministic_solution = fixture.deterministic_solution,
        show_progress = false
    )
end

function additive_border_fixture(force)
    B = Matrix(Diagonal(ComplexF64[2, 3, 4]))
    A = Matrix(Diagonal(ComplexF64[-0.2, -0.3, -1.0]))
    base = linear_model((-A, B), LOAD_SCALE_SYSTEM)
    noise = LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64.(force)),))
    model = StochasticFullOrderModel(base, (noise,))
    mset = all_multiindices_up_to(3, 1; min_degree = 1)
    eigenvalues = SVector{2, ComplexF64}(-0.2, -0.3)
    modes = ComplexF64[1 0; 0 1; 0 0]
    left_modes = copy(modes)
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 3, 2, 1, ComplexF64)
    e1_id = monomial_id(mset, SVector(1, 0, 0))
    e2_id = monomial_id(mset, SVector(0, 1, 0))
    deterministic_W.poly.coefficients[:, 1, e1_id] .= modes[:, 1]
    deterministic_W.poly.coefficients[:, 1, e2_id] .= modes[:, 2]
    deterministic_R.poly.coefficients[1, e1_id] = eigenvalues[1]
    deterministic_R.poly.coefficients[2, e2_id] = eigenvalues[2]
    resonance_set = empty_resonance_set(mset, 2)
    return (;
        B,
        model,
        mset,
        eigenvalues,
        modes,
        left_modes,
        resonance_set,
        deterministic_solution = (deterministic_W, deterministic_R)
    )
end

@testset "Cached nonlinear multiindex factorisations" begin
    mset = all_multiindices_up_to(2, 3; min_degree = 1)
    max_arity = 2
    word_set = words_up_to_degree(1, 3; include_dt = true)
    candidate_indices = SPM._nonlinear_candidate_indices(mset)

    for arity in 0:max_arity
        cache = SPM._build_nonlinear_arity_cache(
            mset, word_set, arity, candidate_indices)
        plan = cache.multiindex_factorisations
        @test length(plan) == length(mset)
        @test sum(plan.lengths) == length(plan.entries)
        @test plan.starts[1] == 1
        @test all(
            plan.starts[id + 1] == plan.starts[id] + plan.lengths[id]
        for id in 1:(length(plan) - 1))
        for monomial_id in eachindex(mset.exponents)
            target = mset[monomial_id]
            expected = MI.factorisations_asymmetric(
                mset, target, arity, candidate_indices[monomial_id])
            expected_tuples = [Tuple(entry.factor_indices) for entry in expected]
            actual = plan[monomial_id]
            @test eltype(actual) == NTuple{arity, Int}
            @test actual == expected_tuples
        end
    end

    quadratic_cache = SPM._build_nonlinear_arity_cache(
        mset, word_set, 2, candidate_indices)
    mixed_id = monomial_id(mset, SVector(1, 1))
    e1_id = monomial_id(mset, SVector(1, 0))
    e2_id = monomial_id(mset, SVector(0, 1))
    mixed_entries = quadratic_cache.multiindex_factorisations[mixed_id]
    @test (e1_id, e2_id) in mixed_entries
    @test (e2_id, e1_id) in mixed_entries
end

function stochastic_workspace(
        fixture;
        max_word_degree = 2,
        word_degree_caps = nothing
)
    word_set = WD.words_up_to_degree(
        1,
        max_word_degree;
        include_dt = true,
        required_dt = true
    )
    W, R = create_parametrisation_method_objects(
        fixture.deterministic_solution...,
        word_set
    )
    cache = SPM._build_stochastic_solve_cache(
        fixture.model,
        W,
        R,
        fixture.left_modes,
        nothing,
        fixture.resonance_set,
        ; max_word_degree, word_degree_caps
    )
    return W, R, cache
end

@testset "Truncated slots cannot be reactivated" begin
    fixture = additive_border_fixture(ComplexF64[1, 0, 0])
    caps = caps_from_anchors(fixture.mset, 2, Dict(1 => 1))
    W, R, cache = stochastic_workspace(
        fixture; max_word_degree = 2, word_degree_caps = caps)
    word_two_id = word_id(W.poly.word_set, Word(1, 1))
    external_id = monomial_id(fixture.mset, SVector(0, 0, 1))
    W_external = w_coefficient(W, external_id, word_two_id)
    R_external = r_coefficient(R, external_id, word_two_id)
    fill!(W_external, 9)
    fill!(@view(R_external[1:2]), 7)
    R_external[3] = 11
    fill!(@view(cache.activity.active_coefficients[:, external_id, word_two_id]), true)

    @test !SPM.solve_stochastic_coefficient!(
        W,
        R,
        fixture.model,
        external_id,
        target_of(W, word_two_id),
        cache
    )
    @test iszero(W_external)
    @test iszero(@view(R_external[1:2]))
    @test R_external[3] == 11
    @test !any(@view cache.activity.active_coefficients[:, external_id, word_two_id])

    source_id = monomial_id(fixture.mset, SVector(1, 0, 0))
    destination_id = monomial_id(fixture.mset, SVector(0, 1, 0))
    fill!(w_coefficient(W, source_id, word_two_id), 5 + 2im)
    destination_W = w_coefficient(W, destination_id, word_two_id)
    destination_R = r_coefficient(R, destination_id, word_two_id)
    fill!(destination_W, 13)
    fill!(@view(destination_R[1:2]), 17)
    destination_R[3] = 19
    fill!(@view(cache.activity.active_coefficients[:, destination_id, word_two_id]), true)

    SPM._fill_stochastic_conjugate!(
        W,
        R,
        destination_id,
        source_id,
        word_two_id,
        SVector(2, 1, 3),
        cache
    )
    @test iszero(destination_W)
    @test iszero(@view(destination_R[1:2]))
    @test destination_R[3] == 19
    @test !any(@view(cache.activity.active_coefficients[:, destination_id, word_two_id]))
end

# The two solvers share no verified path: `Word(0)`'s reduced
# coefficients are `memcpy`'d from the deterministic solution and then skipped by
# the traversal, so the stochastic machinery never computes them and nothing
# compares the two. Skipping is correct — the deterministic solver is more
# efficient — but it left the agreement untested, and it could not be tested
# while "which words are seeded" was a `const` and a scalar cache field.
#
# It is one cache field now, so a test can empty it and make the stochastic
# machinery re-derive what it normally inherits. `Word(0)`'s letter is the drift
# letter, which `_assemble_stochastic_rhs_predecoded!` routes to
# `add_full_order_drift_coefficient!`, so this is a supported path and not a
# contrivance.
#
# It also displaces a misleading measurement: a "maximum deterministic
# coefficient error 5.402e-16" taken on coefficients the stochastic machinery
# never touched validated a `memcpy`, not the machinery. This testset is the
# check that number was mistaken for.
@testset "The stochastic machinery reproduces the deterministic drift" begin
    fixture = linear_fixture(:nd_order)
    deterministic_W, deterministic_R = MORFE.solve_parametrisation(   # MORFE `main`'s deterministic solve
        fixture.base,
        fixture.mset,
        deterministic_spectral_data(fixture),
        fixture.resonance_set;
        options = MORFE.ParametrisationOptions(show_progress = false)
    )
    seeded_fixture = merge(
        fixture,
        (; deterministic_solution = (deterministic_W, deterministic_R))
    )

    W, R, cache = stochastic_workspace(seeded_fixture; max_word_degree = 2)
    drift_id = word_id(W.poly.word_set, Word(0))
    @test cache.activity.seeded_word_ids == [WD.EMPTY_WORD_ID, drift_id]

    # Erase the seed and the skip together, so the traversal has to solve it.
    R.poly.coefficients[:, :, drift_id] .= 0
    filter!(!=(drift_id), cache.activity.seeded_word_ids)
    @test cache.activity.seeded_word_ids == [WD.EMPTY_WORD_ID]

    SPM.solve_stochastic_coefficients!(
        W, R, fixture.model, cache;
        max_word_degree = 2, show_progress = false)

    # The reduced drift, re-derived through the stochastic solver, against the
    # deterministic solver's own answer. Nothing else in the suite compares them.
    @test R.poly.coefficients[:, :, drift_id] ≈
          deterministic_R.poly.coefficients
    @test maximum(abs, R.poly.coefficients[:, :, drift_id] .-
                       deterministic_R.poly.coefficients) < 1e-12
    # `W` at `Word(0)` stays zero: the deterministic parametrisation lives at the
    # empty word, and the drift word carries only reduced coefficients.
    @test iszero(@view W.poly.coefficients[:, :, :, drift_id])
end

# The outer half of the deterministic-recovery check. The testset above drives
# the *traversal* and re-derives `Word(0)`; this one drives the **public** entry
# point with every diffusion field zero and asks the whole pipeline for the
# deterministic answer back.
#
# The clause with content is the last one. Agreeing at the seeded words only says
# the seeds were copied; every non-seeded stochastic word being *exactly* zero is
# what says no spurious word coupling leaks in from the assembly path.
@testset "Zero diffusion returns the deterministic solve and nothing else" begin
    fixture = linear_fixture(:nd_order)
    quiet = LoadContribution(
        fixture.base; linear_terms = (zeros(ComplexF64, 2, 2),))
    quiet_model = StochasticFullOrderModel(fixture.base, (quiet,))

    deterministic_W, deterministic_R = MORFE.solve_parametrisation(   # MORFE `main`'s deterministic solve
        fixture.base,
        fixture.mset,
        deterministic_spectral_data(fixture),
        fixture.resonance_set;
        options = MORFE.ParametrisationOptions(show_progress = false)
    )

    W, R = solve_cohomological_problem(
        quiet_model,
        fixture.mset,
        fixture.eigenvalues,
        fixture.modes,
        fixture.left_modes,
        fixture.resonance_set;
        max_word_degree = 2,
        show_progress = false
    )

    empty_id = word_id(W.poly.word_set, empty_word())
    drift_id = word_id(W.poly.word_set, Word(0))

    # W_{γ,∅} = W^det_γ and R_{γ,(0)} = R^det_γ.
    @test W.poly.coefficients[:, :, :, empty_id] ≈
          deterministic_W.poly.coefficients
    @test R.poly.coefficients[:, :, drift_id] ≈
          deterministic_R.poly.coefficients
    # The deterministic parametrisation lives at the empty word, so the drift
    # word carries reduced coefficients only.
    @test iszero(@view W.poly.coefficients[:, :, :, drift_id])

    # Every non-seeded stochastic word, exactly zero — not approximately.
    non_seeded = [id
                  for id in 1:length(W.poly.word_set)
                  if id != empty_id && id != drift_id]
    @test !isempty(non_seeded)
    for word_index in non_seeded
        @test iszero(@view W.poly.coefficients[:, :, :, word_index])
        @test iszero(@view R.poly.coefficients[:, :, word_index])
    end
end

@testset "Additive forcing lands in W, not R" begin
    force = ComplexF64[1.4, -1.2, 2.0]
    fixture = additive_border_fixture(force)
    W, R, cache = stochastic_workspace(fixture)
    sigma_id = monomial_id(fixture.mset, SVector(0, 0, 1))
    e1_id = monomial_id(fixture.mset, SVector(1, 0, 0))
    noise_word_id = word_id(W.poly.word_set, Word(1))
    empty_word_id = word_id(W.poly.word_set, empty_word())

    @test cache.activity.active_coefficients[1, e1_id, empty_word_id]
    @test !cache.activity.active_coefficients[1, sigma_id, empty_word_id]
    @test !cache.activity.active_coefficients[1, sigma_id, noise_word_id]
    # The unflagged pure external monomial carries an empty target set, so there is no
    # border to factor and nothing is written to R. The additive forcing belongs in W.
    targets, factorisation = SPM._stochastic_solve_selection(
        sigma_id, target_of(W, noise_word_id), cache)
    @test isempty(targets)
    @test isnothing(factorisation)

    clean_W, clean_R, clean_cache = stochastic_workspace(fixture)
    @test SPM.solve_stochastic_coefficient!(
        clean_W,
        clean_R,
        fixture.model,
        sigma_id,
        target_of(clean_W, noise_word_id),
        clean_cache
    )
    clean_w = copy(w_coefficient(clean_W, sigma_id, noise_word_id))
    clean_r = copy(r_coefficient(clean_R, sigma_id, noise_word_id))

    current_R = r_coefficient(R, sigma_id, noise_word_id)
    current_R[1:2] .= ComplexF64[1.0e6, -2.0e6]
    @test SPM.solve_stochastic_coefficient!(
        W,
        R,
        fixture.model,
        sigma_id,
        target_of(W, noise_word_id),
        cache
    )
    @test w_coefficient(W, sigma_id, noise_word_id) ≈ clean_w
    @test r_coefficient(R, sigma_id, noise_word_id) ≈ clean_r
    # `B W = force` with `B = Diagonal(2, 3, 4)` and no border: the whole
    # constant is in the anchor, and the reduced dynamics stays clean. Under the
    # previous gauge the first two components were pushed into R as
    # `[0.7, -0.4]` and W was left as `[0, 0, 0.5]`.
    @test vec(clean_w) ≈ ComplexF64[0.7, -0.4, 0.5]
    @test iszero(@view clean_r[1:2])
    @test cache.activity.active_coefficients[1, sigma_id, noise_word_id]
end

# Which words border: every prefix.
# The reduced model is Markov in the pair `(z, J)`, which is the state `integrate_reduced`
# already carries, and a multiplicative channel's secular contribution is in `R` rather than
# in a chart coefficient a restart deletes (`examples/27_deep_reduced_dynamics`).
@testset "Every prefix borders, and the resonance set still chooses" begin
    fixture = border_fixture()
    resonance_set = empty_resonance_set(fixture.mset, 2)
    RES.set_resonance!(resonance_set, 1, fixture.e1_id, true)
    resonant_fixture = merge(fixture, (; resonance_set))
    W, _, cache = stochastic_workspace(resonant_fixture)
    e2_id = monomial_id(fixture.mset, SVector(0, 1))
    word_one_id = word_id(W.poly.word_set, Word(1))
    word_two_id = word_id(W.poly.word_set, Word(1, 1))

    # The resonant monomial borders at BOTH prefixes, on the same target set and the same
    # factorisation object — the deterministic resonance set is consulted unchanged, at every
    # word.
    for id in (word_one_id, word_two_id)
        targets, factorisation = SPM._stochastic_solve_selection(
            fixture.e1_id, target_of(W, id), cache)
        @test targets === cache.border.resonance_targets[fixture.e1_id]
        @test targets == [1]
        @test factorisation === cache.border.resonance_factorisations[fixture.e1_id]
    end

    # A non-resonant monomial borders nowhere, at either prefix. The rule is not "border
    # everything": it is "let the resonance set decide at every word", and a page in
    # normal-form style still keeps its non-resonant content in the chart.
    for id in (word_one_id, word_two_id)
        targets, _ = SPM._stochastic_solve_selection(e2_id, target_of(W, id), cache)
        @test targets === cache.border.resonance_targets[e2_id]
        @test isempty(targets)
    end
end

@testset "Coefficient activity follows conjugate filling" begin
    fixture = border_fixture()
    resonance_set = empty_resonance_set(fixture.mset, 2)
    conjugate_fixture = merge(fixture, (; resonance_set))
    word_set = WD.words_up_to_degree(
        1, 1; include_dt = true, required_dt = true)
    W, R = create_parametrisation_method_objects(
        fixture.deterministic_solution..., word_set)
    noise_word_id = word_id(word_set, Word(1))
    source_W = w_coefficient(W, fixture.e1_id, noise_word_id)
    source_W .= reshape(
        ComplexF64[1 + 2im, 3 + 4im, 5 + 6im],
        size(source_W)
    )
    source_R = r_coefficient(R, fixture.e1_id, noise_word_id)
    source_R .= ComplexF64[7 + 8im, 9 + 10im]
    cache = SPM._build_stochastic_solve_cache(
        fixture.model,
        W,
        R,
        fixture.left_modes,
        nothing,
        resonance_set
    )
    @test cache.activity.active_coefficients[
        1, fixture.e1_id, noise_word_id]
    @test !cache.activity.active_coefficients[
        1, monomial_id(fixture.mset, SVector(0, 1)), noise_word_id]

    destination_id = monomial_id(fixture.mset, SVector(0, 1))
    SPM._fill_stochastic_conjugate!(
        W,
        R,
        destination_id,
        fixture.e1_id,
        noise_word_id,
        SVector(2, 1),
        cache
    )
    @test w_coefficient(W, destination_id, noise_word_id) ≈ conj.(source_W)
    @test r_coefficient(R, destination_id, noise_word_id) ≈
          conj.(reverse(source_R))
    @test cache.activity.active_coefficients[1, destination_id, noise_word_id]
end

@testset "Simple resonance factorisation construction" begin
    master_border = ComplexF64[4 1; 2 3]
    target_sets = [Int[], [1], [1], [1, 2]]
    factorisations = SPM._build_resonance_factorisations(
        master_border, target_sets)
    @test isnothing(factorisations[1])
    @test all(factorisation -> !isnothing(factorisation),
        factorisations[2:end])
    @test factorisations[2] !== factorisations[3]

    for index in 2:length(target_sets)
        targets = target_sets[index]
        rhs = ComplexF64.(1:length(targets))
        actual = copy(rhs)
        ldiv!(factorisations[index], actual)
        @test actual ≈ master_border[targets, targets] \ rhs
    end
end

@testset "Projected coefficient border solve" begin
    fixture = border_fixture()
    q = fixture.expected_rhs
    for targets in (Int[], [1], [1, 2])
        W, R = solve_border(fixture, targets)
        word_one_id = word_id(W.poly.word_set, Word(1))
        W_coefficient = vec(w_coefficient(W, fixture.e1_id, word_one_id))
        reduced_R = r_coefficient(R, fixture.e1_id, word_one_id)

        expected_R = zeros(ComplexF64, 2)
        expected_R[targets] .= q[targets]
        expected_W = q - fixture.modes * expected_R
        @test W_coefficient ≈ expected_W
        @test reduced_R ≈ expected_R
        @test fixture.modes[:, targets]' * W_coefficient ≈ zeros(length(targets))
        @test W_coefficient + fixture.modes * reduced_R ≈ q
    end
end

# Re-derived under the absorption gauge, through the public entry point.
#
# This testset used to be called "Additive one-letter full-master projection"
# and pinned the deleted `_is_additive_seed` branch: it declared the additive
# seed resonant against *every* master coordinate, so the border pushed the
# in-range part of the forcing into `R` and left `W` transverse — asserted as
# `X* B W = 0`, and `W = 0` outright when the forcing was entirely in range.
#
# Under the absorption gauge the pure external monomial has an empty target set, so
# there is no border and the whole forcing stays in `W`. That is the
# closed-form oracle for purely additive diffusion `F^k(x) = c^k`:
# `B_p W^{(p-1)}_{e_σ,(k)} = c^k` with no reduced coefficient. This model is
# first-order, so `B_p = B` and the oracle reads `W = B \ force` — checked
# directly below rather than inferred from a residual.
#
# The three forcing directions are kept because they are what makes the change
# visible: `:transverse` is the case where both gauges agree, and `:range` is
# the case where they disagree maximally.
@testset "Additive one-letter forcing stays in the anchor" begin
    B = Matrix(Diagonal(ComplexF64[2, 3, 4]))
    Y = ComplexF64[1 0; 0 1; 0 0]
    BY = B * Y
    range_force = BY * ComplexF64[0.7, -0.4]
    transverse_force = ComplexF64[0, 0, 2]
    mixed_force = range_force + transverse_force

    for (kind, force) in (
        (:range, range_force),
        (:transverse, transverse_force),
        (:mixed, mixed_force)
    )
        fixture = additive_border_fixture(force)
        W, R = solve_cohomological_problem(
            fixture.model,
            fixture.mset,
            fixture.eigenvalues,
            fixture.modes,
            fixture.left_modes,
            fixture.resonance_set;
            max_word_degree = 1,
            deterministic_solution = fixture.deterministic_solution,
            show_progress = false
        )
        sigma_id = monomial_id(fixture.mset, SVector(0, 0, 1))
        noise_word_id = word_id(W.poly.word_set, Word(1))
        stochastic_state = vec(w_coefficient(W, sigma_id, noise_word_id))
        reduced_field = r_coefficient(R, sigma_id, noise_word_id)
        master_field = @view reduced_field[1:2]

        # The invariance equation at this slot, which both gauges satisfy.
        @test fixture.B * stochastic_state +
              fixture.B * fixture.modes * master_field ≈ force
        # What distinguishes them: no reduced coefficient exists here, for any
        # forcing direction. Under the previous gauge this held only for
        # `:transverse`.
        @test master_field ≈ zeros(ComplexF64, 2)
        @test length(reduced_field) == 3
        @test iszero(reduced_field[3])
        # The oracle as a direct assertion: one `B` solve, no border.
        @test fixture.B * stochastic_state ≈ force
        @test stochastic_state ≈ fixture.B \ force
        # The anchor is *not* transverse to the master modes any more — it has
        # the forcing's own range component, which is the point. Stated as an
        # equality so it cannot pass by being merely nonzero.
        @test fixture.left_modes' * fixture.B * stochastic_state ≈
              fixture.left_modes' * force
        if kind == :range
            # The case the old testset asserted `W ≈ 0` for.
            @test !isapprox(
                stochastic_state, zeros(ComplexF64, 3); atol = 1e-12)
            @test stochastic_state ≈ ComplexF64[0.7, -0.4, 0.0]
        elseif kind == :transverse
            # Both gauges agree here: nothing in range, nothing to absorb.
            @test stochastic_state ≈ ComplexF64[0.0, 0.0, 0.5]
        end
    end
end

@testset "Exact zero RHS skips the solve" begin
    fixture = additive_border_fixture(zeros(ComplexF64, 3))
    W, R = solve_cohomological_problem(
        fixture.model,
        fixture.mset,
        fixture.eigenvalues,
        fixture.modes,
        fixture.left_modes,
        fixture.resonance_set;
        max_word_degree = 1,
        deterministic_solution = fixture.deterministic_solution,
        show_progress = false
    )
    cache = SPM._build_stochastic_solve_cache(
        fixture.model,
        W,
        R,
        fixture.left_modes,
        nothing,
        fixture.resonance_set
    )
    external_id = monomial_id(fixture.mset, SVector(0, 0, 1))
    noise_word_id = word_id(W.poly.word_set, Word(1))
    w_target = w_coefficient(W, external_id, noise_word_id)
    r_target = r_coefficient(R, external_id, noise_word_id)
    fill!(w_target, 9)
    fill!(@view(r_target[1:2]), 7)
    r_target[3] = 11

    did_solve = SPM.solve_stochastic_coefficient!(
        W,
        R,
        fixture.model,
        external_id,
        target_of(W, noise_word_id),
        cache
    )
    @test !did_solve
    @test iszero(w_target)
    @test !cache.activity.active_coefficients[
        1, external_id, noise_word_id]
    @test iszero(@view(r_target[1:2]))
    @test r_target[3] == 11
    @test SPM.is_zero_coefficient(zeros(3))
    @test !SPM.is_zero_coefficient([nextfloat(0.0)])

    tiny_fixture = additive_border_fixture(
        ComplexF64[floatmin(Float64), 0, 0])
    tiny_W, tiny_R = solve_cohomological_problem(
        tiny_fixture.model,
        tiny_fixture.mset,
        tiny_fixture.eigenvalues,
        tiny_fixture.modes,
        tiny_fixture.left_modes,
        tiny_fixture.resonance_set;
        max_word_degree = 1,
        deterministic_solution = tiny_fixture.deterministic_solution,
        show_progress = false
    )
    tiny_cache = SPM._build_stochastic_solve_cache(
        tiny_fixture.model,
        tiny_W,
        tiny_R,
        tiny_fixture.left_modes,
        nothing,
        tiny_fixture.resonance_set
    )
    tiny_sigma_id = monomial_id(
        tiny_fixture.mset, SVector(0, 0, 1))
    tiny_word_id = word_id(tiny_W.poly.word_set, Word(1))
    @test SPM.solve_stochastic_coefficient!(
        tiny_W,
        tiny_R,
        tiny_fixture.model,
        tiny_sigma_id,
        target_of(tiny_W, tiny_word_id),
        tiny_cache
    )
end

# The `R` activity mask. Two separate claims, and only the first one
# is allowed to gate the kernel:
#
#  1. **Soundness.** `false` must mean *identically zero*. This is what makes it
#     legal for `_accumulate_decoded_coupling_entry!` to skip the whole
#     `coupling_terms` loop on one test. It is asserted over every word, after a
#     real solve, against a fresh scan of `R` — not against the gauge argument.
#  2. **Support.** The absorption gauge predicts `R` is nonzero only at the empty
#     word, `Word(0)` and the one-letter words, which is what makes the mask worth
#     having. That is *measured* here rather than assumed, so if the gauge ever
#     changes this test fails and the mask keeps working regardless.
function seeded_linear_fixture(base_kind::Symbol = :nd_order)
    fixture = linear_fixture(base_kind)
    deterministic_W, deterministic_R = MORFE.solve_parametrisation(   # MORFE `main`'s deterministic solve
        fixture.base,
        fixture.mset,
        deterministic_spectral_data(fixture),
        fixture.resonance_set;
        options = MORFE.ParametrisationOptions(show_progress = false)
    )
    return merge(
        fixture,
        (; deterministic_solution = (deterministic_W, deterministic_R))
    )
end

@testset "Reduced-word activity mask" begin
    fixture = seeded_linear_fixture()
    W, R, cache = stochastic_workspace(fixture; max_word_degree = 3)
    SPM.solve_stochastic_coefficients!(
        W, R, fixture.model, cache;
        max_word_degree = 3, show_progress = false)

    word_set = W.poly.word_set
    measured = SPM._initialise_reduced_word_activity(R)

    # 1. Soundness: never a `false` over a word that actually carries something.
    for id in eachindex(measured)
        @test !(measured[id] && !cache.activity.active_reduced_words[id])
    end
    # Equivalently, and this is the property the kernel relies on:
    for id in eachindex(measured)
        cache.activity.active_reduced_words[id] && continue
        @test all(iszero, @view coefficients(R)[:, :, id])
    end

    # 2. Support, measured. Degree here is the stochastic weight, so `Word(0)` has
    # degree 2 and is named explicitly rather than caught by a degree bound.
    drift_id = word_id(word_set, Word(0))
    allowed = Set{Int}([Int(WD.EMPTY_WORD_ID), drift_id])
    for letter in 1:1
        push!(allowed, word_id(word_set, Word(letter)))
    end
    carriers = Set(Int(id) for id in eachindex(measured) if measured[id])
    @test issubset(carriers, allowed)
end

@testset "T44 — zero monomial is rejected" begin
    fixture = linear_fixture(:nd_order)
    zero_mset = all_multiindices_up_to(1, 2; min_degree = 0)
    zero_resonance = empty_resonance_set(zero_mset, 1)
    linear_id = monomial_id(zero_mset, SVector(1))
    RES.set_resonance!(zero_resonance, 1, linear_id, true)
    @test_throws ArgumentError solve_cohomological_problem(
        fixture.model, zero_mset, fixture.eigenvalues, fixture.modes,
        fixture.left_modes, zero_resonance;
        max_word_degree = 2, show_progress = false)
end

end # module
