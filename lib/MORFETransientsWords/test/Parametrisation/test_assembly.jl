module StochasticAssemblyTests

using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

import MORFE.MultilinearMaps:
                              fem_elements,
                              fem_n_qp,
                              fem_ndofs_per_cell,
                              fem_reinit!,
                              scatter_qp!,
                              accumulate_qp!,
                              assemble_element!,
                              fem_getdetJdV,
                              fem_qp_buffer

function assembly_fixture(;
        model_dimension::Int = 2,
        model_order::Int = 2,
        max_monomial_degree::Int = 4,
        noise_count::Int = 2,
        max_word_degree::Int = 2
)
    mset = MI.all_multiindices_up_to(
        1,
        max_monomial_degree;
        min_degree = 1
    )
    word_set = WD.words_up_to_degree(
        noise_count,
        max_word_degree;
        include_dt = false
    )
    coefficients = zeros(
        Float64,
        model_dimension,
        model_order,
        length(mset),
        length(word_set)
    )
    polynomial = SP.DenseStratonovichPolynomial(
        coefficients,
        mset,
        word_set
    )
    W = SPM.StochasticParametrisation(polynomial, 0)
    return (; W, mset, word_set)
end

monomial_id(mset, exponent::Int) = MI.find_in_set(mset, SVector(exponent))::Int
word_id(word_set, word) = WD.find_in_set(word_set, word)::Int

function make_term_cache(
        W,
        term,
        remaining_id::Int,
        orders::NTuple{Q, Int},
        entries::Vector{NTuple{Q, Int}}
) where {Q}
    factorisations = [NTuple{Q, Int}[]
                      for _ in 1:length(W.poly.multiindex_set)]
    factorisations[remaining_id] = entries
    arity_cache = SPM.StochasticNonlinearArityCache(
        Q,
        factorisations,
        WD.build_shuffle_plan(
            W.poly.word_set,
            Val(Q);
            MT = Int
        )
    )
    term_cache = SPM._build_nonlinear_term_cache(
        term,
        (arity_cache,),
        Float64
    )
    term_cache.derivative_orders == orders ||
        error("Test fixture derivative orders disagree with the term.")
    return term_cache
end

function accumulate_factorisations!(
        result,
        term,
        W,
        remaining_id::Integer,
        target_word_id::Integer,
        orders,
        term_cache;
        external_multiplier::Int = 1,
        external_arguments = (),
        active_coefficients = SPM._initialise_coefficient_activity(W)
)
    # A stand-in for the solve cache carrying only the two fields this kernel reads.
    # It mirrors the real bundle nesting, because that is what the kernel indexes
    # through — a flat NamedTuple fails at the first `getproperty`.
    cache = (;
        buffers = (; term_force = zeros(eltype(result), length(result))),
        activity = (; active_coefficients)
    )
    return SPM._accumulate_multilinear_factorisations!(
        result,
        term,
        W,
        remaining_id,
        target_word_id,
        orders,
        external_arguments,
        external_multiplier,
        term_cache,
        cache
    )
end

function explicit_dense_reference!(
        result,
        term,
        W,
        remaining_id::Int,
        target_word_id::Int,
        orders::NTuple{Q, Int},
        term_cache;
        external_multiplier::Int = 1,
        external_arguments = ()
) where {Q}
    fill!(result, zero(eltype(result)))
    scratch = similar(result)
    multiindex_entries = term_cache.arity_cache.multiindex_factorisations[remaining_id]
    word_entries = WD.entries_for(
        term_cache.arity_cache.shuffle_plan,
        target_word_id
    )
    for multiindex_entry in multiindex_entries
        for word_entry in word_entries
            arguments = SPM.factor_arguments(
                W,
                orders,
                multiindex_entry,
                word_entry
            )
            any(SPM.is_zero_coefficient, arguments) && continue
            fill!(scratch, zero(eltype(scratch)))
            term.f!(scratch, arguments..., external_arguments...)
            multiplier = external_multiplier * Int(word_entry.multiplier)
            result .+= multiplier .* scratch
        end
    end
    return result
end

mutable struct MockFEMMap <: MLM.FEMMultilinearMap{1}
    multiindex::NTuple{1, Int}
    multiplicity_external::Int
    deg::Int
    fully_asymmetric::Union{Nothing, Bool}
    elements::UnitRange{Int}
    n_qp::Int
    qp_buffer::Matrix{Float64}
    reinit_count::Int
    scatter_count::Int
    accumulate_count::Int
    assemble_count::Int
    reinitialised_elements::Vector{Int}
    assembled_elements::Vector{Int}
    observed_multipliers::Vector{Int}
end

function MockFEMMap(
        elements::UnitRange{Int} = 1:3,
        n_qp::Int = 2,
        ;
        internal_arity::Int = 2,
        external_multiplicity::Int = 0
)
    degree = internal_arity + external_multiplicity
    return MockFEMMap(
        (internal_arity,),
        external_multiplicity,
        degree,
        false,
        elements,
        n_qp,
        zeros(Float64, max(degree, 1), n_qp),
        0,
        0,
        0,
        0,
        Int[],
        Int[],
        Int[]
    )
end

function reset_counters!(term::MockFEMMap)
    term.reinit_count = 0
    term.scatter_count = 0
    term.accumulate_count = 0
    term.assemble_count = 0
    empty!(term.reinitialised_elements)
    empty!(term.assembled_elements)
    empty!(term.observed_multipliers)
    return term
end

fem_elements(term::MockFEMMap) = term.elements
fem_n_qp(term::MockFEMMap) = term.n_qp
fem_ndofs_per_cell(::MockFEMMap) = 1
fem_qp_buffer(term::MockFEMMap) = term.qp_buffer

function fem_reinit!(element, term::MockFEMMap)
    term.reinit_count += 1
    push!(term.reinitialised_elements, element)
    return nothing
end

function scatter_qp!(
        destination,
        coefficient,
        element,
        term::MockFEMMap
)
    term.scatter_count += 1
    for quadrature_point in eachindex(destination)
        destination[quadrature_point] = coefficient[1] * element
    end
    return destination
end

function accumulate_qp!(
        cell_force,
        arguments,
        multiplier,
        element,
        quadrature_point,
        dOmega,
        term::MockFEMMap
)
    term.accumulate_count += 1
    push!(term.observed_multipliers, Int(multiplier))
    argument_product = prod(
        argument isa AbstractVector ? only(argument) : argument
    for argument in arguments)
    cell_force[1] += multiplier * argument_product * dOmega
    return cell_force
end

function assemble_element!(
        result,
        cell_force,
        element,
        term::MockFEMMap
)
    term.assemble_count += 1
    push!(term.assembled_elements, element)
    result[1] += cell_force[1]
    return result
end

fem_getdetJdV(
    element,
    quadrature_point,
    ::MockFEMMap
) = Float64(quadrature_point)

@testset "Exact stochastic multilinear assembly" begin
    @testset "Only word multiplicity contributes" begin
        fixture = assembly_fixture(
            model_dimension = 2,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        mi_left = monomial_id(mset, 1)
        mi_right = monomial_id(mset, 2)
        remaining_id = monomial_id(mset, 3)
        noise_word = word_id(word_set, Word(1))
        repeated_target = word_id(word_set, Word(1, 1))

        W.poly.coefficients[:, 1, mi_left, noise_word] .= [2.0, 3.0]
        W.poly.coefficients[:, 1, mi_right, noise_word] .= [5.0, 7.0]

        calls = Ref(0)
        observed_arguments = Tuple{Vector{Float64}, Vector{Float64}}[]
        function ordered_bilinear!(result, left, right)
            calls[] += 1
            push!(
                observed_arguments,
                (collect(left), collect(right))
            )
            result[1] += left[1] * right[2]
            result[2] += left[2] * right[1]
            return result
        end

        term = MultilinearMap(
            ordered_bilinear!,
            (2,);
            fully_asymmetric = true
        )
        tuple_entry = (mi_left, mi_right)
        term_cache = make_term_cache(
            W,
            term,
            remaining_id,
            (1, 1),
            [tuple_entry]
        )
        @test term_cache.workspace === nothing
        @test !hasproperty(tuple_entry, :multiplier)

        unit_external_result = zeros(2)
        accumulate_factorisations!(
            unit_external_result,
            term,
            W,
            remaining_id,
            repeated_target,
            (1, 1),
            term_cache;
            external_multiplier = 1
        )
        result = zeros(2)
        accumulate_factorisations!(
            result,
            term,
            W,
            remaining_id,
            repeated_target,
            (1, 1),
            term_cache;
            external_multiplier = 3
        )

        # The only nonzero split is (Word(1), Word(1)), whose shuffle
        # multiplier is two. External multiplicity is applied independently.
        base = [2.0 * 7.0, 3.0 * 5.0]
        @test unit_external_result == 2 .* base
        direct_reference = 6 .* [2.0 * 7.0, 3.0 * 5.0]
        @test result == direct_reference
        @test calls[] == 2
        @test observed_arguments ==
              [([2.0, 3.0], [5.0, 7.0]) for _ in 1:2]
    end

    @testset "Asymmetric labelled argument ordering" begin
        fixture = assembly_fixture(
            model_dimension = 2,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        mi_left = monomial_id(mset, 1)
        mi_right = monomial_id(mset, 2)
        remaining_id = monomial_id(mset, 3)
        word_1 = word_id(word_set, Word(1))
        word_2 = word_id(word_set, Word(2))
        target = word_id(word_set, Word(1, 2))

        # The opposite labelled split remains structurally zero.
        W.poly.coefficients[:, 1, mi_left, word_1] .= [2.0, 3.0]
        W.poly.coefficients[:, 1, mi_right, word_2] .= [5.0, 7.0]

        calls = Ref(0)
        function asymmetric_bilinear!(result, left, right)
            calls[] += 1
            result[1] += left[1] * right[2]
            result[2] += left[2] * right[1]
            return result
        end
        term = MultilinearMap(
            asymmetric_bilinear!,
            (2,);
            fully_asymmetric = true
        )
        term_cache = make_term_cache(
            W,
            term,
            remaining_id,
            (1, 1),
            [(mi_left, mi_right)]
        )
        result = zeros(2)
        accumulate_factorisations!(
            result,
            term,
            W,
            remaining_id,
            target,
            (1, 1),
            term_cache
        )

        @test result == [14.0, 15.0]
        @test calls[] == 1
    end

    @testset "Cached activity filtering and tiny active coefficients" begin
        fixture = assembly_fixture(
            model_dimension = 1,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        mi_left = monomial_id(mset, 1)
        mi_right = monomial_id(mset, 2)
        remaining_id = monomial_id(mset, 3)
        empty_word_id = MORFETransientsWords.Words.EMPTY_WORD_ID

        calls = Ref(0)
        function scalar_bilinear!(result, left, right)
            calls[] += 1
            result[1] += left[1] * right[1]
            return result
        end
        term = MultilinearMap(
            scalar_bilinear!,
            (2,);
            fully_asymmetric = true
        )
        term_cache = make_term_cache(
            W,
            term,
            remaining_id,
            (1, 1),
            [(mi_left, mi_right)]
        )

        W.poly.coefficients[1, 1, mi_left, empty_word_id] = 2.0
        W.poly.coefficients[1, 1, mi_right, empty_word_id] = 3.0
        active_coefficients = SPM._initialise_coefficient_activity(W)
        active_coefficients[1, mi_left, empty_word_id] = false
        inactive_result = zeros(1)
        accumulate_factorisations!(
            inactive_result,
            term,
            W,
            remaining_id,
            empty_word_id,
            (1, 1),
            term_cache,
            active_coefficients = active_coefficients
        )
        @test iszero(inactive_result)
        @test calls[] == 0

        active_coefficients[1, mi_left, empty_word_id] = true
        nonzero_result = zeros(1)
        accumulate_factorisations!(
            nonzero_result,
            term,
            W,
            remaining_id,
            empty_word_id,
            (1, 1),
            term_cache,
            active_coefficients = active_coefficients
        )
        @test nonzero_result == [6.0]
        @test calls[] == 1

        tiny = nextfloat(0.0)
        W.poly.coefficients[1, 1, mi_left, empty_word_id] = tiny
        tiny_result = zeros(1)
        accumulate_factorisations!(
            tiny_result,
            term,
            W,
            remaining_id,
            empty_word_id,
            (1, 1),
            term_cache,
            active_coefficients = active_coefficients
        )
        @test tiny_result == [3tiny]
        @test calls[] == 2
    end

    @testset "Activity replay matches explicit coefficient scans" begin
        fixture = assembly_fixture(
            model_dimension = 1,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        mi_left = monomial_id(mset, 1)
        mi_right = monomial_id(mset, 2)
        remaining_id = monomial_id(mset, 3)
        word_1 = word_id(word_set, Word(1))
        word_2 = word_id(word_set, Word(2))
        target = word_id(word_set, Word(1, 2))

        W.poly.coefficients[1, 1, mi_left, word_1] = 2.0
        W.poly.coefficients[1, 1, mi_right, word_2] = 3.0

        function scalar_product!(result, left, right)
            result[1] += left[1] * right[1]
            return result
        end
        term = MultilinearMap(
            scalar_product!,
            (2,);
            fully_asymmetric = true
        )
        term_cache = make_term_cache(
            W,
            term,
            remaining_id,
            (1, 1),
            [(mi_left, mi_right), (mi_right, mi_left)]
        )
        active_coefficients = SPM._initialise_coefficient_activity(W)
        cached_result = zeros(1)
        accumulate_factorisations!(
            cached_result,
            term,
            W,
            remaining_id,
            target,
            (1, 1),
            term_cache,
            active_coefficients = active_coefficients
        )
        reference_result = zeros(1)
        explicit_dense_reference!(
            reference_result,
            term,
            W,
            remaining_id,
            target,
            (1, 1),
            term_cache
        )

        @test cached_result == reference_result
        @test cached_result == [12.0]
    end

    @testset "Symmetric and groupwise metadata remain valid" begin
        fixture = assembly_fixture(
            model_dimension = 1,
            model_order = 2
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        first_monomial_id = monomial_id(mset, 1)
        remaining_id = monomial_id(mset, 2)
        empty_word_id = MORFETransientsWords.Words.EMPTY_WORD_ID
        W.poly.coefficients[
            1, 1, first_monomial_id, empty_word_id] = 2.0
        W.poly.coefficients[
            1, 2, first_monomial_id, empty_word_id] = 3.0

        function symmetric_bilinear!(result, left, right)
            result[1] += left[1] * right[1]
            return result
        end
        symmetric_term = MultilinearMap(
            symmetric_bilinear!,
            (2, 0);
            fully_asymmetric = false
        )
        @test MLT.symmetry_type(symmetric_term) isa
              MLT.FullySymmetric
        symmetric_cache = make_term_cache(
            W,
            symmetric_term,
            remaining_id,
            (1, 1),
            [(first_monomial_id, first_monomial_id)]
        )
        symmetric_result = zeros(1)
        accumulate_factorisations!(
            symmetric_result,
            symmetric_term,
            W,
            remaining_id,
            empty_word_id,
            (1, 1),
            symmetric_cache
        )
        @test symmetric_result == [4.0]

        function groupwise_trilinear!(result, first, second, third)
            result[1] += first[1] * second[1] * third[1]
            return result
        end
        groupwise_term = MultilinearMap(
            groupwise_trilinear!,
            (2, 1);
            fully_asymmetric = false
        )
        @test MLT.symmetry_type(groupwise_term) isa
              MLT.GroupwiseSymmetric
        groupwise_cache = make_term_cache(
            W,
            groupwise_term,
            remaining_id,
            (1, 1, 2),
            [(first_monomial_id, first_monomial_id, first_monomial_id)]
        )
        groupwise_result = zeros(1)
        accumulate_factorisations!(
            groupwise_result,
            groupwise_term,
            W,
            remaining_id,
            empty_word_id,
            (1, 1, 2),
            groupwise_cache
        )
        @test groupwise_result == [12.0]
    end

    # Coverage for the joint (multiindex x word) symmetry path. The argument slots of f!
    # are *pairs* (multiindex, word); symmetry acts diagonally on them, so one f! call per
    # diagonal orbit scaled by the orbit size must reproduce the full ordered cross
    # product. Arity 3 with a repeated derivative order is the case a wrong orbit size
    # would silently break; arity 2 cannot distinguish a factor of 2 from a factor of 2.
    @testset "Arity-3 symmetric replay matches the ordered cross product" begin
        # f! is symmetric in its first two slots (which share derivative order 1) and
        # deliberately NOT symmetric in the third, so grouping slot 3 with slots 1-2
        # would be detected rather than silently accepted.
        function grouped_trilinear!(result, first, second, third)
            result[1] += first[1] * second[1] * third[2]
            result[2] += first[2] * second[2] * third[1]
            return result
        end
        function full_trilinear!(result, first, second, third)
            result[1] += first[1] * second[1] * third[1]
            result[2] += first[2] * second[2] * third[2]
            return result
        end

        # The last case declares a repeated derivative order but opts out of symmetry.
        # It must still replay every ordering, so the same brute-force oracle applies —
        # this is what guards the `fully_asymmetric` escape hatch.
        cases = (
            (1, (3,), (1, 1, 1), full_trilinear!, false, MLT.FullySymmetric),
            (2, (2, 1), (1, 1, 2), grouped_trilinear!, false, MLT.GroupwiseSymmetric),
            (1, (3,), (1, 1, 1), grouped_trilinear!, true, MLT.FullyAsymmetric)
        )

        for (model_order, multiindex, orders, f!, asymmetric, expected_symmetry) in cases
            fixture = assembly_fixture(;
                model_dimension = 2,
                model_order = model_order,
                max_monomial_degree = 3,
                noise_count = 2,
                max_word_degree = 2
            )
            W, mset, word_set = fixture.W, fixture.mset, fixture.word_set

            # Dense, distinct, positive coefficients: every factorisation is active, so
            # the cached and reference paths visit exactly the same entries, and no two
            # orbits share a value by accident.
            for (i, index) in enumerate(eachindex(W.poly.coefficients))
                W.poly.coefficients[index] = 1 + i / 32
            end

            term = MultilinearMap(f!, multiindex; fully_asymmetric = asymmetric)
            @test MLT.symmetry_type(term) isa expected_symmetry

            candidate_indices = SPM._nonlinear_candidate_indices(mset)
            factorisation_plan = SPM._nonlinear_multiindex_factorisations(
                mset, Val(3), candidate_indices)
            arity_cache = SPM.StochasticNonlinearArityCache(
                3,
                factorisation_plan,
                WD.build_shuffle_plan(word_set, Val(3); MT = Int)
            )
            term_cache = SPM._build_nonlinear_term_cache(
                term, (arity_cache,), Float64)
            @test term_cache.derivative_orders == orders
            active_coefficients = SPM._initialise_coefficient_activity(W)

            checked_nonempty = false
            for remaining_id in eachindex(mset.exponents)
                entries = factorisation_plan[remaining_id]
                isempty(entries) && continue

                for target_word_id in eachindex(word_set)
                    isempty(WD.entries_for(
                        term_cache.arity_cache.shuffle_plan,
                        target_word_id)) && continue

                    cached = zeros(2)
                    accumulate_factorisations!(
                        cached, term, W, remaining_id, target_word_id,
                        orders, term_cache;
                        external_multiplier = 3,
                        active_coefficients = active_coefficients
                    )
                    reference = zeros(2)
                    explicit_dense_reference!(
                        reference, term, W, remaining_id, target_word_id,
                        orders, term_cache; external_multiplier = 3
                    )
                    @test cached ≈ reference rtol = 1e-12
                    checked_nonempty = true
                end
            end
            @test checked_nonempty
        end
    end

    @testset "FEM element-major active replay" begin
        fixture = assembly_fixture(
            model_dimension = 1,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        mi_0 = monomial_id(mset, 1)
        mi_1 = monomial_id(mset, 2)
        mi_2 = monomial_id(mset, 3)
        mi_3 = monomial_id(mset, 4)
        remaining_id = mi_3
        empty_word_id = MORFETransientsWords.Words.EMPTY_WORD_ID
        word_1 = word_id(word_set, Word(1))
        word_11 = word_id(word_set, Word(1, 1))

        # Entry 1 is active only for (Word(1), Word(1)); entry 2 only
        # for (empty, Word(1,1)); entry 3 is structurally zero.
        W.poly.coefficients[1, 1, mi_0, word_1] = 2.0
        W.poly.coefficients[1, 1, mi_1, word_1] = 3.0
        W.poly.coefficients[1, 1, mi_2, empty_word_id] = 5.0
        W.poly.coefficients[1, 1, mi_3, word_11] = 7.0

        # This testset is about element-major replay plumbing (reinit/scatter/assemble
        # counts, activity filtering, multiplier bookkeeping), not orbit logic, and its
        # hand-written entry list is deliberately not closed under slot permutation.
        # Declaring the term fully asymmetric opts out of joint-symmetry canonicalisation
        # so each listed ordering is replayed on its own, as the expectations assume.
        term = MockFEMMap()
        term.fully_asymmetric = true
        tuple_entries = [
            (mi_0, mi_1),
            (mi_2, mi_3),
            (mi_1, mi_2)
        ]
        term_cache = make_term_cache(
            W,
            term,
            remaining_id,
            (1, 1),
            tuple_entries
        )
        @test term_cache.workspace isa SPM.StochasticFEMWorkspace
        active_coefficients = SPM._initialise_coefficient_activity(W)
        result = zeros(1)
        accumulate_factorisations!(
            result,
            term,
            W,
            remaining_id,
            word_11,
            (1, 1),
            term_cache;
            external_multiplier = 3,
            active_coefficients = active_coefficients
        )

        active_factorisations = term_cache.workspace.active_factorisations
        @test length(active_factorisations) == 2
        @test sort(last.(active_factorisations)) == [3, 6]
        @test term.reinit_count == length(term.elements)
        @test term.assemble_count == length(term.elements)
        @test term.reinitialised_elements == collect(term.elements)
        @test term.assembled_elements == collect(term.elements)
        @test term.scatter_count ==
              length(term.elements) * 2 * 2
        @test term.accumulate_count ==
              length(term.elements) * 2 * term.n_qp
        @test term.observed_multipliers ==
              repeat([6, 6, 3, 3], length(term.elements))

        direct_reference = 0.0
        for element in term.elements
            for quadrature_point in 1:term.n_qp
                weight = Float64(quadrature_point)
                direct_reference += 6 * (2element) * (3element) * weight +
                                    3 * (5element) * (7element) * weight
            end
        end
        @test result == [direct_reference]

        # Cached inactivity filters nonzero coefficients before the element loop.
        inactive_coefficients = falses(size(active_coefficients))
        reset_counters!(term)
        zero_result = zeros(1)
        accumulate_factorisations!(
            zero_result,
            term,
            W,
            remaining_id,
            word_11,
            (1, 1),
            term_cache;
            external_multiplier = 3,
            active_coefficients = inactive_coefficients
        )
        @test isempty(active_factorisations)
        @test iszero(zero_result)
        @test term.reinit_count == 0
        @test term.scatter_count == 0
        @test term.accumulate_count == 0
        @test term.assemble_count == 0
    end

    @testset "FEM external-only arguments (Q = 0)" begin
        fixture = assembly_fixture(
            model_dimension = 1,
            model_order = 1
        )
        W, mset, word_set = fixture.W, fixture.mset, fixture.word_set
        first_monomial_id = monomial_id(mset, 1)
        empty_word_id = MORFETransientsWords.Words.EMPTY_WORD_ID
        term = MockFEMMap(
            ;
            internal_arity = 0,
            external_multiplicity = 1
        )
        term_cache = make_term_cache(
            W,
            term,
            first_monomial_id,
            (),
            [()]
        )
        @test term_cache.workspace isa SPM.StochasticFEMWorkspace
        result = zeros(1)
        accumulate_factorisations!(
            result,
            term,
            W,
            first_monomial_id,
            empty_word_id,
            (),
            term_cache;
            external_multiplier = 4,
            external_arguments = (2.5,)
        )

        @test term.scatter_count == 0
        @test term.reinit_count == length(term.elements)
        @test term.assemble_count == length(term.elements)
        @test term.accumulate_count ==
              length(term.elements) * term.n_qp
        @test all(==(4), term.observed_multipliers)
        direct_reference = sum(
            4 * 2.5 * quadrature_point
        for _ in term.elements
        for quadrature_point in 1:term.n_qp
        )
        @test result == [direct_reference]

        # Exercise the public assembly route as well. A pure external FEM term used to
        # be intercepted by the dense-only helper here and fail before reaching the
        # element-major backend. This basis deliberately has no zero monomial: the
        # external scale is the coordinate that carries the term.
        external_mset = MI.all_multiindices_up_to(2, 1; min_degree = 1)
        external_word_set = WD.words_up_to_degree(1, 1; include_dt = false)
        external_coefficients = zeros(
            Float64, 1, 1, length(external_mset), length(external_word_set))
        external_W = SPM.StochasticParametrisation(
            SP.DenseStratonovichPolynomial(
                external_coefficients, external_mset, external_word_set),
            1)
        sigma = SVector(0, 1)
        sigma_id = MI.find_in_set(external_mset, sigma)::Int
        external_term = MockFEMMap(
            ; internal_arity = 0, external_multiplicity = 1)
        external_cache = make_term_cache(
            external_W, external_term, sigma_id, (), [()])
        outer_cache = (;
            buffers = (; term_force = zeros(1)),
            activity = (;
                active_coefficients = SPM._initialise_coefficient_activity(external_W)),
            plans = (; external_unit_vectors = [SVector(1)]))
        outer_result = zeros(1)
        SPM._accumulate_multilinear_term!(
            outer_result, external_W, sigma, sigma_id,
            MORFETransientsWords.Words.EMPTY_WORD_ID, external_cache, outer_cache)

        outer_reference = sum(
            quadrature_point
        for _ in external_term.elements
        for quadrature_point in 1:external_term.n_qp)
        @test outer_result == [outer_reference]
        @test external_term.scatter_count == 0
        @test external_term.reinit_count == length(external_term.elements)
        @test external_term.assemble_count == length(external_term.elements)
    end
end

end # module StochasticAssemblyTests
