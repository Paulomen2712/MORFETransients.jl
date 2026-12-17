module StochasticLowerOrderCouplingTests

using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

function stochastic_objects(
        variable_count::Int,
        polynomial_degree::Int,
        model_order_value::Int,
        model_dimension_value::Int,
        word_set;
        external_dimension::Int = 0
)
    mset = all_multiindices_up_to(
        variable_count, polynomial_degree; min_degree = 1)
    reduced_dimension = variable_count - external_dimension
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset,
        model_order_value,
        model_dimension_value,
        reduced_dimension,
        external_dimension,
        Float64
    )
    W, R = create_parametrisation_method_objects(
        deterministic_W,
        deterministic_R,
        word_set
    )
    return mset, W, R
end

function cached_lower_order_couplings!(
        accumulator,
        gamma,
        target_word_id::Int,
        W,
        R;
        include_current_known_rows::Bool = false
)
    shuffle_plan = WD.build_shuffle_plan(W.poly.word_set, Val(2); MT = Int)
    coupling_terms = LOC._lower_order_coupling_terms(W.poly.multiindex_set, gamma)
    active_coefficients = SPM._initialise_coefficient_activity(W)
    # Scanned from `R` rather than asserted, so these tests exercise the same mask
    # the solver builds, and a fixture that sets `R` by hand is picked up.
    active_reduced_words = SPM._initialise_reduced_word_activity(R)
    target = LOC._target_word(W.poly.word_set, target_word_id)
    decoded_entries = LOC.DecodedCouplingEntry[]
    LOC._decode_coupling_entries!(
        decoded_entries,
        W.poly.word_set,
        shuffle_plan,
        target
    )
    return LOC._compute_lower_order_couplings!(
        accumulator,
        decoded_entries,
        W.poly,
        R.poly,
        coupling_terms,
        active_coefficients,
        active_reduced_words;
        include_current_known_rows
    )
end

@testset "Complete-word stochastic transport" begin
    @test !isdefined(MORFE, :StochasticLowerOrderCouplings)
    @test !isdefined(LOC, :compute_stochastic_lower_order_coupling!)
    @test !isdefined(LOC, :compute_stochastic_lower_order_coupling)

    @testset "transport contains no degree-zero reduced coefficient" begin
        word_set = words_up_to_level(1, 1; include_dt = true)
        mset, W, R = stochastic_objects(1, 2, 1, 1, word_set)
        quadratic_id = monomial_id(mset, SVector(2))
        empty_word_id = word_id(word_set, empty_word())
        target_word_id = word_id(word_set, Word(1))

        w_coefficient(W, quadratic_id, empty_word_id)[1, 1] = 1.75
        terms = LOC._lower_order_coupling_terms(mset, SVector(1))
        @test all(term -> sum(mset[term.beta_id]) >= 1, terms)

        transport = zeros(1, 1)
        cached_lower_order_couplings!(
            transport, SVector(1), target_word_id, W, R)
        @test iszero(only(transport))
    end

    @testset "final-letter routing and coefficient accumulation" begin
        word_set = words_up_to_level(1, 3; include_dt = true)
        mset, W, R = stochastic_objects(1, 3, 2, 1, word_set)
        eta_id = monomial_id(mset, SVector(2))
        beta_id = eta_id
        target_id = word_id(word_set, Word(1, 0))

        w_coefficient(W, eta_id, word_id(word_set, Word(1))) .= reshape([2.0, 3.0], 1, 2)
        r_coefficient(R, beta_id, word_id(word_set, Word(0)))[1] = -3.0

        transport = zeros(1, 2)
        cached_lower_order_couplings!(
            transport, SVector(3), target_id, W, R)
        @test transport ≈ reshape([-12.0, -18.0], 1, 2)

        gamma = SVector(3)
        gamma_id = monomial_id(mset, gamma)
        shuffle_plan = WD.build_shuffle_plan(word_set, Val(2))
        coupling_term_table = LOC._lower_order_coupling_term_table(mset)
        empty_word_id = word_id(word_set, empty_word())
        cached_transport = zeros(1, 2)
        # Decode once, then replay -- the same two steps the solve traversal takes, and
        # the only shape the coupling kernel now offers.
        decoded = LOC._decode_coupling_entries!(
            LOC.DecodedCouplingEntry[], W.poly.word_set, shuffle_plan,
            LOC._target_word(word_set, target_id))
        LOC._compute_lower_order_couplings!(
            cached_transport,
            decoded,
            W.poly,
            R.poly,
            coupling_term_table[gamma_id],
            SPM._initialise_coefficient_activity(W),
            SPM._initialise_reduced_word_activity(R)
        )
        @test cached_transport ≈ transport

        # The same prefix paired with the wrong final letter must not enter.
        r_coefficient(R, beta_id, word_id(word_set, Word(1)))[1] = 100.0
        fill!(transport, 0.0)
        cached_lower_order_couplings!(
            transport, SVector(3), target_id, W, R)
        @test transport ≈ reshape([-12.0, -18.0], 1, 2)
    end

    @testset "repeated shuffle multiplicity" begin
        word_set = words_up_to_level(1, 3; include_dt = true)
        mset, W, R = stochastic_objects(1, 3, 2, 1, word_set)
        degree_two_id = monomial_id(mset, SVector(2))
        a = [1.25, -0.75]
        r = -0.4
        w_coefficient(W, degree_two_id, word_id(word_set, Word(1))) .= reshape(a, 1, 2)
        r_coefficient(
            R, degree_two_id, word_id(word_set, Word(1, 1)))[1] = r

        coupling_term = only(filter(
            term -> term.beta_id == degree_two_id &&
                    term.component == 1 &&
                    term.parametrisation_id == degree_two_id,
            LOC._lower_order_coupling_terms(mset, SVector(3))
        ))
        prefix_id = word_id(word_set, Word(1, 1))
        factor_word_id = word_id(word_set, Word(1))
        shuffle_entry = only(filter(
            entry -> entry.factor_indices == (factor_word_id, factor_word_id),
            WD.entries_for(
                WD.build_shuffle_plan(word_set, Val(2); MT = Int),
                prefix_id
            )
        ))
        ordinary_multiplier = Int(shuffle_entry.multiplier) *
                              coupling_term.derivative_multiplier
        checked_multiplier = Base.Checked.checked_mul(
            Int(shuffle_entry.multiplier),
            coupling_term.derivative_multiplier
        )
        @test coupling_term.derivative_multiplier == 2
        @test Int(shuffle_entry.multiplier) == 2
        @test ordinary_multiplier == checked_multiplier
        @test ordinary_multiplier == 4

        transport = zeros(1, 2)
        cached_lower_order_couplings!(
            transport,
            SVector(3),
            word_id(word_set, Word(1, 1, 1)),
            W,
            R
        )
        @test vec(transport) ≈ 4 * r .* a
    end

    @testset "multiple noise channels route by final letter" begin
        word_set = words_up_to_level(2, 2; include_dt = true)
        mset, W, R = stochastic_objects(1, 2, 1, 1, word_set)
        beta_id = monomial_id(mset, SVector(1))
        target_id = word_id(word_set, Word(1, 2))

        w_coefficient(W, beta_id, word_id(word_set, Word(1)))[1, 1] = 2.5
        r_coefficient(R, beta_id, word_id(word_set, Word(2)))[1] = -0.4
        # Same prefix attached to another channel must not contribute.
        r_coefficient(R, beta_id, word_id(word_set, Word(1)))[1] = 100.0

        transport = zeros(1, 1)
        cached_lower_order_couplings!(
            transport, SVector(1), target_id, W, R)
        @test isapprox(only(transport), -1.0)
    end

    @testset "all components, including an external row" begin
        word_set = words_up_to_level(1, 3; include_dt = true)
        mset, W, R = stochastic_objects(
            2, 3, 1, 1, word_set; external_dimension = 1)
        gamma = SVector(2, 1)
        eta_id = monomial_id(mset, SVector(1, 2))
        beta_id = monomial_id(mset, SVector(1, 0))
        a = 1.25
        r = -0.4

        w_coefficient(W, eta_id, word_id(word_set, Word(1)))[1, 1] = a
        r_coefficient(
            R, beta_id, word_id(word_set, Word(1, 1)))[2] = r

        transport = zeros(1, 1)
        cached_lower_order_couplings!(
            transport,
            gamma,
            word_id(word_set, Word(1, 1, 1)),
            W,
            R
        )
        # derivative factor 2 times shuffle multiplicity 2. This is the
        # off-triangular i=2 contribution excluded by the deterministic i<j path.
        @test transport[1, 1] == 4 * a * r
    end

    @testset "only the current endpoint is excluded" begin
        word_set = words_up_to_level(1, 3; include_dt = true)
        mset, W, R = stochastic_objects(2, 3, 1, 1, word_set)
        gamma = SVector(2, 1)
        gamma_id = monomial_id(mset, gamma)
        unit_id = monomial_id(mset, SVector(1, 0))
        target_id = word_id(word_set, Word(1, 1, 1))

        w_coefficient(W, unit_id, word_id(word_set, empty_word()))[1, 1] = 2.0
        r_coefficient(R, gamma_id, target_id)[1] = 9.0

        transport = fill(NaN, 1, 1)
        cached_lower_order_couplings!(
            transport, gamma, target_id, W, R)
        @test iszero(only(transport))

        cached_lower_order_couplings!(
            transport,
            gamma,
            target_id,
            W,
            R;
            include_current_known_rows = true
        )
        @test only(transport) == 18.0
    end
end

# An instrument, retired into assertions. Counting what the `β = 0` transport slice was
# losing answered in closed form — every drop was a top-degree `β = 0` term,
# `NVAR × binomial(degree + NVAR − 1, NVAR − 1)` of them, and nothing else was ever
# dropped.
@testset "Transport enumerates 0 ≺ β ⪯ γ" begin
    CASES = ((1, 3), (2, 3), (2, 5), (3, 4))

    @testset "every β is positive and bounded by γ" begin
        # one assertion per case over every (γ, term); the offending (γ, term) listed
        for (variable_count, degree) in CASES
            mset = all_multiindices_up_to(variable_count, degree; min_degree = 1)
            table = LOC._lower_order_coupling_term_table(mset)
            off = Tuple{Int, Any}[]
            for (gamma_id, terms) in enumerate(table)
                gamma = mset[gamma_id]
                for term in terms
                    beta = mset[term.beta_id]
                    (sum(beta) >= 1 && all(beta .<= gamma) &&
                     sum(mset[term.parametrisation_id]) <= sum(gamma)) ||
                        push!(off, (gamma_id, term))
                end
            end
            @test isempty(off)
        end
    end

    @testset "the enumeration count matches positive β candidates" begin
        for (variable_count, degree) in CASES
            mset = all_multiindices_up_to(variable_count, degree; min_degree = 1)
            table = LOC._lower_order_coupling_term_table(mset)
            expected = sum(eachindex(mset.exponents); init = 0) do gamma_id
                gamma = mset[gamma_id]
                variable_count * length(
                    MI.indices_in_box_with_bounded_degree(
                    mset, gamma, 1, sum(gamma) + 1))
            end
            @test sum(length, table; init = 0) == expected
        end
    end
end

end # module
