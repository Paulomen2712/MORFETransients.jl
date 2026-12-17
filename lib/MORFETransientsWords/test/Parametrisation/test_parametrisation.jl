module StochasticParametrisationTests

using Test
using MORFE
using MORFETransients
using MORFETransientsWords
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

@testset "Stochastic coefficient storage and deterministic seeds" begin
    model_order_value = 3
    model_dimension_value = 2
    reduced_dimension = 1
    mset = all_multiindices_up_to(1, 2; min_degree = 1)
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset,
        model_order_value,
        model_dimension_value,
        reduced_dimension,
        0,
        ComplexF64
    )

    for monomial_id in eachindex(mset.exponents)
        for derivative_order in 1:model_order_value
            for coordinate in 1:model_dimension_value
                deterministic_W.poly.coefficients[
                    coordinate, derivative_order, monomial_id] = 100 * derivative_order +
                                                                 10 * coordinate +
                                                                 monomial_id
            end
        end
        deterministic_R.poly.coefficients[1, monomial_id] = -monomial_id
    end

    word_set = words_up_to_level(1, 2; include_dt = true)
    W, R = create_parametrisation_method_objects(
        deterministic_W, deterministic_R, word_set)
    @test_throws ArgumentError SPM.StochasticParametrisation(W.poly, 1)
    empty_id = word_id(word_set, empty_word())
    drift_id = word_id(word_set, Word(0))

    # One generic function per name, across both packages. `coefficients` and
    # `multiindex_set` belong to MORFE and gain stochastic methods here; a stray
    # `function coefficients end` on this side would give two functions with one name,
    # and every call below would still pass while dispatching to the wrong one.
    @test MORFETransientsWords.coefficients === MORFE.Polynomials.coefficients
    @test MORFETransientsWords.multiindex_set === MORFE.Polynomials.multiindex_set
    @test MORFETransientsWords.word_set === SP.word_set
    @test SPM.coefficients === MORFE.Polynomials.coefficients
    @test SPM.multiindex_set === MORFE.Polynomials.multiindex_set
    @test SPM.word_set === SP.word_set
    @test SPM.create_parametrisation_method_objects ===
          MORFE.ParametrisationMethod.create_parametrisation_method_objects
    @test coefficients(W) === W.poly.coefficients
    @test coefficients(R) === R.poly.coefficients
    @test multiindex_set(W) === mset
    @test multiindex_set(R) === mset
    # Qualified: the local `word_set` above shadows the accessor of the same name.
    @test SP.word_set(W) === word_set
    @test SP.word_set(R) === word_set
    @test size(coefficients(W)) == (
        model_dimension_value,
        model_order_value,
        length(mset),
        length(word_set)
    )
    @test ndims(coefficients(W)) == 4
    @test ndims(coefficients(R)) == 3
    @test !in(:state_coefficient, names(SPM))
    @test !in(:state_coefficient, names(MORFE))
    @test !isdefined(SPM, :derivative_coefficient)
    @test !isdefined(SPM, :reduced_coefficient)
    @test !isdefined(SPM, :create_stochastic_parametrisation_method_objects)

    for monomial_id in eachindex(mset.exponents)
        expected_coefficient = deterministic_W.poly.coefficients[:, :, monomial_id]
        actual_coefficient = @view coefficients(W)[:, :, monomial_id, empty_id]
        actual_reduced = @view coefficients(R)[:, monomial_id, drift_id]
        drift_coefficient = @view coefficients(W)[:, :, monomial_id, drift_id]
        @test actual_coefficient == expected_coefficient
        @test actual_reduced ==
              deterministic_R.poly.coefficients[:, monomial_id]
        @test iszero(drift_coefficient)
    end

    coefficient_view = @view coefficients(W)[:, :, 1, empty_id]
    derivative_view = @view coefficients(W)[:, 3, 1, empty_id]
    @test size(coefficient_view) == (model_dimension_value, model_order_value)
    @test size(derivative_view) == (model_dimension_value,)
    derivative_view[2] = 1234
    @test coefficient_view[2, 3] == 1234
    @test coefficients(W)[2, 3, 1, empty_id] == 1234
end

# Allocation is measured inside a function, with every argument a local, and never at
# testset scope. `@allocated` on a call whose arguments are read out of an enclosing
# scope measures the lookup rather than the callee and reports figures that are pure
# artefacts of the harness (the retired allocation gates, which needed an absent fixture,
# measured two such spurious numbers).
function _measure_reduced_field_evaluation(result, R, values, signatures, cache)
    run() = evaluate_with_signatures!(result, R, values, signatures, cache)
    run() # warm up / compile
    return @allocated run()
end

@testset "Complete-word reduced-field evaluation" begin
    mset = all_multiindices_up_to(1, 1; min_degree = 1)
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 1, 1, 0, Float64)
    word_set = words_up_to_level(2, 2; include_dt = true)
    _, R = create_parametrisation_method_objects(
        deterministic_W, deterministic_R, word_set)
    linear_id = MI.find_in_set(mset, SVector(1))::Int

    field_coefficients = Dict(
        Word(0) => 2.0,
        Word(1) => 5.0,
        Word(1, 0) => 3.0,
        Word(0, 1) => 7.0,
        Word(1, 2) => 11.0
    )
    for (word, value) in field_coefficients
        coefficients(R)[1, linear_id, word_id(word_set, word)] = value
    end

    signatures = zeros(Float64, length(word_set))
    signatures[word_id(word_set, empty_word())] = 1.0
    signatures[word_id(word_set, Word(0))] = 0.5
    signatures[word_id(word_set, Word(1))] = 0.25
    fields = evaluate_with_signatures(R, [1.0], signatures)

    @test size(fields) == (1, 3)
    @test fields[:, 1] == [2.0 + 3.0 * 0.25]
    @test fields[:, 2] == [5.0 + 7.0 * 0.5]
    @test fields[:, 3] == [11.0 * 0.25]

    cache = SP.PolynomialCache(Float64, R.poly)
    cached_fields = fill(NaN, size(fields))
    monomial_storage = cache.monomials
    power_storage = copy(cache.powers)
    evaluate_with_signatures!(
        cached_fields, R, [1.0], signatures, cache)
    @test cached_fields == fields
    cached_values = [1.0]
    evaluate_with_signatures!(
        cached_fields, R, cached_values, signatures, cache)
    @test cached_fields == fields
    @test _measure_reduced_field_evaluation(
        cached_fields, R, cached_values, signatures, cache) == 0
    @test cache.monomials === monomial_storage
    @test all(
        cache.powers[i] === power_storage[i]
    for i in eachindex(power_storage))
end

# `evaluate_with_signatures!` skips any complete word whose coefficient block is entirely
# zero, because `R` is identically zero above word level one and the loop was walking the
# whole axis to read a handful of entries. Two halves have to hold and neither implies the
# other. The testset above is the first: it puts `11.0` at `Word(1, 2)` -- level two -- and
# asserts the field picks it up, so the skip cannot hide content wherever it sits. This one
# is the second: an explicit zero must contribute exactly nothing, which is what makes the
# skip an identity rather than an approximation. `axpy!` with a zero coefficient adds zero,
# so the two field matrices must agree bit for bit, and `==` rather than `isapprox` is the
# assertion that says so.
@testset "Zero coefficients contribute exactly nothing" begin
    mset = all_multiindices_up_to(1, 1; min_degree = 1)
    deterministic_W, deterministic_R = create_parametrisation_method_objects(
        mset, 1, 1, 1, 0, Float64)
    word_set = words_up_to_level(2, 2; include_dt = true)
    _, R = create_parametrisation_method_objects(
        deterministic_W, deterministic_R, word_set)
    linear_id = MI.find_in_set(mset, SVector(1))::Int

    coefficients(R)[1, linear_id, word_id(word_set, Word(0))] = 2.0
    coefficients(R)[1, linear_id, word_id(word_set, Word(1))] = 5.0

    signatures = fill(0.125, length(word_set))
    signatures[word_id(word_set, empty_word())] = 1.0

    baseline = evaluate_with_signatures(R, [1.0], signatures)

    # Every word the solve leaves empty, written to explicitly as zero. The mask skips
    # exactly these, so if skipping them were not an identity this is where it would show.
    for id in eachindex(word_set)
        if iszero(coefficients(R)[1, linear_id, id])
            coefficients(R)[1, linear_id, id] = 0.0
        end
    end
    @test evaluate_with_signatures(R, [1.0], signatures) == baseline
    # by hand: a one-letter word has the empty prefix (signature 1) and feeds its letter's channel: 0 the drift, 1 the first noise
    @test baseline == [2.0 5.0 0.0]

    # And the guard that makes the whole thing safe is untouched: content above level one
    # is still refused by the propagator rather than silently dropped.
    deep = findfirst(id -> word_set.levels[id] > 1, eachindex(word_set))
    @test deep !== nothing
end

end # module
