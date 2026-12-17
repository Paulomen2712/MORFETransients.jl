module StochasticFullOrderModelTests

using LinearAlgebra
using SparseArrays
using Test
using MORFE
using MORFETransients
using MORFETransients: max_degree   # not exported
include(joinpath(@__DIR__, "..", "CorePreamble.jl"))

struct GenericQuadraticMap{F} <: AbstractMultilinearMap{1}
    f!::F
    multiindex::Tuple{Int}
    multiplicity_external::Int
    deg::Int
    fully_asymmetric::Bool
end

quadratic_first_order = MultilinearMap(
    (result, left, right) -> (result[2] += 0.5 * left[1] * right[1]),
    (2,);
    fully_asymmetric = false
)

cubic_first_order = MultilinearMap(
    (result, first, second, third) -> (result[1] += first[1] * second[1] * third[1]),
    (3,);
    fully_asymmetric = false
)

quadratic_second_order = MultilinearMap(
    (result, left, right) -> (result[1] += 0.25 * left[1] * right[1]),
    (2, 0);
    fully_asymmetric = false
)

quadratic_third_order = MultilinearMap(
    (result, left, right) -> (result[2] += left[1] * right[1]),
    (2, 0, 0);
    fully_asymmetric = false
)

@testset "Stochastic full-order models" begin
    n = 2
    @test !isdefined(FOM, :StochasticNDOrderModel)
    @test !isdefined(MORFE, :StochasticNDOrderModel)
    I₂ = Matrix{Float64}(I, n, n)

    @testset "First-order wrapper and force evaluation" begin
        base = NthOrderModel(
            (2.0 * I₂, I₂),
            (quadratic_first_order,)
        )
        noise_1 = LoadContribution(
            base;
            linear_terms = ([1.0 2.0; -1.0 0.5],),
            nonlinear_terms = (quadratic_first_order,)
        )
        noise_2 = LoadContribution(
            base;
            linear_terms = ([-0.5 0.0; 0.0 0.25],),
            nonlinear_terms = (cubic_first_order,)
        )
        model = @inferred StochasticFullOrderModel(
            base, (noise_1, noise_2))

        @test model_order(model) == 1
        @test model_dimension(model) == n
        @test load_count(model) == 2
        @test deterministic_model(model) === base
        @test load_contribution(model, 1) === noise_1
        @test load_contribution(model, 2) === noise_2
        @test_throws ArgumentError load_contribution(model, 0)
        @test max_degree(model) == 3

        A, B = linear_first_order_matrices(model)
        @test A == -base.linear_terms[1]
        @test B == base.linear_terms[2]

        x = [2.0, -1.0]
        force = zeros(n)
        for polynomial_degree in 0:2
            evaluate_load_force_terms!(
                force, noise_1, polynomial_degree, (x,))
        end
        expected = noise_1.linear_terms[1] * x + [0.0, 0.5 * x[1]^2]
        @test force ≈ expected

        second_channel_force = zeros(n)
        evaluate_load_force_terms!(
            second_channel_force, model, 2, 1, (x,))
        @test second_channel_force ≈ noise_2.linear_terms[1] * x

        generic_term = GenericQuadraticMap(
            (result, left, right) -> (result[1] += left[1] * right[1]),
            (2,),
            0,
            2,
            false
        )
        generic_noise = LoadContribution(
            base; nonlinear_terms = (generic_term,))
        @test only(generic_noise.nonlinear_terms) === generic_term
    end

    @testset "Second-order wrapper" begin
        base = NthOrderModel(
            (I₂, 2.0 * I₂, 3.0 * I₂),
            (quadratic_second_order,)
        )
        noise = LoadContribution(
            base;
            linear_terms = (
                [1.0 2.0; 3.0 4.0],
                [-1.0 0.5; 0.25 2.0]
            ),
            nonlinear_terms = (quadratic_second_order,)
        )
        model = @inferred StochasticFullOrderModel(base, (noise,))

        @test model isa StochasticFullOrderModel
        @test model_order(model) == 2
        @test model_dimension(model) == n
        @test load_count(model) == 1
        @test deterministic_model(model) === base
        @test load_contribution(model, 1) === noise
        @test max_degree(model) == 2

        x = [2.0, -1.0]
        xdot = [-0.5, 3.0]
        force = zeros(n)
        for polynomial_degree in 0:2
            evaluate_load_force_terms!(
                force, noise, polynomial_degree, (x, xdot))
        end
        expected = noise.linear_terms[1] * x +
                   noise.linear_terms[2] * xdot +
                   [0.25 * x[1]^2, 0.0]
        @test force ≈ expected

        deterministic_rhs = zeros(n, 2)
        SFOM.add_force_to_deterministic_rhs!(deterministic_rhs, force, base)
        @test deterministic_rhs[:, 1] == zeros(n)
        @test deterministic_rhs[:, 2] == force

        coefficient = hcat(x, xdot)
        A_result = zeros(n, 2)
        SFOM.stochastic_A!(A_result, coefficient, base)
        @test A_result[:, 1] == xdot
        @test A_result[:, 2] ≈
              -(base.linear_terms[1] * x +
                base.linear_terms[2] * xdot)

        B_result = zeros(n, 2)
        SFOM.stochastic_B!(B_result, coefficient, base)
        @test B_result[:, 1] == x
        @test B_result[:, 2] ≈ base.linear_terms[3] * xdot
    end

    @testset "Third-order model and heterogeneous diffusion fields" begin
        base = NthOrderModel(
            (I₂, 2.0 * I₂, 3.0 * I₂, 4.0 * I₂),
            (quadratic_third_order,)
        )
        dense_noise = LoadContribution(
            base;
            linear_terms = (
                [1.0 0.0; 0.0 2.0],
                [0.5 0.0; 0.0 -1.0],
                [-2.0 0.0; 0.0 0.25]
            )
        )
        sparse_noise = LoadContribution(
            base;
            linear_terms = (
                sparse([0.0 1.0; 0.0 0.0]),
                spzeros(n, n),
                sparse([1.5 0.0; 0.0 -0.5])
            )
        )
        model = @inferred StochasticFullOrderModel(
            base, (dense_noise, sparse_noise))

        @test model isa StochasticFullOrderModel
        @test model_order(model) == 3
        @test model_dimension(model) == n
        @test load_count(model) == 2
        @test load_contribution(model, 1) === dense_noise
        @test load_contribution(model, 2) === sparse_noise

        x = [1.0, 2.0]
        xdot = [-1.0, 0.5]
        xddot = [0.25, -0.75]
        sparse_force = zeros(n)
        evaluate_load_force_terms!(
            sparse_force, model, 2, 1, (x, xdot, xddot))
        @test sparse_force ≈
              sparse_noise.linear_terms[1] * x +
              sparse_noise.linear_terms[2] * xdot +
              sparse_noise.linear_terms[3] * xddot

        deterministic_rhs = zeros(n, 3)
        SFOM.add_force_to_deterministic_rhs!(
            deterministic_rhs, sparse_force, base)
        @test deterministic_rhs[:, 1:2] == zeros(n, 2)
        @test deterministic_rhs[:, 3] == sparse_force

        coefficient = hcat(x, xdot, xddot)
        A_result = zeros(n, 3)
        SFOM.stochastic_A!(A_result, coefficient, base)
        @test A_result[:, 1] == xdot
        @test A_result[:, 2] == xddot
        @test A_result[:, 3] ≈
              -(base.linear_terms[1] * x +
                base.linear_terms[2] * xdot +
                base.linear_terms[3] * xddot)

        B_result = zeros(n, 3)
        SFOM.stochastic_B!(B_result, coefficient, base)
        @test B_result[:, 1] == x
        @test B_result[:, 2] == xdot
        @test B_result[:, 3] ≈ base.linear_terms[4] * xddot
    end

    @testset "Noise-scale helper" begin
        direction = ComplexF64[1.5, -0.25]
        term = load_scale_channel(direction; order = 1)
        @test term.multiindex == (0,)
        @test term.multiplicity_external == 1
        @test term.deg == 1
        result = zeros(ComplexF64, 2)
        MORFE.MultilinearMaps.evaluate_term!(result, term, (ComplexF64[0, 0],), ComplexF64[2.0])
        @test result ≈ 2 .* direction
        @test_throws ArgumentError load_scale_channel(direction; order = 0)
        first_base = NthOrderModel((zeros(2, 2), Matrix{Float64}(I, 2, 2)))
        external_base = linear_model(
            (zeros(2, 2), Matrix{Float64}(I, 2, 2)), LOAD_SCALE_SYSTEM)
        external_noise = LoadContribution(
            external_base; nonlinear_terms = (term,))
        @test external_system_size(first_base) == 0
        @test external_system_size(external_base) == 1
        @test external_system_size(
            StochasticFullOrderModel(external_base, (external_noise,))) == 1
        @test_throws ArgumentError LoadContribution(
            first_base; nonlinear_terms = (term,))
    end

    # The `constant =` keyword (an older form of the additive noise) is gone: an old caller gets Julia's own "unsupported keyword" error and
    # the README's sentence on where the additive amplitude went. Asserted so that the
    # keyword does not quietly come back as an accepted no-op.
    @testset "`constant =` is not a keyword of either constructor" begin
        first_base = NthOrderModel((I₂, 2.0 * I₂))
        second_base = NthOrderModel(
            (I₂, 2.0 * I₂, 3.0 * I₂), (quadratic_second_order,))
        for base in (first_base, second_base)
            @test_throws MethodError LoadContribution(base; constant = zeros(ComplexF64, n))
        end
    end

    @testset "Model order and dimension validation" begin
        second_base = NthOrderModel(
            (I₂, 2.0 * I₂, 3.0 * I₂),
            (quadratic_second_order,)
        )
        first_base = NthOrderModel((I₂, 2.0 * I₂))
        first_noise = LoadContribution(first_base)

        @test_throws DimensionMismatch LoadContribution(
            second_base; linear_terms = (I₂,))
        @test_throws DimensionMismatch LoadContribution(
            second_base;
            linear_terms = (I₂, zeros(n + 1, n + 1))
        )
        @test_throws ArgumentError LoadContribution(
            second_base; nonlinear_terms = (quadratic_first_order,))
        @test_throws ArgumentError StochasticFullOrderModel(
            second_base, (first_noise,))

        other_base = NthOrderModel(
            (zeros(3, 3), Matrix{Float64}(I, 3, 3),
                Matrix{Float64}(I, 3, 3)),
            (MultilinearMap(
                (result, left, right) -> nothing,
                (2, 0);
                fully_asymmetric = false
            ),)
        )
        other_noise = LoadContribution(other_base)
        @test_throws DimensionMismatch StochasticFullOrderModel(
            second_base, (other_noise,))
    end
end

end # module
