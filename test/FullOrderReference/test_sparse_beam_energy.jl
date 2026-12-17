# =============================================================================
# (iv) FEM smoke: a sparse clamped–clamped beam in free decay
# =============================================================================
#
# What this asserts is the property the implicit midpoint rule has and an explicit step
# does not: on `M v̇ = −K x − C v` with symmetric `K, M ≻ 0` and `C ⪰ 0` the step satisfies
#
#     E⁺ − E = −Δt · v_midᵀ C v_mid ≤ 0 ,   E = ½ vᵀ M v + ½ xᵀ K x ,
#
# *exactly*, at any `Δt`, because `a⁺ᵀ A a⁺ − aᵀ A a = 2 a_midᵀ A Δa` for symmetric `A` and
# the step's own definition supplies `Δv` and `Δx`. So the undamped run conserves energy to
# round-off and the damped one decreases it monotonically, and neither statement is a
# tolerance chosen to pass. That is the whole reason this integrator exists: the reference
# has to be trustworthy on a mesh at a step size the physics chooses, not one `2/ω_max`
# chooses.
#
# **This is the in-package half of the test.** The other half — MORFEFerrite's
# in-memory St. Venant–Kirchhoff beam, with real `FEMMultilinearMap` element loops — cannot
# run here: `test/Project.toml` does not depend on MORFEFerrite or Ferrite. It runs from `benchmark/benchmark_fom_second_order.jl`,
# which builds its own environment.

# Consistent-mass Euler–Bernoulli elements, two degrees of freedom per node `(w, θ)`, both
# ends clamped. Hand-assembled rather than imported: this file is in the package's test
# environment, which has no FEM backend, and the element matrices are textbook.
function clamped_beam_model(;
        elements::Integer = 40,
        length_total::Real = 1.0,
        bending_stiffness::Real = 1.0,
        mass_per_length::Real = 1.0,
        rayleigh_alpha::Real = 0.0,
        rayleigh_beta::Real = 0.0
)
    h = length_total / elements
    nodes = elements + 1
    total = 2 * nodes
    stiffness = zeros(Float64, total, total)
    mass = zeros(Float64, total, total)
    element_stiffness = (bending_stiffness / h^3) .* [12.0 6h -12.0 6h
                         6h 4h^2 -6h 2h^2
                         -12.0 -6h 12.0 -6h
                         6h 2h^2 -6h 4h^2]
    element_mass = (mass_per_length * h / 420) .* [156.0 22h 54.0 -13h
                    22h 4h^2 13h -3h^2
                    54.0 13h 156.0 -22h
                    -13h -3h^2 -22h 4h^2]
    for element in 1:elements
        slots = (2 * element - 1):(2 * element + 2)
        @views stiffness[slots, slots] .+= element_stiffness
        @views mass[slots, slots] .+= element_mass
    end
    free = 3:(total - 2)
    K = sparse(stiffness[free, free])
    M = sparse(mass[free, free])
    C = sparse(rayleigh_alpha .* M .+ rayleigh_beta .* K)
    return (; K, C, M, free_count = length(free), step = h)
end

function mechanical_energy(K, M, position, velocity)
    real(0.5 * dot(velocity, M * velocity) + 0.5 * dot(position, K * position))
end

function energy_history(K, M, trajectory)
    return [mechanical_energy(K, M, view(trajectory, :, 1, sample),
                view(trajectory, :, 2, sample)) for sample in axes(trajectory, 3)]
end

@testset "(iv) sparse clamped beam, free decay, 200 steps" begin
    steps = 200
    step_size = 1.0e-3

    @testset "the fixture is a mesh, not a fixture-sized matrix" begin
        beam = clamped_beam_model()
        @test beam.free_count == 78
        @test issparse(beam.K) && issparse(beam.M)
        # Banded: the whole cost argument is that `M + ½ΔtC + ¼Δt²K` factorises cheaply.
        @test nnz(beam.K) / beam.free_count^2 < 0.11
    end

    # A first-bending-like initial shape: a static deflection under a mid-span load, which
    # is a smooth, admissible field rather than a single excited node.
    function initial_shape(beam)
        load = zeros(Float64, beam.free_count)
        load[beam.free_count ÷ 2] = 1.0
        displacement = beam.K \ load
        return displacement ./ maximum(abs, displacement) .* 1.0e-3
    end

    @testset "undamped: energy conserved to round-off" begin
        beam = clamped_beam_model()
        # `Δt = 1e-3` against this mesh's `2/ω_max`: the explicit stability limit is smaller by orders of magnitude, which is
        # the reason for the file; the implicit step below is stable and conserves the energy exactly. (Folded in from the
        # testset "a stiff step an explicit reference could not take", which repeated this run, 13 December 2026.)
        pencil_radius = sqrt(maximum(abs, eigvals(Matrix(beam.M) \ Matrix(beam.K))))
        @test 2 / pencil_radius < step_size / 20
        model = linear_model((beam.K, beam.C, beam.M), LOAD_SCALE_SYSTEM)
        stochastic = StochasticFullOrderModel(model,
            (LoadContribution(model;
                nonlinear_terms = (load_scale_channel(
                    zeros(Float64, beam.free_count); order = 2),)),))
        start = hcat(initial_shape(beam), zeros(Float64, beam.free_count))
        increments = zeros(Float64, 2, steps)
        increments[1, :] .= step_size
        trajectory = integrate_full_order(stochastic, start, increments;
            external_state = [0.0])
        @test eltype(trajectory) == Float64   # a real pencil stays real
        @test all(isfinite, trajectory)
        energies = energy_history(beam.K, beam.M, trajectory)
        @test energies[1] > 0
        @test maximum(abs, energies .- energies[1]) / energies[1] < 1.0e-10
        # The beam is genuinely moving: a state that never left the initial shape would
        # conserve energy too.
        @test maximum(abs, trajectory[:, 2, :]) > 0.1 * maximum(abs, trajectory[:, 1, :])
    end

    @testset "damped: total energy non-increasing at every step" begin
        beam = clamped_beam_model(; rayleigh_alpha = 0.5, rayleigh_beta = 1.0e-4)
        model = linear_model((beam.K, beam.C, beam.M), LOAD_SCALE_SYSTEM)
        stochastic = StochasticFullOrderModel(model,
            (LoadContribution(model;
                nonlinear_terms = (load_scale_channel(
                    zeros(Float64, beam.free_count); order = 2),)),))
        start = hcat(initial_shape(beam), zeros(Float64, beam.free_count))
        increments = zeros(Float64, 2, steps)
        increments[1, :] .= step_size
        trajectory = integrate_full_order(stochastic, start, increments; external_state = [0.0])
        energies = energy_history(beam.K, beam.M, trajectory)
        differences = diff(energies)
        @test all(<=(8 * eps(energies[1])), differences)
        @test energies[end] < energies[1]
    end
end
