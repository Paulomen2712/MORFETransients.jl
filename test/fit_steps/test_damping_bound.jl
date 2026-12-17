# test_damping_bound.jl — the damping bound and the choice on validation records of the thesis's Chapter 8 (14 Dec 2026):
# DeclaredMasters/DampingBound.jl. The bound against its formula, the amplitudes against a free run, the choice by the loss.
@testset "Chapter 8: the damping bound and the choice on validation records" begin
    h = 0.05
    n = 200
    path = vcat(fill(h, 1, n), 0.1 .* randn(MersenneTwister(7), 1, n))
    Φ = reshape(ComplexF64[0.3, 1 / sqrt(2)], 2, 1)
    mk(λ, G) = FP.IdentifiedModel(h, [λ], reshape(ComplexF64[0.8 + 0.1im], 1, 1), Φ, reshape(ComplexF64[G], 1, 1),
        ComplexF64[], zeros(ComplexF64, 2, 0, 1), FP.IdentificationBlock[], Vector{ComplexF64}[], FP.WordSpec[], 2, 4, :midpoint)
    # the bound by its formula: Re λ = -0.1, Re G = 0.2, ρ = 1: -0.1 + 0.2 > -0.05, so Re G becomes 0.05 and the rate -0.05
    m = mk(complex(-0.1, 1.3), 0.2 + 0.3im)
    b, rows = FP.bound_master_damping(m, [1.0])
    @test b.G[1, 1] ≈ 0.05 + 0.3im
    @test rows[1].changed && rows[1].after ≈ -0.05
    @test b.λ == m.λ && b.B == m.B && b.Φ == m.Φ                     # only the cubic row's real part moves
    # inside the bound already, or a stiffening (negative) cubic term: unchanged
    b2, rows2 = FP.bound_master_damping(mk(complex(-0.1, 1.3), 0.01 + 0.3im), [1.0])
    @test !rows2[1].changed && b2.G == mk(complex(-0.1, 1.3), 0.01 + 0.3im).G
    @test !FP.bound_master_damping(mk(complex(-0.1, 1.3), -0.5 + 0.0im), [3.0])[2][1].changed
    @test_throws ArgumentError FP.bound_master_damping(m, [1.0]; fraction = 1.5)
    @test_throws DimensionMismatch FP.bound_master_damping(m, [1.0, 2.0])
    # the trained amplitude is the largest |z| of the free run
    lin = mk(complex(-0.1, 1.3), 0.0im)
    ρ, blew = FP.master_amplitudes(lin, [(; path)])
    zs = zeros(ComplexF64, 1, n + 1)
    FP.simulate(lin, path; zout = zs)
    @test ρ[1] == maximum(abs, zs) && isempty(blew)
    @test FP.bound_master_damping(lin, [(; path)])[1].G == lin.G
    # the choice: the model that made the validation records has the least loss; `nothing` is skipped
    Y = FP.simulate(lin, path)
    val = [(; t = h .* (0:n), Y, path)]
    other = mk(complex(-0.3, 1.1), 0.0im)
    k, losses = FP.choose_on_validation([other, nothing, lin], val; sensor_weights = [1.0, 1.0])
    @test k == 3 && losses[2] == Inf && losses[3] < 1e-20
end
