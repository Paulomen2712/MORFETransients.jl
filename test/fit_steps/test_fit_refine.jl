# test_fit_refine.jl — a refinement that says when it has not converged, and goes on (`refine`, `with_master`).
# Guards: (a) a run without a flag is returned as `_stage` gives it, to the last digit; (b) a run stopped by rejected steps says so,
# and the continuation from it reaches the truth; (c) a run that ends at its cap is flagged and continued; (d) the model with
# one master fewer, written with that master, reads the same, and a run that ends above its loss starts again from it; (e) no time left: the
# flag stays; (f) `identify_linear_part` leaves out a real rate beyond the reach of the samples only after it had to reject a design.
@testset "Refinement with flags" begin
    h = 0.1
    n = 1500
    rng = MersenneTwister(1212)
    G = (:λ, :B, :Φ, :G, :μ, :A)
    f = repeat(randn(rng, n ÷ 15), inner = 15)
    r = [fs_tm_linear_record(f, h)]
    S = FP.sensor_weights(r)
    λt = fs_tm_eigs()
    lin(λ, ρ = ComplexF64[]) = (A = FP._vp(vcat(λ, ρ), r, S, h, :midpoint)[1];
        (; λ, ρ, A = A[:, 1:length(λ), :], Ar = A[:, (length(λ) + 1):end, :],
            D = zeros(2, 1), direct = Int[]))
    off = λt .* complex(1.02, 0.0)
    same(a, b) = all(isequal(getfield(a, k), getfield(b, k))
    for k in (:λ, :B, :Φ, :G, :μ, :A, :D))
    m0 = FP._from_linear(lin(off), Int[], h)
    mf = 400 * length(FP._pack(m0, G))
    one, sol = FP._stage(m0, G, r, S, 0; bound = :reject, maxfev = mf)                                        # (a)
    two, i = FP.refine(m0, G, r, S; maxfev = mf)
    @test sol.stopped === :minimum && same(one, two) && i.nfev == sol.nfev && i.converged &&
          i.flagged === :none && length(i.runs) == 1
    b = FP._lm(θ -> θ[1] <= 0 ? nothing : [θ[1] + 1, θ[2] - 1], [1.0, 3.0])           # (b) the minimum lies past the bound
    @test b.stopped === :refused && !b.converged && b.cost > 1 &&
          FP._lm(θ -> [θ[1] + 1], [3.0]).stopped === :minimum
    _, i = FP.refine(m0,
        G,
        r,
        S;
        maxfev = mf,
        first = (; model = m0, loss = FP.simulation_loss(m0, r; sensor_weights = S),
            stopped = :refused))
    @test i.flagged === :refused && i.converged && i.runs[1].bound === :reflect &&
          i.loss < 1e-12 && length(i.runs) == 1
    _, i = FP.refine(m0, G, r, S; maxfev = 2 * length(FP._pack(m0, G)) + 4)                                   # (c)
    @test i.flagged === :cap && i.runs[2].loss < i.runs[1].loss && length(i.runs) <= 3
    l0 = FP.simulation_loss(m0, r; sensor_weights = S)
    w = FP.with_master(m0, 2)                               # (d)
    @test length(w.λ) == 1 && length(w.μ) == 1 && all(iszero, w.G) &&
          abs(FP.simulation_loss(w, r; sensor_weights = S) / l0 - 1) < 1e-4
    bad = (; model = w, loss = 10 * l0, stopped = :minimum)
    _, i = FP.refine(w, G, r, S; maxfev = mf, smaller = w, first = bad)
    @test i.flagged === :above_smaller && i.runs[1].from === :smaller &&
          i.loss <= l0 * (1 + 1e-4) && i.reason !== :above_smaller
    _, i = FP.refine(m0, G, r, S; maxfev = mf, seconds = -1)
    @test !i.converged && i.reason === :time         # (e)
    b = FP.identify_linear_part(
        r; pairs = 2, rates = off, real_rates = ComplexF64[-1.5 / h], sensor_weights = S)    # (f) beyond 1/h, no design rejected: kept
    @test isempty(b.left_out) && length(b.ρ) == 1
    @test FP._foldrate(complex(0.2, 1.1π / h), h) ≈ complex(-0.2, 0.9π / h)
end
