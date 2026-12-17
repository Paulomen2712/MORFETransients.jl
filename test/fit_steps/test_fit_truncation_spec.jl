# test_fit_truncation_spec.jl — Chapter 7's identification, the truncation specification (D4): the candidates a specification
# generates (counted), the joint readout solve, the nested walk on validation records, one cap at a time, the stability bound by
# reflection. Brought back from test/set_aside/fitting_fitted_parametrisation.jl on 13 December 2026 (its other testset needs stored
# records and stays there). Run by test/fit_steps/runtests.jl (key `t`), which defines `FP`.
isdefined(@__MODULE__, :FP) || @eval const FP = MORFETransients.Identification

# D4: candidates from a truncation specification, solved together, nested specifications on validation.
# A model without masters (the swimmer's kind: two loads, the reading a sum of words): the generated words are counted, a reading
# made of three generated blocks (two nests in both orders, one with the rate 0) is recovered by the joint readout solve, and the
# nested walk ends with the specification of degree 2 kept.
@testset "fitted word parametrisation: truncation specification (D4)" begin
    h = 0.05
    n = 300
    L = 2
    m0 = FP.IdentifiedModel(h, ComplexF64[], zeros(ComplexF64, 0, L),
        zeros(ComplexF64, 1, 0), zeros(ComplexF64, 0, 0),
        ComplexF64[], zeros(ComplexF64, 1, 0, L), FP.IdentificationBlock[],
        Vector{ComplexF64}[], FP.WordSpec[], 1, 4, :midpoint)
    spec = FP.TruncationSpec(rates = [-1.0], ladder = [1, 2], search = :degree)
    words, blocks, degrees = FP.spec_candidates(m0, spec)
    @test length(words) == 4 + 16 + 10                   # one-letter (2 letters × 2 rates), nests (4 × 2 × 2), products (4·5/2)
    @test count(==(1), degrees) == 4 && count(==(2), degrees) == 26
    nest(a, l, μ) = findfirst(
        w -> w.kind === :nest && w.a == a && w.letter == l &&
             w.μ == μ, words)
    one_(l, μ) = findfirst(w -> w.kind === :one && w.letter == l && w.μ == μ, words)
    truth = [(nest(one_(1, -1.0), 2, 0.0), 0.7),
        (nest(one_(2, -1.0), 1, 0.0), -0.7), (one_(1, -1.0), 0.2)]
    mt = FP.Identification._with(
        m0; words, blocks = [FP.IdentificationBlock(:W, 0, Int[], w, 0) for (w, _) in truth],
        coef = [ComplexF64[c / 2] for (_, c) in truth])
    rng(k) = (s = sin.(0.37k .* (1:n)) .+ cos.(0.11k^2 .* (1:n));
        vcat(fill(h, 1, n), 0.1 .* s', 0.1 .* circshift(s, 7)'))
    recs = [(; t = collect(0:n) .* h, Y = FP.simulate(mt, rng(k)), path = rng(k))
            for k in 1:6]
    m2 = FP.Identification._with(
        m0; words, blocks = [FP.IdentificationBlock(:W, 0, Int[], w, 0) for (w, _) in truth],
        coef = [ComplexF64[0] for _ in truth])
    ms = FP.Identification._solve_readout(m2, 1:3, recs[1:4])
    @test isapprox(real.(reduce(vcat, ms.coef)), [c / 2 for (_, c) in truth]; rtol = 1e-8)
    cur, levels = FP.Identification._nested_spec(
        m0, spec, recs[1:4], recs[5:6], FP.sensor_weights(recs[1:4]))
    # degree 1 alone may be rejected on two validation records (the scatter of two gains); degree 2 holds the reading and is kept
    @test length(levels) == 2 && levels[2].keep
    @test FP.simulation_loss(cur, recs[5:6]) < 1e-12
    # a reading with no degree-1 part (the two nests only) and a ladder whose first level is empty (gain 0: always rejected): a
    # rejected level does not end the walk, degree 2 is still reached and recovers the reading
    mt2 = FP.Identification._with(
        m0; words, blocks = [FP.IdentificationBlock(:W, 0, Int[], w, 0) for (w, _) in truth[1:2]],
        coef = [ComplexF64[c / 2] for (_, c) in truth[1:2]])
    recs2 = [(; t = r.t, Y = FP.simulate(mt2, r.path), path = r.path) for r in recs]
    cur2, levels2 = FP.Identification._nested_spec(
        m0, FP.TruncationSpec(rates = [-1.0], ladder = [0, 1, 2], search = :degree),
        recs2[1:4], recs2[5:6], FP.sensor_weights(recs2[1:4]))
    @test length(levels2) == 3 && !levels2[1].keep && levels2[3].keep
    @test FP.simulation_loss(cur2, recs2[5:6]) < 1e-12
    # I1: one cap at a time. The reading holds both letters once (no block of one letter alone): no single raise from the linear
    # model is kept, the look-ahead reaches the caps (1, 1); a step above the memory limit
    # is skipped and the search ends with the linear model.
    sp(; kw...) = FP.TruncationSpec(; rates = [-1.0], kw...)
    S2 = FP.sensor_weights(recs2[1:4])
    c3, l3 = FP.Identification._nested_spec(m0, sp(), recs2[1:4], recs2[5:6], S2)
    @test all(l -> sum(l.caps) == l.round, l3) && any(l -> l.taken, l3)
    @test FP.simulation_loss(c3, recs2[5:6]; sensor_weights = S2) < 1e-10
    c5, l5 = FP.Identification._nested_spec(
        m0, sp(; memory_limit = 1.0), recs2[1:4], recs2[5:6], S2)
    @test c5 === m0 && all(l -> startswith(l.note, "skipped"), l5)
    # the stability bound by reflection: a start with one rate on the bound (−1e-12) reaches the truth with :reflect
    λt = complex(-0.05, 1.3)
    rr = [(; t = r.t,
              path = r.path,
              Y = FP.simulate(FP.Identification._with(m0; μ = [λt], A = fill(0.3 + 0.2im, 1, 1, L)), r.path))
          for r in recs]
    f(b) = FP.identify_linear_part(
        rr; pairs = 1, rates = [λt + 0.02im], real_rates = [-1e-12], bound = b)
    @test f(:reflect).loss < 1e-12 && all(x -> real(x) <= 0, f(:reflect).ρ)
    @test_throws ArgumentError f(:other)
end
