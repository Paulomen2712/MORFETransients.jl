# test_fit_4_resonant.jl — Chapter 7, step 4 (the resonant terms). Guards the fitted resonant coefficient G of a master (step 4 of
# Section 7.3, Identification workflow: ż = λz + G|z|²z) and its reading `backbone` (the backbone of step 4): on the single cubic oscillator
#     ẍ + 2ζω ẋ + ω² x + κ x³ = f(t),   ω = 1, ζ = 0.01, κ = 1,
# rung down from hits (`sampling = :hit`), the identified backbone must be the oscillator's, ω(a) ≈ ω_d + 3κa²/(8ω) at reading
# amplitude a. Units: the gauge Φ[1, 1] = 1/√2 reads y = √2 Re z, so a reading x = a cos(ωt) is |z| = a/√2; `backbone` takes
# r with |z|² = r²/4, i.e. r = √2 a (as the stored scripts call it, mesh.jl: `backbone(m, j, sqrt(2) .* a)`), and
# ω(r) = Im λ + Im G r²/4 = Im λ + Im G a²/2, so Im G → 3κ/(4ω).
# Tolerance 10 % on the shift at a ≤ 0.2: the order-3 backbone's next term is −(15/256)ε² against (3/8)ε (ε = κa²/ω² ≤ 0.04 here,
# a 0.6 % relative change of the shift); the model without readout blocks (`candidates = :none`) misses the third harmonic, of
# relative size κa²/(32ω²) ≤ 0.2 %. Both the adopted fit (resonant terms in the joint refinement only, `resonant_stage = false`)
# and the separate stage of before (`resonant_stage = true`, G fitted with the linear part fixed) are checked.
@testset "Step 4 (resonant terms): the backbone of a cubic oscillator" begin
    ω, ζ, κ = 1.0, 0.01, 1.0
    h = 0.1
    n = 1000
    rec(v) = fs_duffing_record([(0, v)], h, n; ω, ζ, κ)
    low = [rec(0.02)]
    high = [rec(0.15), rec(0.25)]
    a = [0.05, 0.1, 0.15, 0.2]
    theory = 3κ .* a .^ 2 ./ (8ω)
    ωd = ω * sqrt(1 - ζ^2)
    for rs in (false, true)
        fit = FP.identify(vcat(low, high); low, high, pairs = 1,
            real_words = 0, sampling = :hit, candidates = :none,
            resonant_stage = rs)
        # the split test keeps the one pair: its shift over the record, T_rec ΔIm λ ≈ 100 × 0.01, is above tol 0.5
        @test length(fit.model.λ) == 1 && fit.split[1].master
        m = rs ? fit.resonant : fit.final
        bb = FP.backbone(m, 1, sqrt(2) .* a)
        shift = bb.ω .- imag(m.λ[1])
        @test all(abs.(shift .- theory) .<= 0.1 .* theory)
        @info "step 4 (resonant_stage = $rs): shift/theory, G, split phase" shift ./ theory m.G[1, 1] fit.split[1].phase
        @test abs(imag(m.λ[1]) - ωd) <= 1e-3 * ω                      # the small-amplitude limit: the damped frequency
        @test isapprox(imag(m.G[1, 1]), 3κ / (4ω); rtol = 0.1)
        # the damping read by the backbone stays the oscillator's ζ: the cubic stiffness adds no damping at order 3 (Re G ≈ 0)
        @test all(abs.(bb.ζ .* bb.ω .- ζ * ω) .<= 0.2 * ζ * ω)
    end
end
