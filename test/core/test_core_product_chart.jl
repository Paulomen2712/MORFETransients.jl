# The core suite's product-chart tests: test/Propagation/test_product_chart.jl without its comparisons with
# the retired modal kernel chart (those are in test/retired/test_product_chart_oracle.jl, run on request).
# The word chart in product form (`parametrise` + `integrate_product`) on the theory note's three-mass chain (item 1:
# unit masses and springs between walls, quadratic springs (0.4, −0.3, 0.5, 0.2), cubic (0.3, 0.5, 0.2, 0.4), modal damping
# 1, 2, 3 %, load (1, 0.5, 0)), written in its modal coordinates as a MORFE.jl model (modal_morfe_model.jl), master = the first pair, joint degree 3:
# * with every slave a kernel mode it is the package's modal kernel chart (`kernel_chart`) — the same chart, so the two
#   outputs agree to the schemes' discretisation difference, O(h³) (Gate 1a);
# * the atoms are elements (r ≥ 1) × kernel eigenvalues (Gate 1c on this model);
# * equal kernel sets per letter level are the default chart, bit for bit (Stage 4);
# * a hit is a jump: half-sine pulses of one impulse converge to the exact jump at first order in the width (Gate 5);
# * the two truncations (master-only order p, joint degree q of the word blocks), their default rules and the dry-run count;
# * the two-solve backbone formula against the letter-free chart's measured backbone;
# * two letters: the package's modal kernel chart with two loads; a zero second rate gives the one-letter chart; a hit on
#   letter 2 is that letter's jump.
module CoreProductChart

using Test
using LinearAlgebra
using MORFETransients
using MORFETransients: ProductOptions,
                       backbone_coefficients, joint_order_rule, master_order_rule,
                       range_indicator   # not exported

include(joinpath(@__DIR__, "..", "modal_morfe_model.jl"))

function pc_chain()
    n = 3
    k2 = [0.4, -0.3, 0.5, 0.2]
    k3 = [0.3, 0.5, 0.2, 0.4]
    zeta = [0.01, 0.02, 0.03]
    load = [1.0, 0.5, 0.0]
    E = zeros(n + 1, n)
    for s in 0:n
        s > 0 && (E[s + 1, s] -= 1.0)
        s < n && (E[s + 1, s + 1] += 1.0)
    end
    w2, Φ = eigen(Symmetric(E' * E))
    ω = sqrt.(w2)
    # spring s: force k d + k2 d² + k3 d³ on its elongation d = E[s, :]·x; modal tensors with the force on the left
    Q = zeros(n, n, n)
    T = zeros(n, n, n, n)
    for s in 1:(n + 1)
        e = Φ' * E[s, :]
        for i in 1:n, j in 1:n, k in 1:n
            Q[i, j, k] += k2[s] * e[i] * e[j] * e[k]
            for l in 1:n
                T[i, j, k, l] += k3[s] * e[i] * e[j] * e[k] * e[l]
            end
        end
    end
    model = (; omega = ω, damping = 2 .* zeta .* ω, quadratic = Q, cubic = T, forces = Φ' * load)
    return model, Φ[1, :], ω, Φ
end

unit(n, j) = (v = zeros(n); v[j] = 1.0; v)
relmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)

const PC_MODEL, PC_OBS, PC_OMEGA = pc_chain()
function pc_operators(forces)
    modal_morfe_operators(PC_MODEL.omega, PC_MODEL.damping; PC_MODEL.quadratic, PC_MODEL.cubic, forces, observable = PC_OBS)
end
const PC_OPS = pc_operators(PC_MODEL.forces)
const PC_MASTER = spectral_pair(PC_OPS, unit(3, 1))
const PC_KERNEL = [spectral_pair(PC_OPS, unit(3, 2)), spectral_pair(PC_OPS, unit(3, 3))]
const PC_T1 = 2pi / PC_OMEGA[1]
const PC_PHI = pc_chain()[4]

function gauss_samples(h, N; a = 0.3, t0 = 1.5, w = 0.4)
    [a * exp(-(((j - 1) * h / 2 - t0) / w)^2) / (w * sqrt(pi)) for j in 1:(2N + 1)]
end

@testset "Letter order 0 is the deterministic chart: the letter-free elements of every order" begin
    p0 = parametrise(PC_OPS, PC_MASTER, SpectralPair[]; joint_order = 3,
        master_order = 3, max_load_letters = 0)
    p2 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 2)
    @test p0.counts.atoms == 0 && size(p0.rows, 1) == 1
    @test p0.rows[1, :] ≈ p2.rows[1, :] rtol = 1.0e-12
    @test p0.obs[1, :] ≈ p2.obs[1, :] rtol = 1.0e-12
    h = PC_T1 / 400
    N = round(Int, 20.0 / h)
    @test integrate_product(p0, h, gauss_samples(h, N)).blowup == -1
end

@testset "Two truncations: master-only order p and joint degree q of the word blocks" begin
    pc = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 5, joint_order = 3, max_load_letters = 2)
    @test pc.truncation.master_order == 5 && pc.truncation.joint_degree == 3
    @test occursin("master-only order p = 5", sprint(show, MIME"text/plain"(), pc))
    # no load: the chart is deterministic MORFE of order p (the letter-free chart), from the same free start
    p0 = parametrise(PC_OPS, PC_MASTER, SpectralPair[]; master_order = 5,
        joint_order = 1, max_load_letters = 0)
    h = PC_T1 / 400
    N = round(Int, 20.0 / h)
    z0 = ComplexF64[0.2, 0.2]
    a = integrate_product(pc, h, zeros(2N + 1); z0)
    b = integrate_product(p0, h, zeros(2N + 1); z0)
    @test relmax(a.obs[1, :], b.obs[1, :]) <= 1.0e-12
    # p = q = 3 is the chart of every other test in this file; a larger p changes only the letter-free rows of order > 3
    p3 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    @test p3.counts.atoms == pc.counts.atoms
    # the dry run counts what the build does (an upper bound on products: every master row taken as present)
    c = product_parametrisation_count(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 2)
    @info "dry run vs build: atoms $(c.atoms) / $(p3.counts.atoms), f2 $(c.f2) / $(p3.counts.f2), f3 $(c.f3) / $(p3.counts.f3), " *
          "factorisations $(c.factorisations) / $(p3.counts.factorisations), top shifts $(c.top_shifts) / $(p3.counts.top_shifts)"
    @test c.atoms == p3.counts.atoms && c.f2 == p3.counts.f2 && c.f3 == p3.counts.f3 &&
          c.top_shifts == p3.counts.top_shifts
    # the default rules
    @test_throws ArgumentError parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, max_load_letters = 2)
    big = joint_order_rule(PC_OPS, PC_MASTER, PC_KERNEL; max_load_letters = 2,
        budget = 1.0e9, master_order = 3, cap = 5)
    small = joint_order_rule(PC_OPS, PC_MASTER, PC_KERNEL; max_load_letters = 2,
        budget = 0.0, master_order = 3, cap = 5)
    @test big.degree == 5 && small.degree == 3 && !small.fits && length(big.estimates) == 3
    mr = master_order_rule(PC_OPS, PC_MASTER; amplitude = 0.1, cap = 9)
    @info "chain, default master order at amplitude 0.1: $(mr.order) (converged $(mr.converged)); shifts $(mr.shifts)"
    @test mr.order in 5:2:9 && length(mr.shifts) == length(mr.orders)
    d = parametrise(PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, max_load_letters = 2,
        amplitude = 0.1, options = ProductOptions(order_cap = 9))
    @test d.truncation.master_order == mr.order &&
          occursin("default rule", d.truncation.master_rule)
    @test mr.converged && !d.truncation.outside_range
end

@testset "The order rule outside its range, and the range indicator" begin
    # not converged below the cap: the highest odd order whose last increment |s_p - s_{p-2}| (|s_3| at p = 3) still decreases
    fb = MORFETransients.StochasticParametrisationMethod._order_fallback
    @test fb([3, 5, 7, 9, 11], [-1.0, -0.6, -0.5, -0.45, -0.6]) == 9      # increments 1, 0.4, 0.1, 0.05, 0.15
    @test fb([3, 5], [-0.1, -0.5]) == 3                                  # rising at once
    @test fb([3, 5, 7], [-1.0, -0.2, 0.5]) == 7                          # 1, 0.8, 0.7: still decreasing at the cap
    # end to end: with cap 3 the rule cannot converge, so the chart is built at the fallback and flagged
    mr = master_order_rule(PC_OPS, PC_MASTER; amplitude = 0.1, cap = 3)
    @test !mr.converged && mr.order == 3
    pc = parametrise(PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, max_load_letters = 2,
        amplitude = 0.1, options = ProductOptions(order_cap = 3))
    @test pc.truncation.outside_range && pc.truncation.master_order == 3
    @test occursin("OUTSIDE RANGE", sprint(show, MIME"text/plain"(), pc))
    # the running range indicator: the same run as integrate_product, zero without two-letter atoms
    p2 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    p1 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 1)
    h = PC_T1 / 400
    N = round(Int, 40.0 / h)
    X = gauss_samples(h, N)
    r = range_indicator(p2, h, X)
    @test r.obs == integrate_product(p2, h, X).obs && r.blowup == -1
    @test all(x -> isfinite(x) && x >= 0, r.indicator) && maximum(r.indicator) > 0
    r1 = range_indicator(p1, h, X)
    @test all(iszero, r1.indicator) && r1.step === nothing &&
          r1.sensor_peak == maximum(abs, r1.obs[1, :])
    r2 = range_indicator(p2, h, 2 .* X)
    @test maximum(r2.indicator) > maximum(r.indicator)
    half = maximum(r.indicator) / 2
    rt = range_indicator(p2, h, X; threshold = half)
    @test rt.step !== nothing && rt.indicator[rt.step + 1] >= half &&
          (rt.step == 0 || rt.indicator[rt.step] < half)
    @test rt.time ≈ rt.step * h &&
          rt.sensor_peak == maximum(abs, rt.obs[1, 1:(rt.step + 1)])
    @info "range indicator on the chain, letters ≤ 2: largest $(maximum(r.indicator)) (×2 load: $(maximum(r2.indicator)))"
end

@testset "The backbone from two solves equals the letter-free chart's" begin
    bb = backbone_coefficients(PC_OPS, unit(3, 1), PC_OMEGA[1])
    @test bb.c_SC ≈ bb.c_G + 2bb.p0 && bb.c_M ≈ bb.c_G + 2(2bb.p0 + bb.p2) / 3
    a = 0.02
    q = a / abs(PC_OBS[1])                      # the master's modal amplitude at sensor amplitude a
    mr = master_order_rule(PC_OPS, PC_MASTER; amplitude = a, cap = 3)
    # the rule reads the shift over its first free turn, while q² decays by e^{-x}, x = -4π Re λ / Im λ: the formula at the
    # turn's mean q² is the comparison (the undecayed q² is 6 % off at ζ₁ = 0.01)
    x = -4pi * real(PC_MASTER.λ) / imag(PC_MASTER.λ)
    pred = bb.ω * bb.Γ_M * q^2 * (1 - exp(-x)) / x
    @info "chain backbone at modal amplitude $q: letter-free chart (order 3) $(mr.shifts[1]), two-solve formula at the turn's mean " *
          "amplitude $pred (decay factor $((1 - exp(-x)) / x); Γ_plain $(bb.Γ_plain), Γ_SC $(bb.Γ_SC), Γ_M $(bb.Γ_M))"
    @test abs(mr.shifts[1] / pred - 1) < 0.02
end

@testset "Two letters: a zero second rate, hits on letter 2, hits on both" begin
    F2 = hcat(PC_MODEL.forces[:, 1], PC_PHI' * [0.0, 0.3, 1.0])
    ops2 = pc_operators(F2)
    p1 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    pcq = parametrise(
        ops2, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    @test pcq.counts.atoms == p1.counts.atoms && length(pcq.drive) == 2       # one atom per element and mode, a drive per letter
    # with the second letter's rate zero the two-letter chart is the one-letter chart
    pc2 = parametrise(
        ops2, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    p12 = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; master_order = 3, joint_order = 3, max_load_letters = 2)
    h = PC_T1 / 400
    N = round(Int, 20.0 / h)
    X1 = gauss_samples(h, N)
    @test relmax(integrate_product(pc2, h, hcat(X1, zeros(length(X1)))).obs,
        integrate_product(p12, h, X1).obs) <= 1.0e-12
    # a hit on letter 2 is that letter's jump: pulses of one impulse on letter 2 converge to it at first order
    h = 0.025 / 16
    N = round(Int, 20.0 / h)
    k0 = round(Int, 1.5 / h)
    t0 = k0 * h
    I0 = 0.3
    J = integrate_product(pc2, h, zeros(2N + 1, 2), ImpactTrain([k0], [2], [I0])).obs[1, :]
    after = ((0:N) .* h) .>= t0 + 0.4
    d = map((0.4, 0.1)) do τ
        r = [(s = ((j - 1) * h / 2 - t0) / τ;
                 0.0 <= s <= 1.0 ? I0 * pi / (2τ) * sin(pi * s) : 0.0) for j in 1:(2N + 1)]
        y = integrate_product(pc2, h, hcat(zeros(2N + 1), r)).obs[1, :]
        maximum(abs, y[after] .- J[after]) / maximum(abs, J)
    end
    @info "letter 2: distance to its jump at widths 0.4, 0.1: $d (ratio $(d[1] / d[2]))"
    @test 3.5 <= d[1] / d[2] <= 4.5
    # hits at one step are one jump: split impulses on one letter are their sum; hits on both letters are the flow of the
    # summed field, the limit of one pulse shape on both letters at once
    Jsplit = integrate_product(pc2, h, zeros(2N + 1, 2), ImpactTrain([k0, k0], [2, 2], [
        0.1, 0.2])).obs[1, :]
    @test relmax(Jsplit, J) <= 1.0e-12
    I1 = 0.3
    I2 = 0.2
    J12 = integrate_product(pc2, h, zeros(2N + 1, 2), ImpactTrain([k0, k0], [1, 2], [I1, I2])).obs[1, :]
    d12 = map((0.4, 0.1)) do τ
        sh = [(s = ((j - 1) * h / 2 - t0) / τ;
                  0.0 <= s <= 1.0 ? pi / (2τ) * sin(pi * s) : 0.0) for j in 1:(2N + 1)]
        y = integrate_product(pc2, h, hcat(I1 .* sh, I2 .* sh)).obs[1, :]
        maximum(abs, y[after] .- J12[after]) / maximum(abs, J12)
    end
    @info "hits on both letters at one step: distance of one pulse shape on both at widths 0.4, 0.1: $d12 (ratio $(d12[1] / d12[2]))"
    @test 3.5 <= d12[1] / d12[2] <= 4.5
end

@testset "Kernel sets per letter level: equal sets are the default chart" begin
    h = PC_T1 / 400
    N = round(Int, 20.0 / h)
    X = gauss_samples(h, N)
    a = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 3)
    b = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 3,
        options = ProductOptions(kernel_levels = [[1, 2], [1, 2], [1, 2]]))
    c = parametrise(PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3,
        max_load_letters = 3, options = ProductOptions(kernel_levels = [[1, 2], [1], [1]]))
    ya = integrate_product(a, h, X).obs
    yb = integrate_product(b, h, X).obs
    @test ya == yb
    @test c.counts.atoms < a.counts.atoms
    @test all(j -> c.atom_mode[j] in (1, 2) || c.atom_letters[j] == 1, eachindex(c.atom_mode))
    @test_throws ArgumentError parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 2,
        options = ProductOptions(kernel_levels = [[1], [1, 2]]))
end

@testset "A hit is a jump: pulses converge at first order in the width" begin
    pc = parametrise(
        PC_OPS, PC_MASTER, PC_KERNEL; joint_order = 3, master_order = 3, max_load_letters = 2)
    I0 = 0.3
    h = 0.025 / 16
    N = round(Int, 30.0 / h)
    k0 = round(Int, 1.5 / h)
    t0 = k0 * h
    J = integrate_product(pc, h, zeros(2N + 1), ImpactTrain([k0], [1], [I0]))
    @test J.blowup == -1
    after = ((0:N) .* h) .>= t0 + 0.4
    d = map((0.4, 0.1, 0.025)) do τ
        X = [(s = ((j - 1) * h / 2 - t0) / τ;
                 0.0 <= s <= 1.0 ? I0 * pi / (2τ) * sin(pi * s) : 0.0) for j in 1:(2N + 1)]
        y = integrate_product(pc, h, X).obs[1, :]
        maximum(abs, y[after] .- J.obs[1, after]) / maximum(abs, J.obs[1, :])
    end
    @info "distance to the jump at widths 0.4, 0.1, 0.025: $d (ratios $(d[1] / d[2]), $(d[2] / d[3]))"
    @test 3.5 <= d[1] / d[2] <= 4.5
    @test 3.5 <= d[2] / d[3] <= 4.5
    # an empty train is the plain run
    X = gauss_samples(h, N)
    @test integrate_product(pc, h, X).obs ==
          integrate_product(pc, h, X, ImpactTrain(Int[], Int[], Float64[])).obs
end

end # module
