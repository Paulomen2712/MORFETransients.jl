# The statements of Chapter 4 that the thesis shows on the two masses (examples/two_masses), checked on the package's build:
#   (a) Section 4.5.2, Example 4.7 "The slave's response to an impact on the two masses": the homogeneous pair of the slave behind
#       the force on mass 1 has the rate λ₂, and its coefficient times its drive is y₂ g₂,₁ with g₂,₁ = ψ₂ᴴe₁ = −0.2042 i (its modal coordinate);
#   (b) the same example: just after an impact the masters' part of the velocity, (0.50, 0.50) Δ, and the convolutions' part,
#       (0.5, −0.5) Δ, add up to the full model's jump (1, 0) Δ, read from the build's stored coefficients;
#   (c) Section 4.6, eq. (4.26) and Example 4.10 "Bounded and growing convolutions on the two masses": the ratio is five, so every
#       convolution decays up to joint order five and not at six; without the coupling damper joint order three gives T_μ = 100 ≈ 16 T_m;
#   (d) Section 4.1.3, Example 4.2 "Two load histories with the same master state": on the linear model the words follow the full
#       model for all time, and the load projected (the same build without its convolutions) follows the master's mode alone.
# The two remaining statements of the list, the convolution against its series in time letters and the shuffle identity, need the
# plain-words library: lib/MORFETransientsWords/test/Words/test_two_masses_letters.jl.
module ThesisTwoMassesCh4

using Test, LinearAlgebra, SparseArrays, Printf
using MORFETransients

const kg, kc, cg, κ = 1.0, 1.0, 0.02, 1.0
const K = [kg + kc -kc; -kc kg + kc]
const G1 = [-kg 0.0; 0.0 0.0]
damping(cc) = [cg + cc -cc; -cc cg + cc]
function operators(; cc = 0.04, cubic = true)
    f3 = cubic ? ((u, v, w) -> ComplexF64[κ * u[1] * v[1] * w[1], 0]) : ((u, v, w) -> zeros(ComplexF64, 2))
    SparseModelOperators(sparse(1.0I, 2, 2), sparse(damping(cc)), sparse(K);
        force2 = (u, v) -> zeros(ComplexF64, 2), force3 = f3,
        load = [Load([1.0, 0.0]), Load([0.0, 0.0]; G1 = sparse(G1))], sensors = Matrix(1.0I, 2, 2))
end
pairs_of(ops) = (spectral_pair(ops, [1.0, 1.0] ./ sqrt(2)), spectral_pair(ops, [1.0, -1.0] ./ sqrt(2)))
modal_load(p) = p.φ[1] / (2im * imag(p.λ))                            # ψᴴe₁, ψᴴ = yᵀ/(2i Im λ) (M = I)
const ops = operators()
const master, slave = pairs_of(ops)
const pc = parametrise(ops, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2, fields = true)

zindex(p, γ) = only(g for g in axes(p.exponents, 1) if Tuple(p.exponents[g, :]) == γ)
single(p, a) = only(i for i in 2:length(p.mono_parent) if p.mono_parent[i] == 1 && p.mono_atom[i] == a)
column(p, P, g) = only(c for (c, pg) in enumerate(p.fields.cols) if pg == (P, g))
# the one-letter atoms of the force (letter 1) at the constant master monomial: the slave's homogeneous pairs (1, λ₂), (1, λ̄₂)
force_atoms(p) = [a for a in eachindex(p.rates)
                  if p.atom_element[a][2:end] == (0, 0) && p.atom_letters[a] == 1 && abs(p.drive[1][1, a]) > 0]

@testset "(a) the slave's homogeneous pair: rate λ₂, amplitude ψ₂ᴴe₁ (Section 4.5.2)" begin
    g21 = modal_load(slave)
    @test round(imag(g21); digits = 4) == -0.2042 && abs(real(g21)) < 1.0e-15
    atoms = force_atoms(pc)
    @test length(atoms) == 2
    a = only(a for a in atoms if abs(pc.rates[a] - slave.λ) < 1.0e-12)            # the rate is λ₂ itself
    b = only(a for a in atoms if abs(pc.rates[a] - conj(slave.λ)) < 1.0e-12)       # and its mirror λ̄₂
    g0 = zindex(pc, (0, 0))
    for (k, factor) in ((1, 1.0), (2, slave.λ))                                    # displacement y₂ g₂,₁, velocity λ₂ y₂ g₂,₁
        Wd = pc.fields.W[k][:, column(pc, single(pc, a), g0)] .* pc.drive[1][1, a]
        @test maximum(abs, Wd .- factor .* slave.φ .* g21) < 1.0e-13
        Wb = pc.fields.W[k][:, column(pc, single(pc, b), g0)] .* pc.drive[1][1, b]
        @test maximum(abs, Wb .- conj.(Wd)) < 1.0e-13
    end
    # the modal coordinate of the coefficient, read with the slave's left mode: the load's projection on the slave
    Wd = pc.fields.W[1][:, column(pc, single(pc, a), g0)] .* pc.drive[1][1, a]
    @test abs(dot(slave.φ, Wd) / dot(slave.φ, slave.φ) - g21) < 1.0e-13
end

@testset "(b) the jump of an impact: masters plus convolutions are the full model's (Section 4.5.2)" begin
    Δ = 1.0
    z = pc.gM[:, 1] .* Δ                                                           # the masters jump by their share of the impulse
    vel(P, g) = pc.fields.W[2][:, column(pc, P, g)]
    dis(P, g) = pc.fields.W[1][:, column(pc, P, g)]
    masters_v = vel(1, zindex(pc, (1, 0))) .* z[1] .+ vel(1, zindex(pc, (0, 1))) .* z[2]
    masters_x = dis(1, zindex(pc, (1, 0))) .* z[1] .+ dis(1, zindex(pc, (0, 1))) .* z[2]
    conv_v = sum(vel(single(pc, a), zindex(pc, (0, 0))) .* pc.drive[1][1, a] .* Δ for a in force_atoms(pc))
    conv_x = sum(dis(single(pc, a), zindex(pc, (0, 0))) .* pc.drive[1][1, a] .* Δ for a in force_atoms(pc))
    @info @sprintf("the jump of the velocities: masters (%.2f, %.2f), convolutions (%.2f, %.2f)",
        real.(masters_v)..., real.(conv_v)...)
    @test maximum(abs, masters_v .- [0.5, 0.5]) < 1.0e-13                          # the thesis prints (0.50, 0.50)
    @test maximum(abs, conv_v .- [0.5, -0.5]) < 1.0e-13                            # and ½(1, −1)
    @test maximum(abs, masters_v .+ conv_v .- [1.0, 0.0]) < 1.0e-13                # together (1.00, 0.00), M⁻¹e₁ Δ
    @test maximum(abs, masters_x .+ conv_x) < 1.0e-13                              # the displacements do not jump
end

@testset "(c) the condition: ratio five, joint order five, T_μ = 100 (Section 4.6)" begin
    ratio = abs(real(slave.λ)) / abs(real(master.λ))
    @test ratio ≈ 5 atol = 1.0e-12
    largest(p) = maximum(real, p.rates)
    p5 = parametrise(ops, master, [slave]; master_order = 5, joint_order = 5, max_load_letters = 1)
    p6 = parametrise(ops, master, [slave]; master_order = 6, joint_order = 6, max_load_letters = 1)
    @test all(a -> real(p5.rates[a]) ≈ -0.05 + 0.01 * sum(p5.atom_element[a][2:end]), eachindex(p5.rates))
    @info @sprintf("largest real part of a rate: %.3g at joint order five, %.3g at six", largest(p5), largest(p6))
    @test largest(p5) < -0.009                                                     # every convolution decays (ratio 5 > 5 − 1)
    @test largest(p6) > -1.0e-12                                                   # at six one does not (ratio 5 is not > 6 − 1)
    # without the coupling damper both pairs decay at the same rate: Re μ = 0.01 (|γ| − 1), and joint order three gives T_μ = 100
    ops0 = operators(; cc = 0.0)
    m0, s0 = pairs_of(ops0)
    p0 = parametrise(ops0, m0, [s0]; master_order = 3, joint_order = 3, max_load_letters = 1)
    Tμ = 1 / largest(p0)
    Tm = 2π / imag(m0.λ)
    @info @sprintf("without the coupling damper: T_μ = %.6g, %.2f master periods", Tμ, Tμ / Tm)
    @test Tμ ≈ 100 rtol = 1.0e-10
    @test round(Int, Tμ / Tm) == 16
end

@testset "(d) the load projected is the model without its convolutions (Section 4.1.3)" begin
    lin = operators(; cubic = false)
    ml, sl = pairs_of(lin)
    pl = parametrise(lin, ml, [sl]; master_order = 3, joint_order = 3, max_load_letters = 2)
    T = typeof(pl)
    projected = T((f == :drive ? [spzeros(ComplexF64, size(D)...) for D in pl.drive] : getfield(pl, f)
                   for f in fieldnames(T))...)                                    # examples/common/ModelVariants.jl's load_projected
    h, N = 0.01, round(Int, 3 * 2π / imag(ml.λ) / 0.01)
    X = zeros(2N + 1, 2)
    hit = ImpactTrain([0], [1], [1.0])
    t = (0:N) .* h
    part(p) = reduce(hcat, [2 .* real.(p.φ .* modal_load(p) .* exp(p.λ * s)) for s in t])
    exact = part(ml) .+ part(sl)                                                  # the linear model under a unit impulse on mass 1
    words = integrate_product(pl, h, X, hit).obs
    alone = integrate_product(projected, h, X, hit).obs
    e_words = norm(words .- exact) / norm(exact)
    e_master = norm(alone .- part(ml)) / norm(part(ml))
    e_alone = norm(alone .- exact) / norm(exact)
    @info @sprintf("linear model, unit impulse: words %.1e from the full model; load projected %.1e from the master's mode, %.2f from the full model",
        e_words, e_master, e_alone)
    @test e_words < 1.0e-8                                                         # the slave is exact for all time
    @test e_master < 1.0e-8                                                        # the load projected follows the master alone
    @test e_alone > 0.1                                                            # and misses the slave
end

end # module
