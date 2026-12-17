module TwoMassesLetters

# Two statements of Chapter 4 on the two masses (examples/two_masses), with the words of this library:
#   (e) Section 4.5.1, Summing the time letters into convolutions: the convolution of one letter, Z(t) = ∫₀ᵗ e^{μ(t−s)} dX₁(s), which
#       the package's reduced model carries as a filter beside the masters, equals the series Σₙ μⁿ J_(1,0ⁿ)(t) in time letters while
#       |μ| t is small; checked on every one-letter convolution of the force's build under a held force, against the iterated
#       integrals of this library; and the series cut at a few terms fails over several master periods, as the section says;
#   (f) Section 4.2.2, Example "Two shuffle products": J_(0) J_(l) = J_(0,l) + J_(l,0), J_(l)² = 2 J_(l,l), J_(l)³ = 6 J_(l,l,l), and
#       for the two loads J_(1) J_(2) = J_(1,2) + J_(2,1), on the two pulses of the walkthrough.

using LinearAlgebra, SparseArrays, Printf, Test
using MORFE
using MORFETransients
using MORFETransientsWords
const WD = MORFETransientsWords.Words
const RP = MORFETransients.OnlineIntegration

const kg, kc, cg, cc, κ = 1.0, 1.0, 0.02, 0.04, 1.0
const ops = SparseModelOperators(sparse(1.0I, 2, 2), sparse([cg + cc -cc; -cc cg + cc]), sparse([kg + kc -kc; -kc kg + kc]);
    force2 = (u, v) -> zeros(ComplexF64, 2), force3 = (u, v, w) -> ComplexF64[κ * u[1] * v[1] * w[1], 0],
    load = [Load([1.0, 0.0]), Load([0.0, 0.0]; G1 = sparse([-kg 0.0; 0.0 0.0]))], sensors = Matrix(1.0I, 2, 2))
const master = spectral_pair(ops, [1.0, 1.0] ./ sqrt(2))
const slave = spectral_pair(ops, [1.0, -1.0] ./ sqrt(2))
const pc = parametrise(ops, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)
const h = 0.01

# the one-letter convolutions of the force (letter 1) and their values along a run of the reduced model under the force f0 held from 0
const atoms = [a for a in eachindex(pc.rates) if pc.atom_letters[a] == 1 && abs(pc.drive[1][1, a]) > 0]
single(a) = only(i for i in 2:length(pc.mono_parent) if pc.mono_parent[i] == 1 && pc.mono_atom[i] == a)
function convolutions(f0, n)
    X = zeros(2n + 1, 2)
    X[:, 1] .= f0
    P = Vector{Vector{ComplexF64}}()
    RP._pc_run!(zeros(2, n + 1), zeros(ComplexF64, 2, n + 1), pc, RP.ProductIntegrationCache(pc), h, X, nothing, nothing;
        onstep = (k, z, p) -> push!(P, copy(p)))
    return [P[n + 1][single(a)] / pc.drive[1][1, a] for a in atoms]                 # Z_a(n h), the drive divided out
end
# J_(1,0ⁿ)(n h) for n = 0 … L under the same held force, from this library's iterated integrals of the path (t, X₁)
function time_letter_integrals(f0, steps, L)
    words = vcat([WD.Word()], [WD.Word(fill(0, k)...) for k in 1:L], [WD.Word(1, fill(0, k)...) for k in 0:L])   # prefix-closed
    set = WordSet(words; noise_count = 1)
    inc = zeros(2, steps)
    inc[1, :] .= h
    inc[2, :] .= f0 * h
    S = window_signatures(inc, SignaturePlan(set); restart_steps = steps)
    return [real(S[WD.find_in_set(set, WD.Word(1, fill(0, k)...)), end]) for k in 0:L]
end
series(μ, J) = sum(μ^k * J[k + 1] for k in eachindex(J) .- 1)

@testset "(e) a convolution is its series in time letters while |μ| t is small (Section 4.5.1)" begin
    @test length(atoms) >= 2
    f0, L = 0.3, 8
    μmax = maximum(abs, pc.rates[atoms])
    n = floor(Int, 0.25 / μmax / h)                                                 # |μ| t ≤ 0.25: the ninth term is below 1e-12
    Z = convolutions(f0, n)
    J = time_letter_integrals(f0, n, L)
    @test J[1] ≈ f0 * n * h rtol = 1.0e-13                                          # J_(1) is the integral of the force
    worst = maximum(abs(Z[i] - series(pc.rates[a], J)) / abs(Z[i]) for (i, a) in enumerate(atoms))
    @info @sprintf("%d one-letter convolutions at t = %.2f (|μ| t ≤ %.2f): largest gap to the series of %d time letters %.1e",
        length(atoms), n * h, μmax * n * h, L, worst)
    @test worst < 1.0e-9
    # over four master periods the same series is far off: the time letters must outnumber |μ| t (Section 4.5)
    n4 = round(Int, 4 * 2π / imag(master.λ) / h)
    Z4 = convolutions(f0, n4)
    J4 = time_letter_integrals(f0, n4, L)
    far = maximum(abs(Z4[i] - series(pc.rates[a], J4)) / abs(Z4[i]) for (i, a) in enumerate(atoms))
    @info @sprintf("at four master periods the same series is off by %.2g of the convolution", far)
    @test far > 1.0
end

@testset "(f) the shuffle identities of Example 'Two shuffle products', on the two pulses (Section 4.2.2)" begin
    pulse1(t) = t < 2.0 ? 0.2 * sin(π * t / 2)^2 * (1 + cos(3.1t)) : 0.0
    pulse2(t) = 0.5 < t < 4.5 ? 0.4 * sin(π * (t - 0.5) / 4)^2 * (0.6 + cos(2.3t)) : 0.0
    n = round(Int, 3 * 2π / imag(master.λ) / h)
    inc = zeros(3, n)
    inc[1, :] .= h
    for k in 1:n, (r, p) in ((2, pulse1), (3, pulse2))                              # Simpson's rule on each step, as the walkthrough samples
        t = (k - 1) * h
        inc[r, k] = h / 6 * (p(t) + 4p(t + h / 2) + p(t + h))
    end
    words = WD.words_up_to_level(2, 3)
    S = window_signatures(inc, SignaturePlan(words); restart_steps = n)
    J(w...) = real(S[WD.find_in_set(words, WD.Word(w...)), end])
    @test abs(J(1)) > 0.05 && abs(J(2)) > 0.05                                      # both loads act (J_(1) ≈ 0.098, J_(2) ≈ 0.5)
    for l in (1, 2)
        @test J(0) * J(l) ≈ J(0, l) + J(l, 0) rtol = 1.0e-12
        @test J(l)^2 ≈ 2 * J(l, l) rtol = 1.0e-12
        @test J(l)^3 ≈ 6 * J(l, l, l) rtol = 1.0e-12
    end
    @test J(1) * J(2) ≈ J(1, 2) + J(2, 1) rtol = 1.0e-12
    @test abs(J(1, 2) - J(2, 1)) > 1.0e-3 * abs(J(1) * J(2))                       # the two orders differ: the identity is not trivial
end

end # module
