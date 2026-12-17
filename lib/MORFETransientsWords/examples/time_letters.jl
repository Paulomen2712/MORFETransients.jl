# # Why the time letters have to be summed
#
#     julia --project=test lib/MORFETransientsWords/examples/time_letters.jl
#
# This package writes the response as a series of iterated integrals of the loads. A word is a list of letters: a load letter
# (1, 2, ...) for an integral against a load, the time letter 0 for an integral against time. The series is easy to write down and
# to check. It cannot be used on a structure. This script shows why, first on the tower and then on the two masses.
#
# ## 1. On the tower
#
# Under a load, a slave of eigenvalue λ answers with the convolution of the load and exp(λt). Expanded in time letters, that is the
# series of an exponential: the term with k time letters is of size (|λ|t)^k/k!. The terms grow until k = |λ|t, where they are
# of size exp(|λ|t), and only then do they fall; about e|λ|t letters are needed. The finite element model itself sets |λ|: its
# fastest mode. `examples/common/time_letter_count.jl` finds it on the assembled matrices (40 s on the tower):
#
#     julia --project=examples examples/common/time_letter_count.jl example=tower out=<folder>
#
# and this script reads the file it writes, given as `tower=<file>`; without it, the numbers below are those of that file.
using MORFETransientsWords, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "..", "..", "examples", "common", "NumpyRandom.jl"));
using .NumpyRandom
gate(name, ok) = println("GATE ", name, ": ", ok ? "PASS" : "FAIL")

tower = Dict("omega_max" => 77299.26946917066, "master_period" => 4.473214768058433)        # per ms, ms
for a in ARGS
    startswith(a, "tower=") || continue
    rows = split.(readlines(split(a, "="; limit = 2)[2]), ",")
    for name in keys(tower)
        tower[name] = parse(Float64, rows[2][findfirst(==(name), rows[1])])
    end
end
ρ = tower["omega_max"] * tower["master_period"]
println("tower: fastest mode ", round(tower["omega_max"]; sigdigits = 6),
    " rad/ms, one period of the first master ",
    round(tower["master_period"]; sigdigits = 5), " ms")
@printf("  |λ|T = %.3g: about %.2g time letters, and the largest term is of size 10^%.0f\n",
    ρ, ℯ * ρ, ρ / log(10) - log10(2π * ρ) / 2)
println("  a computer carries sixteen digits: the sum of such terms has none left")

# ## 2. On the two masses
#
# The smallest example of the thesis: two unit masses, ground and coupling springs 1, dampers 0.02 and 0.04, a force u(t) on
# mass 1. The slave is the out-of-phase pair, of eigenvalue ν. Its linear response to the force is the real part of θ Z(t), with
#
#     Z(t) = ∫₀ᵗ exp(ν(t − s)) u(s) ds  =  Σₖ νᵏ J₍₁,₀,…,₀₎(t)      (k time letters after the load letter 1).
#
# The load is the thesis's: forty sines between the angular frequencies 0.3 and 2.5 with random phases.
ν = -0.05 + im * sqrt(3 - 0.05^2)
λ₁ = -0.01 + im * sqrt(1 - 0.01^2);
T₁ = 2π / imag(λ₁)
θ = (1 / sqrt(2)) / (ν - conj(ν))                                          # the slave's share of a force on mass 1
g = numpy_rng(1);
ω = [0.3 + 2.2 * numpy_random(g) for _ in 1:40];
φ = [2π * numpy_random(g) for _ in 1:40]
U(t) = sum((cos.(φ) .- cos.(ω .* t .+ φ)) ./ ω) / sqrt(20)                  # the integral of the force from 0 to t

# The words are (), (0), (0,0), … and (1), (1,0), (1,0,0), …: every prefix and every ending of a word in the set is in the set,
# which the product rule of adjoining intervals needs.
const KMAX = 130
words = WordSet(
    vcat([Word(ntuple(_ -> 0, k)) for k in 0:KMAX], [Word((1, ntuple(_ -> 0, k)...))
                                                     for k in 0:KMAX]);
    noise_count = 1)
plan = SignaturePlan(words)
column = [findfirst(==(Word((1, ntuple(_ -> 0, k)...))), words.words) for k in 0:KMAX]      # where the word (1, 0, …, 0) sits

# `window_signatures` takes the increments of time and of the load over each step and returns every iterated integral at every step.
# The convolution is computed on the same increments, exactly for a load that is constant over a step.
function partial_sums(T)
    n = round(Int, 6400 * T / T₁)
    h = T / n
    du = diff([U(k * h) for k in 0:n])
    J = window_signatures(vcat(fill(h, 1, n), du'), plan; restart_steps = n)
    Z = zeros(ComplexF64, n + 1)
    grow = exp(ν * h)
    hold = (grow - 1) / (ν * h)
    for k in 1:n
        Z[k + 1] = grow * Z[k] + hold * du[k]
    end
    S = zeros(ComplexF64, n + 1)
    errors = Float64[]
    for k in 0:KMAX
        S .+= ν^k .* view(J, column[k + 1], :)
        push!(errors, norm(real.(θ .* (S .- Z))) / norm(real.(θ .* Z)))
    end
    return errors
end

println("\ntwo masses: relative error of the sum after N time letters")
println("  window   |ν|T    N = 4     8        16       32       64       130      largest")
E = Dict()
for (name, T) in (("T₁/8", T₁ / 8), ("T₁", T₁), ("4 T₁", 4T₁))
    E[name] = partial_sums(T)
    println("  ", rpad(name, 6), @sprintf("%6.1f  ", abs(ν) * T),
        join([@sprintf("%8.1e", E[name][N + 1]) for N in (4, 8, 16, 32, 64, 130)], " "),
        @sprintf(" %9.3g", maximum(E[name])))
end
gate("an eighth of a period: round-off by 16 time letters", E["T₁/8"][17] < 1e-13)
gate("one period: the partial sums are off by up to 780 before they converge",
    round(maximum(E["T₁"]); sigdigits = 2) == 780)
gate("four periods: no number of time letters gives a correct digit", minimum(E["4 T₁"]) >
                                                                      0.1)

# The sum exists in closed form: it is the convolution. The thesis therefore sums every run of time letters before anything is
# computed; that is the formulation of the main package, `MORFETransients`, in which no time letter is left.
