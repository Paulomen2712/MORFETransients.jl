# # A linear equation driven by two paths (Lyons 2014)
#
#     julia --project=test lib/MORFETransientsWords/examples/lyons.jl
#
# T. Lyons, "Rough paths, signatures and the modelling of functions on streams" (arXiv:1405.4537), Section 4.2, writes the solution
# of a linear equation driven by a path γ,
#
#     dy = A y dγ      as      y_T = Σₙ Aⁿ Sⁿ y₀          (equation (1), page 8),
#
# where Sⁿ holds the iterated integrals of γ with n letters; together they are the signature of the path (Definition 4.5). With
# two paths X₁, X₂ this reads
#
#     dy = A₁ y dX₁ + A₂ y dX₂ ,     y_T = Σ over the words (i₁ … iₙ) of A_{iₙ} ⋯ A_{i₁} J₍ᵢ₁…ᵢₙ₎ y₀ .
#
# In the words of the thesis: two load letters, both multiplying the state, and no time letter. The paper gives no matrices; the
# two below are this script's choice, the simplest pair for which the order matters (A₁A₂ ≠ A₂A₁).
using MORFETransientsWords, LinearAlgebra, Printf, Random
gate(name, ok) = println("GATE ", name, ": ", ok ? "PASS" : "FAIL")
const A₁ = [0.0 1.0; 0.0 0.0];
const A₂ = [0.0 0.0; 1.0 0.0];
const y₀ = [1.0, 0.5]
println("A₁A₂ − A₂A₁ = ", A₁ * A₂ - A₂ * A₁)

# ## The series
#
# All words in the letters 1 and 2 up to ten letters, and for each word the product of its matrices: a word's product is its
# last letter's matrix times the product of the word without it.
const LETTERS = 10
words = words_up_to_level(2, LETTERS; include_dt = false);
plan = SignaturePlan(words)
products = Vector{Vector{Float64}}(undef, length(words.words))
for (i, w) in enumerate(words.words)
    products[i] = isempty(w) ? y₀ :
                  (last_letter(w) == 1 ? A₁ : A₂) * products[words.prefix_ids[i]]
end
# X: three rows (time, X₁, X₂), one column per sample; the path is straight between samples. Entry n + 1: the sum up to n letters.
function series(X)
    J = iterated_stratonovich_integrals(X, plan)
    return [sum(J[i] .* products[i] for (i, w) in enumerate(words.words) if level(w) <= n)
            for n in 0:LETTERS],
    J
end
# the direct integration: on each straight piece the equation has constant coefficients and its solution is a matrix exponential
function direct(X)
    y = copy(y₀)
    for k in 2:size(X, 2)
        y = exp(A₁ .* (X[2, k] - X[2, k - 1]) .+ A₂ .* (X[3, k] - X[3, k - 1])) * y
    end
    return y
end
word(J, w) = J[findfirst(==(Word(w)), words.words)]
relative(sums, y) = [norm(s .- y) / norm(y) for s in sums]
function show_errors(name, e)
    println("  ", rpad(name, 26), join([@sprintf("%8.1e", x) for x in e], " "))
end

# ## Smooth paths first: a circle, run both ways
#
# The point (X₁, X₂) goes once around a circle of radius 1/2 and back to its start. Every word with one letter is zero, for both
# directions. The words with two letters are not: (12) − (21) is twice the area enclosed, with the sign of the direction (the Lévy
# area). The series with one letter cannot tell the two paths apart, with two letters it can.
n = 4000;
t = range(0, 1; length = n + 1);
r = 0.5
circle(sign) = vcat(t', (r .* (cos.(2π .* t) .- 1))', (sign * r .* sin.(2π .* t))')
println("\nrelative error against the direct integration, after 0, 1, 2, … letters")
results = map((("circle, anticlockwise", 1), ("circle, clockwise", -1))) do (name, sign)
    X = circle(sign)
    sums, J = series(X)
    y = direct(X)
    e = relative(sums, y)
    show_errors(name, e)
    (; y, sums, e, area = (word(J, (1, 2)) - word(J, (2, 1))) / 2,
        one = max(abs(word(J, (1,))), abs(word(J, (2,)))))
end
for (name, q) in zip(("anticlockwise", "clockwise"), results)
    println("  ", rpad(name, 15), "one-letter words ", @sprintf("%.0e", q.one),
        ", area ", round(q.area; digits = 5), " (π/4 = ",
        round(π / 4; digits = 5), "), end point ", round.(q.y; digits = 5))
end
gate("one letter does not tell the two directions apart",
    norm(results[1].sums[2] .- results[2].sums[2]) < 1e-12)
gate("two letters do: the area has the direction's sign",
    abs(results[1].area - π / 4) < 1e-5 && abs(results[2].area + π / 4) < 1e-5)

# Lemma 5.1 (page 9) bounds what is left out after n letters by Σ_{k>n} (‖A‖ L)ᵏ/k! |y₀|, with L the length of the path; here ‖A‖ = 1
# and L = π.
bound(n) = sum(π^k / factorial(big(k)) for k in (n + 1):60) * norm(y₀)
left_out = [norm(s .- results[1].y) for s in results[1].sums]
gate("the error is below the paper's bound at every number of letters",
    all(left_out[n + 1] <= bound(n) for n in 0:LETTERS))

# ## Then two independent Brownian paths
#
# The same sum, with the integrals in the sense of Stratonovich, which is what a path drawn straight between its samples gives.
B = cumsum(hcat(zeros(2), sqrt(1 / n) .* randn(Xoshiro(2014), 2, n)); dims = 2);
XB = vcat(t', B)
sums, J = series(XB);
y = direct(XB);
e = relative(sums, y);
show_errors("Brownian", e)
println("  Lévy area of this path ", round((word(J, (1, 2)) - word(J, (2, 1))) / 2; digits = 4))
# the same path with the area's sign changed: the one-letter words and (12) + (21) stay, the end point of the sum does not
swapped = y₀ .+ sum(word(J, (i,)) .* ((A₁, A₂)[i] * y₀) for i in 1:2) .+
          sum(word(J, (j, i)) .* ((A₁, A₂)[j] * (A₁, A₂)[i] * y₀) for i in 1:2, j in 1:2)
println("  sum to two letters ", round.(sums[3]; digits = 4),
    "; with the order of the two letters exchanged ",
    round.(swapped; digits = 4), "; direct ", round.(y; digits = 4))
gate("Brownian: from two letters on, the error falls with every second letter",
    all(e[n + 2] < e[n] for n in 3:(LETTERS - 1)))
gate("Brownian: ten letters reach 1e-5", e[end] < 1e-5)
