# # A slow and a fast variable under noise (Xu and Roberts 1996)
#
#     julia --project=test lib/MORFETransientsWords/examples/roberts.jl
#
# C. Xu and A. J. Roberts, "On the low-dimensional modelling of Stratonovich stochastic differential equations", Physica A 225
# (1996) 62-80, take as their example (page 64, equations (1) and (2))
#
#     dx = (α x − a x y) dt + Fx dW₁
#     dy = (−β y + b x²) dt + Fy dW₂        (Stratonovich)
#
# x is slow (α is small) and y decays at the rate β. They write y as a function of x and of the history of the noise, the
# stochastic centre manifold, and get an equation for x alone. In the words of the thesis x is the master, y the slave, W₁ and W₂
# are the load letters 1 and 2, and both loads are added to the equations.
#
# Here α = 0 (the bifurcation point, where the paper's expansion and the package's agree term by term) and a = b = β = 1.
using MORFETransientsWords, MORFE, LinearAlgebra, Printf, Random
const α, β, a, b = 0.0, 1.0, 1.0, 1.0
gate(name, ok) = println("GATE ", name, ": ", ok ? "PASS" : "FAIL")

# ## The model
#
# The size F of the two loads is carried as a third variable σ with dσ = 0 (`NOISE_SCALE_SYSTEM`), so that one build serves every
# size. The model is (−A) u + u̇ + quadratic terms = loads; a quadratic term is a function of two vectors.
A = ComplexF64[α 0; 0 -β]
quadratic = MultilinearMap((r, u, v) -> (r[1] -= a * u[1] * v[2]; r[2] += b * u[1] * v[1]),
    (2,); fully_asymmetric = true)
base = NthOrderModel((-A, Matrix{ComplexF64}(I, 2, 2)), (quadratic,), LOAD_SCALE_SYSTEM)
function load(direction)
    LoadContribution(base; nonlinear_terms = (load_scale_channel(ComplexF64.(direction)),))
end
model = StochasticFullOrderModel(base, (load([1, 0]), load([0, 1])))

# ## The build with at most n load letters
#
# A term is a monomial x^p σ^q times the iterated integral of a word. The words kept have at most n load letters and at most
# eight time letters (the window below is short, β T = 1, so eight are enough); the monomials have q ≤ n and p + q ≤ 7.
const TIME_LETTERS = 8
function word_list(n)
    list = [Int[]]
    all = [Int[]]
    for _ in 1:(n + TIME_LETTERS)
        list = [vcat(w, l) for w in list
                for l in 0:2
                if (l == 0 ? count(==(0), w) < TIME_LETTERS : count(!=(0), w) < n)]
        append!(all, list)
    end
    return WordSet([Word(Tuple(w)) for w in all]; noise_count = 2)
end
MI = MORFE.Multiindices
function build(n)
    monomials = MI.MultiindexSet([e
                                  for e in MI.all_multiindices_up_to(2, 7; min_degree = 1).exponents
                                  if e[2] <= n])
    graph = resonance_set_from_graph_style(
        monomials, ComplexF64[α], ComplexF64[0], ComplexF64[], 1e-10)      # x stays x
    mode = reshape(ComplexF64[1, 0], 2, 1)                                                                    # the master is x
    W, R = solve_cohomological_problem(
        model, monomials, ComplexF64[α], mode, copy(mode), graph; word_set = word_list(n))
    return (; W, R, monomials, n)
end
charts = [build(n) for n in 1:3]
for c in charts
    println("at most ", c.n, " load letters: ", length(word_set(c.W).words),
        " words, ", length(c.monomials.exponents), " monomials")
end

# ## The paper's equation beside the package's
#
# With Z₂ = e^{−βt} ⋆ dW₂ and Z₃ = e^{−βt} ⋆ dW₁ (the paper's Z⁽²⁾, equation (11), and Z⁽³⁾, equation (13)) the paper finds
#
#     y ≈ (b/β) x² + Fy Z₂ − (2b/β) x Fx Z₃                                         equations (10) to (13), page 66
#     dx ≈ Fx dW₁ + [α x − (ab/β) x³ − a Fy Z₂ x + (2ab/β) Fx Z₃ x²] dt             equation (18), page 67
#
# A convolution is a run of time letters: Z₂ = J₍₂₎ − β J₍₂,₀₎ + β² J₍₂,₀,₀₎ − …, so each term of the paper is read at its first word.
c = last(charts)
slot(p, q) = findfirst(e -> e[1] == p && e[2] == q, c.monomials.exponents)
place(w) = findfirst(==(Word(Tuple(w))), word_set(c.W).words)
y_coefficient(p, q, w) = real(coefficients(c.W)[2, 1, slot(p, q), place(w)])
x_coefficient(p, q, w) = real(coefficients(c.R)[1, slot(p, q), place(w)])
table = [("y:  x²", y_coefficient(2, 0, ()), b / β),
    ("y:  Fy Z₂, word (2)", y_coefficient(0, 1, (2,)), 1.0),
    ("y:  Fy Z₂, word (2,0)", y_coefficient(0, 1, (2, 0)), -β),
    ("y:  Fy Z₂, word (2,0,0)", y_coefficient(0, 1, (2, 0, 0)), β^2), (
        "y:  x Fx Z₃, word (1)", y_coefficient(1, 1, (1,)), -2b / β),
    ("dx: Fx dW₁", x_coefficient(0, 1, (1,)), 1.0), (
        "dx: x³ dt", x_coefficient(3, 0, (0,)), -a * b / β),
    ("dx: x Fy Z₂ dt, word (2,0)", x_coefficient(1, 1, (2, 0)), -a), (
        "dx: x² Fx Z₃ dt, word (1,0)", x_coefficient(2, 1, (1, 0)), 2a * b / β)]
println("\ncoefficient                     paper     package")
for (name, package, paper) in table
    println("  ", rpad(name, 28), @sprintf("%8.4f  %10.6f", paper, package))
end
gate("the package's coefficients are the paper's", all(abs(p - q) < 1e-12
for (_, p, q) in table))

# ## Against a direct simulation on the same Brownian path
#
# One path over T = 1, 2000 steps, straight between its samples. The direct simulation integrates (1) and (2) by the Runge-Kutta rule
# with four stages per step along that path, which is the Stratonovich solution in the limit. The reduced model integrates x
# alone and reads y from the chart. Both start on the manifold at x = 0.1.
const T, N = 1.0, 2000
const h = T / N
dW = sqrt(h) .* randn(Xoshiro(1996), 2, N)
function direct(F)
    u = [0.1, real(sum(coefficients(c.W)[2, 1, slot(p, 0), 1] * 0.1^p for p in 1:7))]
    path = zeros(2, N + 1)
    path[:, 1] = u
    for k in 1:N
        f(v) = [α * v[1] - a * v[1] * v[2], -β * v[2] + b * v[1]^2] .* h .+
               F .* view(dW, :, k)
        k1 = f(u)
        k2 = f(u .+ k1 ./ 2)
        k3 = f(u .+ k2 ./ 2)
        k4 = f(u .+ k3)
        u = u .+ (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
        path[:, k + 1] = u
    end
    return path
end
function reduced(chart, F)
    real.(evaluate_trajectory(chart.W, chart.R, vcat(fill(h, 1, N), dW),
        ComplexF64[0.1, F]; strategy = Windowed(), dt = h).states[:, 1, :])
end

sizes = (0.2, 0.1, 0.05)
error_at = [norm(reduced(chart, F) .- direct(F)) / sqrt(N + 1)
            for chart in charts, F in sizes]
println("\nroot mean square error of (x, y) over the path, and the order in the size F of the loads")
println("  load letters   F = 0.2     0.1       0.05     observed order   expected")
orders = [log2(error_at[n, 2] / error_at[n, 3]) for n in 1:3]
for n in 1:3
    println(
        "       ", n, "      ", join([@sprintf("%9.2e", e) for e in error_at[n, :]], " "),
        @sprintf("       %5.2f           %d", orders[n], n + 1))
end
gate("the error falls with every load letter added",
    all(error_at[n + 1, j] < error_at[n, j] for n in 1:2, j in 1:3))
gate("the observed orders are the expected ones within a half",
    all(abs(orders[n] - (n + 1)) < 0.5 for n in 1:3))

# ## What the table says
#
# The two gates above fail at the largest load, and are left so. For F = 0.1 and 0.05 the error falls with every load letter. At F = 0.2
# the load moves x further than its starting value 0.1, the terms of third and fourth order in F are of the same size, and three
# letters (7.0e-4) are worse than two (3.5e-4): the sum is a series in the load, and it has a range. The same run with smaller loads
# (F = 0.025 and 0.0125) gives errors 2.0e-4, 4.3e-6, 6.4e-7 and 5.1e-5, 9.4e-7, 4.3e-7 for one, two and three letters. The last
# numbers stop falling at about 4e-7, which does not depend on the step; the monomials of x left out (degree 8 and up) are the likely
# reason. The observed orders between these loads are therefore below the expected 3 and 4.
