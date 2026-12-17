# The plain-words library

The package `MORFETransientsWords` writes the response of a loaded structure as a series in the history of the load. Each
term of the series is a monomial of the master coordinates times an iterated integral of the loads. This is the general
form of the method at the start of Chapter 4 of the thesis (Sections 4.1 to 4.4). The main package `MORFETransients` uses
the same series after one more step: it sums every run of time letters into a convolution (Section 4.5). This page shows
the series on the two masses, says what a word is, gives the shuffle product, shows why the time letters have to be summed,
and says when to take which form.

The code on this page is the library's example `lib/MORFETransientsWords/examples/time_letters.jl`, line for line. It runs
in the test environment:

```bash
julia --project=test lib/MORFETransientsWords/examples/time_letters.jl
```

## The series in iterated integrals

Take the two masses of the first tutorial with the force ``u(t)`` on mass 1:

```math
M\ddot{x} + C\dot{x} + Kx + f_{\mathrm{nl}}(x) = b\,u(t),\qquad
M = I,\quad K = \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix},\quad
C = \begin{bmatrix} 0.06 & -0.04 \\ -0.04 & 0.06 \end{bmatrix},\quad b = \begin{bmatrix} 1 \\ 0 \end{bmatrix}.
```

The in-phase pair ``\lambda_1 = -0.01 + i\sqrt{1 - 0.01^2}`` is the master and the out-of-phase pair
``\nu = -0.05 + i\sqrt{3 - 0.05^2}`` is the slave. The load enters through two driving paths: the time ``X_0(t) = t`` and
the integral of the force ``X_1(t) = \int_0^t u(s)\,ds``. The library writes the displacement as

```math
x = W(z, t) = \sum_{\gamma, I} W_{\gamma, I}\, z^{\gamma}\, J_I(t),
```

where ``z`` holds the master coordinates, ``\gamma`` is the exponent of a monomial and ``J_I`` is the iterated integral of
the word ``I``. Section 4.2.1 of the thesis finds this form from Picard's iteration of the driven model. The coefficients
``W_{\gamma, I}`` are vectors of the size of the model, solved from one cohomological equation each (Sections 4.3 and 4.4).

## What a word is

A word ``I = (l_1, l_2, \dots, l_k)`` is a list of letters. The letter ``0`` stands for time and the letter ``l \ge 1`` for
the load ``l``. Its iterated integral runs over ordered times, the first letter innermost:

```math
J_{(l_1, \dots, l_k)}(t) = \int_{0 < s_1 < \dots < s_k < t} dX_{l_1}(s_1)\, dX_{l_2}(s_2) \cdots dX_{l_k}(s_k).
```

So ``J_{(1)}(t) = X_1(t)``, ``J_{(0)}(t) = t`` and ``J_{(0, 0)}(t) = t^2/2``. The empty word has ``J_{()} = 1``, and its
coefficients ``W_{\gamma, ()}`` are the unloaded chart of Chapter 3. In the library a word is a `Word` (a tuple of letters)
and a set of words is a `WordSet`, which keeps every prefix of a word it holds.

## The shuffle product

The product of two iterated integrals is a sum of iterated integrals. The words of the sum are the shuffles of the two
words: every way to interleave their letters while each word keeps its own order (Section 4.2.2):

```math
J_U(t)\, J_V(t) = \sum_{w \in U \sqcup\!\sqcup V} J_w(t),\qquad
J_{(1)} J_{(0)} = J_{(1, 0)} + J_{(0, 1)},\qquad
J_{(1)} J_{(1)} = 2 J_{(1, 1)}.
```

When a quadratic force acts on the series, two terms multiply and the shuffle product tells which coefficient each product
feeds. The library solves the other way round: for each word it lists the pairs of shorter words whose shuffle contains it
(`shuffle_factorisations_asymmetric` and the plans built from it). A word set must therefore hold every prefix and every
ending of its words.

## Why the time letters have to be summed

### On the tower

Under a load a slave of eigenvalue ``\lambda`` answers with the convolution of the load and ``e^{\lambda t}``. Written in
time letters, that convolution is the series of an exponential. The term with ``k`` time letters has the size
``(|\lambda| t)^k / k!``, and about ``e|\lambda| t`` letters are needed before the terms fall. The finite element model sets
``|\lambda|``: its fastest mode. The first lines load the library and set the tower's fastest mode and master period, as the
example's helper script `examples/common/time_letter_count.jl` found them on the assembled matrices.

```julia
using MORFETransientsWords, LinearAlgebra, Printf
include(joinpath(@__DIR__, "..", "..", "..", "examples", "common", "NumpyRandom.jl"));
using .NumpyRandom
gate(name, ok) = println("GATE ", name, ": ", ok ? "PASS" : "FAIL")
```

```julia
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
```

The printout:

```text
tower: fastest mode 77299.3 rad/ms, one period of the first master 4.4732 ms
  |λ|T = 3.46e+05: about 9.4e+05 time letters, and the largest term is of size 10^150166
  a computer carries sixteen digits: the sum of such terms has none left
```

### On the two masses

The slave's linear response to the force is the real part of ``\theta Z(t)``, with

```math
Z(t) = \int_0^t e^{\nu (t - s)}\, u(s)\, ds = \sum_{k \ge 0} \nu^k\, J_{(1, 0, \dots, 0)}(t)
\qquad (k \text{ time letters after the load letter } 1).
```

The load is the thesis's: forty sines between the angular frequencies 0.3 and 2.5 with random phases. The next lines set the
eigenvalues, the slave's share ``\theta`` of a force on mass 1 and the integral of the force.

```julia
ν = -0.05 + im * sqrt(3 - 0.05^2)
λ₁ = -0.01 + im * sqrt(1 - 0.01^2);
T₁ = 2π / imag(λ₁)
θ = (1 / sqrt(2)) / (ν - conj(ν))                                          # the slave's share of a force on mass 1
g = numpy_rng(1);
ω = [0.3 + 2.2 * numpy_random(g) for _ in 1:40];
φ = [2π * numpy_random(g) for _ in 1:40]
U(t) = sum((cos.(φ) .- cos.(ω .* t .+ φ)) ./ ω) / sqrt(20)                  # the integral of the force from 0 to t
```

The word set holds ``()``, ``(0)``, ``(0, 0)``, … and ``(1)``, ``(1, 0)``, ``(1, 0, 0)``, … up to 130 time letters.
`SignaturePlan` prepares the products of adjoining steps (Chen's relation, Appendix D.4 of the thesis).

```julia
const KMAX = 130
words = WordSet(
    vcat([Word(ntuple(_ -> 0, k)) for k in 0:KMAX], [Word((1, ntuple(_ -> 0, k)...))
                                                     for k in 0:KMAX]);
    noise_count = 1)
plan = SignaturePlan(words)
column = [findfirst(==(Word((1, ntuple(_ -> 0, k)...))), words.words) for k in 0:KMAX]      # where the word (1, 0, …, 0) sits
```

`window_signatures` takes the increments of time and of the load over each step and returns every iterated integral of the
word set at every step. The function `partial_sums` adds the terms ``\nu^k J_{(1, 0, \dots, 0)}`` one at a time and
compares each partial sum with the convolution ``Z``, stepped exactly for a load that is constant over a step.

```julia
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
```

The last lines print the relative error of the partial sums after ``N`` time letters over three windows and check three
gates.

```julia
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
```

The printout (… stands for entries at the round-off level, which differ between machines):

```text
two masses: relative error of the sum after N time letters
  window   |ν|T    N = 4     8        16       32       64       130      largest
  T₁/8     1.4   7.2e-03  3.9e-06  …
  T₁      10.9   6.4e+01  4.1e+02  6.2e+01  2.9e-05  …       782
  4 T₁    43.5   7.3e+02  1.8e+06  6.4e+10  1.3e+15  7.3e+13  … 1.34e+16
GATE an eighth of a period: round-off by 16 time letters: PASS
GATE one period: the partial sums are off by up to 780 before they converge: PASS
GATE four periods: no number of time letters gives a correct digit: PASS
```

Over an eighth of a period sixteen time letters reach round-off. Over one period the partial sums are wrong by a factor up
to 780 before they converge. Over four periods no number of time letters gives one correct digit, because the terms grow to
``10^{16}`` before they fall. The tower's fastest mode makes ``|\lambda| T`` larger by four orders of magnitude, so the series
in time letters cannot be used on a finite element model.

## When to take which form

The sum over time letters exists in closed form: it is the convolution ``Z_{(l, \nu)}(t) = \int_0^t e^{\nu (t - s)} dX_l(s)``,
which a computer steps as ``\dot{Z} = \nu Z + u_l``. The main package sums every run of time letters this way before anything
is computed (Section 4.5), and no time letter is left.

| Use | Form | Package |
|:----|:-----|:--------|
| a structure, a finite element model, any window longer than a fraction of the fastest period | convolutions, the product form | `MORFETransients` |
| the general statement of the method, short windows, small models, checks against the literature | words with time letters | `MORFETransientsWords` |
| identification from records | convolutions (`identify`) | `MORFETransients` |

The two forms give the same coefficients wherever both apply (Appendix D.7 of the thesis). The convolutions are bounded when
``\operatorname{Re}\lambda_j < \sum_i \gamma_i \operatorname{Re}\lambda_i`` for every kept rate (Section 4.6), and the
tutorials of the main package show how to choose the masters and the kept slaves so that this holds.

## The library's other examples

Two more examples run in the test environment:

```bash
julia --project=test lib/MORFETransientsWords/examples/roberts.jl
julia --project=test lib/MORFETransientsWords/examples/lyons.jl
```

- `roberts.jl` builds a word chart for the slow and fast variables of Xu and Roberts (1996) and compares its coefficients with
  the paper's, term by term. It is the smallest end-to-end use of the library: `StochasticFullOrderModel` for the model,
  `solve_cohomological_problem` for the chart, and `evaluate_trajectory` for the response. By its own note its last two gates fail at the load size ``F = 0.2``.
- `lyons.jl` solves a linear equation driven by two paths with the series of iterated integrals and checks it against
  Lyons (2014), where the order of the two letters matters.

## Where things are

| Module | What it holds |
|:-------|:--------------|
| `Words` | words, word sets, the generation of word sets, the shuffle factorisations |
| `StratonovichPolynomials` | the coefficients ``W_{\gamma, I}``, the signature plans, the iterated integrals of a path |
| `WordParametrisationMethod` | the solve of the cohomological equations (`solve_cohomological_problem`) and the multi-master chart `MasterSet` |
| `WordIntegration` | the reduced state and its iterated integrals stepped in time, and the full state rebuilt from them |
| `WordValidation` | the invariance residual and its norms over a cloud of states and paths |
| `ExperimentControls` | controls of a chart, cloud ladders and convergence-rate fits |
| `Evaluation` | `evaluate_trajectory`, one entry point for the windowed and integrated evaluators |

`using MORFETransientsWords` also brings in every exported name of the main package. The page
[The plain-words library](@ref "The plain-words library: reference") of the reference lists every exported name with its docstring.
