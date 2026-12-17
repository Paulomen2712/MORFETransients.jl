# word_form_two_loads.jl (chains): the package's product form against the series written word by word, with two loads of which one
# multiplies the state (the package's test_product_chart_word_form.jl compares the two on one load).
# Model: a chain of three masses as chain_blocks.jl's six (heavy mass 5 on a ground spring 7.5, two unit masses, couplings 20,
# C = 0.005 M + 0.06 K) with the ground spring's force 7.5 x1 + k2 x1^2 + 3.75 x1^3, k2 = 3.75 (the quadratic term makes products
# of convolutions appear at two letters); master the lowest pair, both other pairs kept. Letter 1 a force on the last mass, letter 2
# modulates the ground spring (G1 = -7.5 e1 e1'). Master order 3, joint order 3, words of up to L = 1, 2, 3 letters.
#
# The word form, written here from Chapter 4's equations and using nothing of the package's build: first-order modal coordinates,
# graph style, one coefficient per (monomial z^g, word). A word is a nested convolution, dZ_w = mu_w Z_w dt + Z_w' dX_l; products of
# words are expanded into words (shuffle, rates added). Per word: an inhomogeneous word's coefficient from the shifted equation
# (lambda_g + mu_w - lambda_j) W = source, and for each (w', l) the rest of the jump equation carried by homogeneous words at the rates
# lambda_j - lambda_g. Rates are kept as integer combinations of the eigenvalues, so equal rates are equal exactly.
# Both forms step their convolutions by the same exponential rule (the forcing interpolated by a parabola through the step's start,
# middle and end) and the masters by RK4. A product of two convolutions and the sum of the words it expands into are the same
# function of time but are interpolated differently, so from two letters on the forms agree up to a stepping error that falls
# with h, and the ladder of steps shows how far down the agreement goes.
#
#   julia --project="$EX" word_form_two_loads.jl out=<folder>    writes word_form_two_loads.csv
using MORFETransients, LinearAlgebra, SparseArrays, Printf
const OUTW = mkpath(only(split(a, "="; limit = 2)[2]
for a in ARGS if startswith(a, "out=")))
say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
const NM = 3;
const KG = 7.5;
const K2 = 3.75;
const K3 = 3.75
M = diagm([5.0, 1.0, 1.0]);
K = [KG+20 -20 0; -20 40 -20; 0 -20 20.0];
C = 0.005 .* M .+ 0.06 .* K
G1 = zeros(NM, NM);
G1[1, 1] = -KG;
gF = [0.0, 0.0, 1.0]
f2(u, v) = ComplexF64[K2 * u[1] * v[1], 0, 0];
f3(u, v, w) = ComplexF64[K3 * u[1] * v[1] * w[1], 0, 0]
ops = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
    load = [Load(gF), Load(zeros(NM); G1 = sparse(G1))],
    sensors = Matrix(1.0I, NM, NM))
E = eigen(Symmetric(K), Symmetric(M));
Φ = E.vectors;
Ω = sqrt.(E.values)
master = spectral_pair(ops, Φ[:, 1]);
kernel = [spectral_pair(ops, Φ[:, j]) for j in 2:NM];
const TM = 2π / abs(imag(master.λ))

# ---- the word form
const ND = 2NM
const λs = let c = [Φ[:, j]' * C * Φ[:, j] for j in 1:NM]
    v = ComplexF64[]
    for j in 1:NM
        l = -c[j] / 2 + im * sqrt(Ω[j]^2 - c[j]^2 / 4)
        push!(v, l, conj(l))
    end
    v
end
const PHI = ComplexF64[Φ[i, (a + 1) ÷ 2] for i in 1:NM, a in 1:ND]                                # x = PHI y
const PL = ComplexF64[Φ[i, (a + 1) ÷ 2] /
                      (2λs[a] + Φ[:, (a + 1) ÷ 2]' * C * Φ[:, (a + 1) ÷ 2])
                      for a in 1:ND, i in 1:NM]   # y' = lam y + PL f
const Gam = (Int, Int);
const Rate = NTuple{ND, Int}
struct W_
    parent::Int
    letter::Int
    rate::Rate
    r::Int
end
const WORDS = W_[];
const WID = Dict{Tuple{Int, Int, Rate}, Int}()                                 # word 0: the empty word
word(p, l, q) = get!(WID, (p, l, q)) do ;
    push!(WORDS, W_(p, l, q, (p == 0 ? 0 : WORDS[p].r) + 1))
    length(WORDS)
end
rlen(w) = w == 0 ? 0 : WORDS[w].r;
rate0 = ntuple(_ -> 0, ND);
rateof(w) = w == 0 ? rate0 : WORDS[w].rate
val(q::Rate) = sum(q[a] * λs[a] for a in 1:ND)
const SH = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
function shuf(u, v)                                                                               # Z_u Z_v as words with multiplicities
    u == 0 && return [(v, 1)]
    v == 0 && return [(u, 1)]
    u > v && return shuf(v, u)
    get!(SH, (u, v)) do
        q = rateof(u) .+ rateof(v)
        d = Dict{Int, Int}()
        for (w, c) in shuf(WORDS[u].parent, v)
            k = word(w, WORDS[u].letter, q)
            d[k] = get(d, k, 0) + c
        end
        for (w, c) in shuf(u, WORDS[v].parent)
            k = word(w, WORDS[v].letter, q)
            d[k] = get(d, k, 0) + c
        end
        [(k, c) for (k, c) in d]
    end
end
const Key = Tuple{Int, Int, Int}                                                                  # (g1, g2, word)
tot(k::Key) = k[1] + k[2] + rlen(k[3])
function mulinto!(out, A::Dict{Key, T}, B, keep) where {T}
    for (a, x) in A, (b, y) in B

        (d = tot(a) + tot(b)) <= 3 && rlen(a[3]) + rlen(b[3]) == keep[1] &&
        a[1] + a[2] + b[1] + b[2] == keep[2] || continue
        for (w, c) in shuf(a[3], b[3])
            k = (a[1] + b[1], a[2] + b[2], w)
            out[k] = get(out, k, zero(x * y)) + c * x * y
        end
    end
    return out
end
function word_form(L)
    empty!(WORDS)
    empty!(WID)
    empty!(SH)
    Wc = Dict{Key, Vector{ComplexF64}}()
    e(a) = (v = zeros(ComplexF64, ND); v[a] = 1; v)
    Wc[(1, 0, 0)] = e(1)
    Wc[(0, 1, 0)] = e(2)
    U = Dict{Key, ComplexF64}((1, 0, 0) => PHI[1, 1], (0, 1, 0) => PHI[1, 2])                       # x1 as a series
    R0 = [Dict{Key, ComplexF64}() for _ in 1:2]
    RL = [[Dict{Key, ComplexF64}() for _ in 1:2] for _ in 1:2]
    function dW(i)                                                                                # dW/dz_i, slave rows
        D = Dict{Key, Vector{ComplexF64}}()
        for (k, v) in Wc
            g = k[i]
            g == 0 && continue
            D[(k[1] - (i == 1), k[2] - (i == 2), k[3])] = g .* v
        end
        D
    end
    put!(k, v) = (Wc[k] = haskey(Wc, k) ? Wc[k] .+ v : v;
        U[k] = sum(PHI[1, a] * Wc[k][a] for a in 1:ND))
    for r in 0:L
        H = Dict{Tuple{Int, Int, Int, Int}, Vector{ComplexF64}}()                                  # the jump equation at (g, w', l)
        if r >= 1
            full = Dict{Tuple{Key, Int}, Vector{ComplexF64}}()
            for (k, u) in U
                rlen(k[3]) == r - 1 && tot(k) <= 2 && (full[(k, 2)] = PL[:, 1] .* (-KG * u))
            end
            r == 1 && (full[((0, 0, 0), 1)] = PL * gF)
            for ((k, l), v) in full
                for i in 1:2
                    RL[l][i][k] = v[i]
                end
                h = copy(v)
                h[1:2] .= 0
                H[(k[1], k[2], k[3], l)] = h
            end
            for l in 1:2, i in 1:2, g in 0:(3 - r)
                T = mulinto!(Dict{Key, Vector{ComplexF64}}(), dW(i), RL[l][i], (r - 1, g))
                for (k, v) in T
                    q = (k[1], k[2], k[3], l)
                    v2 = copy(v)
                    v2[1:2] .= 0
                    H[q] = get(H, q, zeros(ComplexF64, ND)) .- v2
                end
            end
        end
        for d in 0:(3 - r)                                                                         # by the degree of the monomial
            (r == 0 && d < 2) && continue
            S = Dict{Key, Vector{ComplexF64}}()
            U2 = Dict{Key, ComplexF64}()
            U3 = Dict{Key, ComplexF64}()
            lowU = filter(p -> tot(p.first) <= 2, U)
            mulinto!(U2, lowU, lowU, (r, d))
            U2a = Dict{Key, ComplexF64}()
            U1 = filter(p -> tot(p.first) == 1, U)
            for r2 in 0:2, g in 0:(2 - r2)

                mulinto!(U2a, U1, U1, (r2, g))
            end
            mulinto!(U3, U2a, U1, (r, d))
            for (k, u) in U2
                S[k] = get(S, k, zeros(ComplexF64, ND)) .+ PL[:, 1] .* (-K2 * u)
            end
            for (k, u) in U3
                S[k] = get(S, k, zeros(ComplexF64, ND)) .+ PL[:, 1] .* (-K3 * u)
            end
            for (k, v) in S, i in 1:2

                R0[i][k] = v[i]
            end
            for i in 1:2,
                (k, v) in mulinto!(Dict{Key, Vector{ComplexF64}}(), dW(i), R0[i], (r, d))

                S[k] = get(S, k, zeros(ComplexF64, ND)) .- v
            end
            used = Dict{Tuple{Int, Int, Int, Int}, Vector{ComplexF64}}()
            for (k, v) in S                                                                        # inhomogeneous words
                s = k[1] * λs[1] + k[2] * λs[2] + val(rateof(k[3]))
                y = [a <= 2 ? 0.0im : v[a] / (s - λs[a]) for a in 1:ND]
                put!(k, y)
                if r >= 1
                    w = WORDS[k[3]]
                    q = (k[1], k[2], w.parent, w.letter)
                    used[q] = get(used, q, zeros(ComplexF64, ND)) .+ y
                end
            end
            r == 0 && continue
            for q in union(keys(H), keys(used))                                                    # homogeneous words
                q[1] + q[2] == d || continue
                ρ = get(H, q, zeros(ComplexF64, ND)) .- get(used, q, zeros(ComplexF64, ND))
                for a in 3:ND
                    iszero(ρ[a]) && continue
                    rt = ntuple(b -> Int(b == a) - (b == 1 ? q[1] : b == 2 ? q[2] : 0), ND)
                    y = zeros(ComplexF64, ND)
                    y[a] = ρ[a]
                    put!((q[1], q[2], word(q[3], q[4], rt)), y)
                end
            end
        end
    end
    # with r = L reached, the loads also act on the words of L letters in the masters' equations? No: those pairs have L + 1 letters
    return (; W = Wc, R0, RL, words = copy(WORDS))
end

# compiled series: per target (real sensors, masters' drift, masters' load rows) lists of (g1, g2, word, coefficients)
function propagate_words(F, h, X)
    words = F.words
    nw = length(words)
    N = (size(X, 1) - 1) ÷ 2
    mu = [val(w.rate) for w in words]
    φ(z) = abs(z) < 0.3 ?
           (s = sum(z^k / factorial(k + 1) for k in 0:14);
        t = sum(z^k / factorial(k + 2) for k in 0:14);
        q = sum(z^k / factorial(k + 3) for k in 0:14); (s, t, q)) :
           (a = (exp(z) - 1) / z; b = (a - 1) / z; (a, b, (b - 1 / 2) / z))
    # integral over [0, tau h] of e^{mu(tau h - s)} p(s) ds, p the parabola through s = 0, h/2, h
    function wts(m, τ)
        t = τ * h
        a, b, c = φ(m * t)
        i0 = t * a
        i1 = t^2 * b
        i2 = 2 * t^3 * c                     # moments of 1, s, s^2
        (i0 - 3i1 / h + 2i2 / h^2, 4i1 / h - 4i2 / h^2, -i1 / h + 2i2 / h^2)
    end
    we = [wts(m, 1.0) for m in mu]
    wm = [wts(m, 0.5) for m in mu]
    Ee = exp.(mu .* h)
    Em = exp.(mu .* (h / 2))
    gl = [(g1, g2) for g1 in 0:3 for g2 in 0:(3 - g1)]
    gi = Dict(g => i for (i, g) in enumerate(gl))
    pack(D) = [(gi[(k[1], k[2])], k[3] + 1, v) for (k, v) in D]
    out = [(gi[(k[1], k[2])], k[3] + 1,
               [sum(PHI[i, a] * v[a] for a in 1:ND) for i in 1:NM]) for (k, v) in F.W]
    OG = zeros(ComplexF64, nw + 1, length(gl), NM)
    for (g, w, c) in out, i in 1:NM

        OG[w, g, i] += c[i]
    end
    r0 = [pack(F.R0[i]) for i in 1:2]
    rl = [[pack(F.RL[l][i]) for i in 1:2] for l in 1:2]
    Z0 = zeros(ComplexF64, nw + 1)
    Z0[1] = 1
    Zm = copy(Z0)
    Z1 = copy(Z0)
    z = zeros(ComplexF64, 2)
    obs = zeros(NM, N + 1)
    mono(z) = [z[1]^g[1] * z[2]^g[2] for g in gl]
    # the masters' equation at fixed convolutions: coefficients per monomial
    function rows(Z, x)
        A = zeros(ComplexF64, length(gl), 2)
        for i in 1:2
            for (g, w, c) in r0[i]
                A[g, i] += c * Z[w]
            end
            for l in 1:2, (g, w, c) in rl[l][i]

                A[g, i] += c * Z[w] * x[l]
            end
        end
        A
    end
    fz(z, A) = (m = mono(z);
        [λs[i] * z[i] + sum(A[g, i] * m[g] for g in eachindex(m)) for i in 1:2])
    for k in 1:N
        x0 = view(X, 2k - 1, :)
        xm = view(X, 2k, :)
        x1 = view(X, 2k + 1, :)
        @inbounds for j in 1:nw
            w = words[j]
            p = w.parent + 1
            a = Z0[p] * x0[w.letter]
            b = Zm[p] * xm[w.letter]
            c = Z1[p] * x1[w.letter]
            Zm[j + 1] = Em[j] * Z0[j + 1] + wm[j][1] * a + wm[j][2] * b + wm[j][3] * c
            Z1[j + 1] = Ee[j] * Z0[j + 1] + we[j][1] * a + we[j][2] * b + we[j][3] * c
        end
        A0 = rows(Z0, x0)
        Am = rows(Zm, xm)
        A1 = rows(Z1, x1)
        k1 = fz(z, A0)
        k2 = fz(z .+ h / 2 .* k1, Am)
        k3 = fz(z .+ h / 2 .* k2, Am)
        k4 = fz(z .+ h .* k3, A1)
        z .+= h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        Z0 .= Z1
        m = mono(z)
        for i in 1:NM
            s = 0.0im
            for g in eachindex(m)
                s += m[g] * sum(Z0[w] * OG[w, g, i] for w in eachindex(Z0))
            end
            obs[i, k + 1] = real(s)
        end
    end
    return obs
end

# ---- the loads: two sin^2 pulses of width T/2 that overlap, starting at T/4 and 5T/8 (T the master period), in either order; record 3 T
pulse(t, t0) = (s = (t - t0) / (0.5TM); 0 <= s <= 1 ? sin(π * s)^2 : 0.0)
const AF, AG = 3.0, 0.4
function load(t, ord)
    ord == "force first" ? (AF * pulse(t, 0.25TM), AG * pulse(t, 0.625TM)) :
    (AF * pulse(t, 0.625TM), AG * pulse(t, 0.25TM))
end
say(@sprintf("chain of %d masses, T = %.6g, eigenvalues %s", NM, TM,
    join([@sprintf("%.4f%+.4fi", real(l), imag(l)) for l in λs[1:2:end]], " ")))
open(joinpath(OUTW, "word_form_two_loads.csv"), "w") do io
    println(io,
        "# product form (the package) against the word form (written out here), chain of three masses, letter 1 a force on the last mass, letter 2 modulates the ground spring; joint order 3; largest |difference| over the record and the three displacements over the largest displacement; word_form_two_loads.jl")
    println(io,
        "letters,ordering,steps_per_period,relative_difference,peak_displacement,convolutions_product_form,words_word_form")
    for L in 1:3
        pc = parametrise(
            ops, master, kernel; master_order = 3, joint_order = 3, max_load_letters = L)
        F = word_form(L)
        say(@sprintf("letters %d: product form %d convolutions, word form %d words, %d coefficients",
            L, length(pc.rates), length(F.words), length(F.W)))
        for ord in ("force first", "stiffness first"), div in (200, 400, 800, 1600)

            h = TM / div
            N = 3div
            X = [load((j - 1) * h / 2, ord)[l] for j in 1:(2N + 1), l in 1:2]
            y = integrate_product(pc, h, X).obs
            t = @elapsed yw = propagate_words(F, h, X)
            d = maximum(abs, y .- yw) / maximum(abs, y)
            println(io, "$L,$ord,$div,$d,$(maximum(abs, y)),$(length(pc.rates)),$(length(F.words))")
            flush(io)
            say(@sprintf("  letters %d, %-15s T/%-5d relative difference %.3e (peak %.4g; %.1f s)",
                L, ord, div, d, maximum(abs, y), t))
        end
    end
end
say("done")
