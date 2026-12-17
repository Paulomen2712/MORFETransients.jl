# The plain-loop oracle for a deep reduced dynamics (tests A3, T3–T4).
#
# A reduced dynamics `dz = Σ_ℓ R_ℓ(z, J) ∘ dX^ℓ` with `R_ℓ(z, J) = Σ R_{γ,Mℓ} z^γ J_M`, stepped
# over the augmented state `(z, J)` with loops written here and nothing else: no `src/`
# function is called. Words are letter vectors, a hand-set `R` is a vector of terms
# `(; c, γ, word)` — coefficient vector (length `d`), exponent vector, complete word — and
# the signature of the piecewise-linear path is advanced by the straight-segment formula
# `S_w = Π Δ_{w_i} / |w|!` and Chen's product `J_{k+1}[w] = Σ_{w = uv} J_k[u] S[v]`, both
# written out below.
#
# The step is the exponential Stratonovich–Heun step the package documents
# (`OnlineIntegration`): the drift's linear block `L` (the terms at word `(0)` with
# `|γ| = 1`) exactly through `e^{LΔt}`, the rest through `φ₁(LΔt)`, the predictor reading
# `J_k` and the corrector `J_{k+1}`. `exponential = false` is the plain Heun step (L folded
# into the rest). Shared by the fitting tests (T3/T4 data) and the deep-R runtime test (A3).

using LinearAlgebra: I

"""All words over the letters `0:noise` of length at most `L`, the empty word first,
shorter words before longer ones (so every prefix precedes its extensions)."""
function oracle_words(noise::Int, L::Int)
    words = [Int[]]
    frontier = [Int[]]
    for _ in 1:L
        next = Vector{Int}[]
        for w in frontier, ℓ in 0:noise

            push!(next, vcat(w, ℓ))
        end
        append!(words, next)
        frontier = next
    end
    return words
end

"""Index and Chen split table of a word list: for each word, the `(prefix, suffix)` index
pairs of every deconcatenation."""
function oracle_tables(words)
    index = Dict(w => i for (i, w) in enumerate(words))
    splits = [[(index[w[1:p]], index[w[(p + 1):end]]) for p in 0:length(w)] for w in words]
    return index, splits
end

function oracle_segment!(S, words, Δ)
    for (i, w) in enumerate(words)
        value = one(eltype(S))
        for ℓ in w
            value *= Δ[ℓ + 1]
        end
        S[i] = value / factorial(length(w))
    end
    return S
end

function oracle_chen!(out, J, S, splits)
    for i in eachindex(out)
        value = zero(eltype(out))
        for (u, v) in splits[i]
            value += J[u] * S[v]
        end
        out[i] = value
    end
    return out
end

"""Each term with its prefix's index and its channel, looked up once."""
function oracle_prepare(terms, index)
    [(; t.c, t.γ, prefix = index[t.word[1:(end - 1)]], ℓ = t.word[end]) for t in terms]
end

"""The field matrix `(d, m + 1)`: column `ℓ + 1` is `R_ℓ(z, J)` (prepared terms)."""
function oracle_fields!(F, prepared, z, J)
    fill!(F, 0)
    for term in prepared
        monomial = one(eltype(F))
        for (j, e) in enumerate(term.γ)
            monomial *= z[j]^e
        end
        factor = monomial * J[term.prefix]
        for i in axes(F, 1)
            F[i, term.ℓ + 1] += term.c[i] * factor
        end
    end
    return F
end

function oracle_linear(terms, d)
    L = zeros(d, d)
    for term in terms
        term.word == [0] && sum(term.γ) == 1 || continue
        L[:, findfirst(==(1), term.γ)] .+= term.c
    end
    return L
end

"""
    oracle_heun(terms, z0, increments, noise, L; exponential = true, restart_steps = n,
                T = Float64) -> (Z, Jhist, words)

`increments` is `(noise + 1) × n` (row 1 = Δt). Returns the reduced path `(d, n + 1)`, the
signature history over `oracle_words(noise, L)` and that word list. `restart_steps` resets
`J` to the unit signature at steps 1, r+1, 2r+1, … and carries `z`; `T` is the arithmetic
type (`ComplexF64` for a complex chart).
"""
function oracle_heun(terms, z0, increments, noise::Int, L::Int; exponential::Bool = true,
        restart_steps::Integer = size(increments, 2), T::Type = Float64)
    d = length(z0)
    m1 = noise + 1
    words = oracle_words(noise, L)
    index, splits = oracle_tables(words)
    n = size(increments, 2)
    Z = zeros(T, d, n + 1)
    Jh = zeros(T, length(words), n + 1)
    J = zeros(T, length(words))
    J[1] = 1
    Jn = similar(J)
    S = similar(J)
    Lin = exponential ? T.(oracle_linear(terms, d)) : zeros(T, d, d)
    ops = Dict{Float64, Tuple{Matrix{T}, Matrix{T}}}()
    prepared = oracle_prepare(terms, index)
    F0 = zeros(T, d, m1)
    F1 = zeros(T, d, m1)
    z = collect(T, z0)
    Z[:, 1] .= z
    Jh[:, 1] .= J
    for k in 1:n
        if (k - 1) % restart_steps == 0
            fill!(J, 0)
            J[1] = 1
        end
        Δ = T.(increments[:, k])
        dt = real(Δ[1])
        E, Φ = get!(ops, dt) do
            A = zeros(T, 2d, 2d)
            A[1:d, 1:d] .= Lin .* dt
            A[1:d, (d + 1):(2d)] .= Matrix{T}(I, d, d)
            X = exp(A)
            (X[1:d, 1:d], X[1:d, (d + 1):(2d)])
        end
        oracle_fields!(F0, prepared, z, J)
        F0[:, 1] .-= Lin * z
        s0 = F0 * Δ
        z̃ = E * z + Φ * s0
        oracle_segment!(S, words, Δ)
        oracle_chen!(Jn, J, S, splits)
        J, Jn = Jn, J
        oracle_fields!(F1, prepared, z̃, J)
        F1[:, 1] .-= Lin * z̃
        z = E * z + Φ * ((s0 .+ F1 * Δ) ./ 2)
        Z[:, k + 1] .= z
        Jh[:, k + 1] .= J
    end
    return Z, Jh, words
end

"""Write the hand-set terms into an empty package container `R` (the one place the test
touches the package's layout, through the public `find_in_set` lookups)."""
function oracle_to_container!(Rcoeffs, terms, mset, wset, find_monomial, find_word)
    for term in terms
        m = find_monomial(mset, term.γ)
        w = find_word(wset, term.word)
        Rcoeffs[:, m, w] .+= term.c
    end
    return Rcoeffs
end

"""A smooth bounded-variation driver: `X(t) = Σ a_i (sin(ω_i t + φ_i) − sin φ_i)` and its
rate, with `X(0) = 0`."""
function oracle_sine_driver(rng; modes = 3, amplitude = 1.0, ω_range = (0.5, 4.0))
    a = amplitude .* (0.3 .+ 0.7 .* rand(rng, modes)) ./ modes
    ω = ω_range[1] .+ (ω_range[2] - ω_range[1]) .* rand(rng, modes)
    φ = 2π .* rand(rng, modes)
    X(t) = sum(a[i] * (sin(ω[i] * t + φ[i]) - sin(φ[i])) for i in 1:modes)
    Ẋ(t) = sum(a[i] * ω[i] * cos(ω[i] * t + φ[i]) for i in 1:modes)
    return X, Ẋ
end

"""Increments `(2, n)` of the driver on a uniform grid of step `h` over `n` steps."""
function oracle_increments(X, h, n)
    inc = zeros(2, n)
    for k in 1:n
        inc[1, k] = h
        inc[2, k] = X(k * h) - X((k - 1) * h)
    end
    return inc
end
