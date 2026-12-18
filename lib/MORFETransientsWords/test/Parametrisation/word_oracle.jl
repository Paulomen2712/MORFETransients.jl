# word_oracle.jl — an independent oracle for the deep mixed
# word coefficients (the derivation "The deep-word oracle" of example 20).
#
# The full-order flow's Chen–Fliess expansion `U(t) = Σ_I c_I(U₀) J_I`, `c_I = L_{V_{i₁}} ⋯ L_{V_{i_k}} Id`,
# restricted to the deterministic graph `U₀ = W_∅(y₀)`, is matched slot by slot with the chart's own
# expansion `Σ_{γ,I'} W_{γ,I'} ζ(y₀, J)^γ J_{I'}`, `ζ` the reduced flow's Chen–Fliess series, products
# of iterated integrals by the shuffle product. Everything here is polynomial arithmetic in `U₀`, Lie
# derivatives and shuffles — none of the solver's factorisation, transport or shuffle tables.
#
# Words are tuples of letters (`0` = dt, `ℓ ≥ 1` the model's channels in order); the letter written
# first is the earliest time (`dJ_{I·a} = J_I ∘ dZ^a`, the package's convention). A polynomial in
# `NV` variables is `Dict{NTuple{NV,Int}, ComplexF64}`; a series in `(y₀, J)` is
# `Dict{Tuple{NTuple{NY,Int}, Tuple{Vararg{Int}}}, ComplexF64}` (scalar) or a vector of them.

module WordOracle

using LinearAlgebra

const Word = Tuple{Vararg{Int}}
const Poly{NV} = Dict{NTuple{NV, Int}, ComplexF64}
const Series{NY} = Dict{Tuple{NTuple{NY, Int}, Word}, ComplexF64}

# ── polynomials in NV variables ──────────────────────────────────────────────
function padd!(p::Poly{NV}, q::Poly{NV}, c = one(ComplexF64)) where {NV}
    for (e, v) in q
        p[e] = get(p, e, zero(ComplexF64)) + c * v
    end
    return p
end
pscale(p::Poly{NV}, c) where {NV} = Poly{NV}(e => c * v for (e, v) in p)
function pmul(p::Poly{NV}, q::Poly{NV}; maxdeg::Int) where {NV}
    out = Poly{NV}()
    for (e, v) in p, (f, w) in q

        g = ntuple(i -> e[i] + f[i], NV)
        sum(g) <= maxdeg || continue
        out[g] = get(out, g, zero(ComplexF64)) + v * w
    end
    return out
end
function pderiv(p::Poly{NV}, i::Int) where {NV}
    out = Poly{NV}()
    for (e, v) in p
        e[i] == 0 && continue
        f = ntuple(j -> j == i ? e[j] - 1 : e[j], NV)
        out[f] = get(out, f, zero(ComplexF64)) + e[i] * v
    end
    return out
end
function pmonomial(::Val{NV}, i::Int) where {NV}
    Poly{NV}(ntuple(j -> j == i ? 1 : 0, NV) => one(ComplexF64))
end
pconst(::Val{NV}, c) where {NV} = Poly{NV}(ntuple(_ -> 0, NV) => ComplexF64(c))
prune!(p) = (for (e, v) in collect(p)
        abs(v) == 0 && delete!(p, e)
    end; p)

# The Lie derivative of a polynomial map `φ` (a vector of polynomials, one per component) along
# the polynomial vector field `V`: `(L_V φ)_c = Σ_j ∂_j φ_c · V_j`, truncated at `maxdeg`.
function lie(phi::Vector{Poly{NV}}, V::Vector{Poly{NV}}; maxdeg::Int) where {NV}
    return map(phi) do phi_c
        out = Poly{NV}()
        for j in 1:NV
            isempty(V[j]) && continue
            padd!(out, pmul(pderiv(phi_c, j), V[j]; maxdeg))
        end
        prune!(out)
    end
end

"""
    chen_fliess(fields, maxdeg, words) -> Dict{Word, Vector{Poly}}

`c_I = L_{V_{i₁}} ⋯ L_{V_{i_k}} Id` for every word in `words`, as polynomial maps in the state
(`fields[a + 1]` is the field of letter `a`; `Id` the identity map). Applied right to left:
`c_{(i₁,…,i_k)} = L_{V_{i₁}}(c_{(i₂,…,i_k)})`.
"""
function chen_fliess(fields::Vector{Vector{Poly{NV}}}, maxdeg::Int, words) where {NV}
    identity_map = [pmonomial(Val(NV), c) for c in 1:NV]
    out = Dict{Word, Vector{Poly{NV}}}()
    out[()] = identity_map
    for word in sort(collect(words); by = length)
        isempty(word) && continue
        tail = word[2:end]
        haskey(out, tail) || (out[tail] = chen_fliess(fields, maxdeg, [tail])[tail])
        out[word] = lie(out[tail], fields[word[1] + 1]; maxdeg)
    end
    return out
end

# ── the shuffle product of words ─────────────────────────────────────────────
function shuffles(a::Word, b::Word)
    isempty(a) && return Word[b]
    isempty(b) && return Word[a]
    out = Word[]
    for w in shuffles(a[2:end], b)
        push!(out, (a[1], w...))
    end
    for w in shuffles(a, b[2:end])
        push!(out, (b[1], w...))
    end
    return out
end
word_weight(word::Word, weights) = sum((weights[l + 1] for l in word); init = 0)

# ── series in (y₀, J) ────────────────────────────────────────────────────────
function sadd!(s::Series{NY}, t::Series{NY}, c = one(ComplexF64)) where {NY}
    for (k, v) in t
        s[k] = get(s, k, zero(ComplexF64)) + c * v
    end
    return s
end
function smul(s::Series{NY}, t::Series{NY}; maxdeg::Int, maxweight::Int, weights) where {NY}
    out = Series{NY}()
    for ((e, I), v) in s, ((f, K), w) in t

        g = ntuple(i -> e[i] + f[i], NY)
        sum(g) <= maxdeg || continue
        word_weight(I, weights) + word_weight(K, weights) <= maxweight || continue
        for L in shuffles(I, K)
            out[(g, L)] = get(out, (g, L), zero(ComplexF64)) + v * w
        end
    end
    return out
end
sone(::Val{NY}) where {NY} = Series{NY}((ntuple(_ -> 0, NY), ()) => one(ComplexF64))
function spow(s::Series{NY}, k::Int; kw...) where {NY}
    out = sone(Val(NY))
    for _ in 1:k
        out = smul(out, s; kw...)
    end
    return out
end
# a polynomial in y₀ (no words) as a series
function series_of_poly(p::Poly{NY}) where {NY}
    return Series{NY}((e, ()) => v for (e, v) in p)
end
# compose a polynomial map in the state `U` (NU variables) with `U_j = series_j` (NU series in (y₀, J))
function compose(
        p::Poly{NU}, U::Vector{Series{NY}}; maxdeg, maxweight, weights) where {NU, NY}
    out = Series{NY}()
    powers = [Dict{Int, Series{NY}}() for _ in 1:NU]
    power(j, k) = get!(powers[j], k) do
        spow(U[j], k; maxdeg, maxweight, weights)
    end
    for (e, v) in p
        term = Series{NY}((ntuple(_ -> 0, NY), ()) => v)
        for j in 1:NU
            e[j] == 0 && continue
            term = smul(term, power(j, e[j]); maxdeg, maxweight, weights)
        end
        sadd!(out, term)
    end
    return out
end

"""
    reduced_series(Rwords, levels; maxdeg, maxweight, weights) -> Vector{Series}

The reduced flow's series `ζ(y₀, J)` for a **deep** `R` (fields that read the signature):
`dζ = Σ_ℓ R_ℓ(ζ, J) ∘ dZ^ℓ` with `R_ℓ(ζ, J) = Σ_M R_{M·ℓ}(ζ) J_M`, `Rwords[K]` the polynomial map
`R_K` (one polynomial per reduced coordinate) of every word `K` solved so far. Picard in the word
grading — `ζ = y₀ + Σ_{K = M·ℓ} ∫ R_K(ζ) J_M ∘ dZ^ℓ`, the integral appending `ℓ` to every word
(`dJ_{L·ℓ} = J_L ∘ dZ^ℓ`) — iterated `levels` times: each iteration adds one letter, so the words
of length ≤ `levels` are exact. With `R` at the one-letter words only this is the Chen–Fliess
series of the autonomous reduced fields.
"""
function reduced_series(
        Rwords::Dict{Word, Vector{Poly{NY}}}, levels::Int; maxdeg, maxweight,
        weights) where {NY}
    y = [series_of_poly(pmonomial(Val(NY), i)) for i in 1:NY]
    zeta = deepcopy(y)
    kw = (; maxdeg, maxweight, weights)
    for _ in 1:levels
        next = deepcopy(y)
        for (K, RK) in Rwords
            isempty(K) && continue
            M, l = K[1:(end - 1)], K[end]
            JM = Series{NY}((ntuple(_ -> 0, NY), M) => one(ComplexF64))
            for i in 1:NY
                isempty(RK[i]) && continue
                term = compose(RK[i], zeta; kw...)
                isempty(M) || (term = smul(term, JM; kw...))
                for ((e, L), v) in term
                    Ll = (L..., l)
                    word_weight(Ll, weights) <= maxweight || continue
                    next[i][(e, Ll)] = get(next[i], (e, Ll), zero(ComplexF64)) + v
                end
            end
        end
        zeta = next
    end
    return zeta
end

"""
    oracle(; fields, W0, R0, masters, resonant, y_letters, maxdeg, maxweight, weights, words)

The oracle of derivation.md (O1)–(O4). `fields[a+1]` are the model's vector fields in the state
`(U, externals)` (`NU` variables: the `2N` first-order state and the frozen externals, which the
fields may read and which have zero flow); `W0` the deterministic chart as `NU` polynomials in
`y₀` (`NY` variables: the masters and the same externals — the externals enter `W0` as the identity
on their own coordinate); `R0` the deterministic reduced flow as `NY` polynomials in `y₀`; `masters`
the `(X_jᴴ B)` rows as vectors of length `NU` (so that `X_jᴴ B Y_j = 1`) with the corresponding
`Y_j` columns, for the gauge; `resonant[(γ, j, ℓ)] = true` where master `j`'s component at monomial
`γ` of a word whose last letter is `ℓ` goes to `R` (the solver's resonance set — it borders at every
word, so the gauge splits every slot, and `R` is deep). Returns `(; W, R)` with `W[(γ, I)]` a vector
(length NU) and `R[(γ, I)]` a vector (length NY) for every non-empty word `I` in `words`.
"""
function oracle(;
        fields::Vector{Vector{Poly{NU}}}, W0::Vector{Poly{NY}}, R0::Vector{Poly{NY}},
        left_B::Vector{Vector{ComplexF64}}, right::Vector{Vector{ComplexF64}}, resonant::Dict,
        maxdeg::Int, maxweight::Int, weights, words) where {NU, NY}
    n_letters = length(fields)
    words = [w for w in words if !isempty(w) && word_weight(w, weights) <= maxweight]
    sort!(words; by = length)
    # (O1): the flow's coefficients on the graph — `Phi[I][j]` is the polynomial `c_I(W_∅(y₀))_j`, a
    # series with the empty word only (the word `I` is the key, not part of the series)
    c = chen_fliess(fields, maxdeg, words)
    U0 = [series_of_poly(W0[j]) for j in 1:NU]
    kw = (; maxdeg, maxweight, weights)
    Phi = Dict{Word, Vector{Series{NY}}}(I => [compose(c[I][j], U0; kw...) for j in 1:NU]
    for I in words)
    # the reduced fields: R_(0) given, every other word's filled as it is solved (the deep `R`)
    Rwords = Dict{Word, Vector{Poly{NY}}}((0,) => R0)
    Wout = Dict{Tuple{NTuple{NY, Int}, Word}, Vector{ComplexF64}}()
    Rout = Dict{Tuple{NTuple{NY, Int}, Word}, Vector{ComplexF64}}()
    # the chart as a series: Wseries[j] = Σ_{γ, I'} W_{γ,I'} y₀^γ J_{I'}, grown as words are solved
    Wseries = [series_of_poly(W0[j]) for j in 1:NU]
    monomials = sort(unique([e for j in 1:NU for (e, _) in W0[j]]); by = e -> (sum(e), e))
    all_monomials = unique(vcat(monomials, [ntuple(i -> i == k ? 1 : 0, NY) for k in 1:NY]))
    # every exponent up to maxdeg (the chart's monomial set may be a subset; the oracle solves them all)
    exps = NTuple{NY, Int}[]
    for d in 1:maxdeg
        _exponents!(exps, Val(NY), d)
    end
    for I in words
        level = length(I)
        rhs = [Series{NY}() for _ in 1:NU]
        if level >= 2
            # (O2): the reduced flow's series to the words of length ≤ level, with every `R` word
            # solved so far (the unknown `R_I` is not among them), and the right side of (O3) without
            # the unknown level-`level` words: W(ζ, J) over the chart's words of length < level
            zeta = reduced_series(Rwords, level; kw...)
            powers = [Dict{Int, Series{NY}}() for _ in 1:NY]
            zpow(i, k) = get!(powers[i], k) do
                spow(zeta[i], k; kw...)
            end
            for j in 1:NU, ((g, Iw), v) in Wseries[j]

                length(Iw) < level || continue
                term = Series{NY}((ntuple(_ -> 0, NY), Iw) => v)
                for i in 1:NY
                    g[i] == 0 && continue
                    term = smul(term, zpow(i, g[i]); kw...)
                end
                sadd!(rhs[j], term)
            end
        end
        level == 1 && I[1] == 0 && continue       # the drift word: the deterministic sector, checked by the caller
        # (O4) at every word: W_{γ,I} + [∂_y W_∅ · R_I]_γ = [Φ]_{γ,I} − known_{γ,I} with the gauge;
        # triangular in |γ| (the transport reads R_I at lower degree)
        l = I[end]
        RI = [Poly{NY}() for _ in 1:NY]
        for g in exps
            phi_g = [get(Phi[I][j], (g, ()), zero(ComplexF64)) for j in 1:NU]
            known = level == 1 ? zeros(ComplexF64, NU) :
                    [get(rhs[j], (g, I), zero(ComplexF64)) for j in 1:NU]
            transport = zeros(ComplexF64, NU)
            for i in 1:NY, (b, r) in RI[i]

                for j in 1:NU, (e, v) in W0[j]

                    e[i] == 0 && continue
                    f = ntuple(k -> k == i ? e[k] - 1 + b[k] : e[k] + b[k], NY)
                    f == g || continue
                    transport[j] += e[i] * v * r
                end
            end
            w = phi_g .- known .- transport
            for (jm, (xB, Y)) in enumerate(zip(left_B, right))
                get(resonant, (g, jm, l), false) || continue
                r = dot(conj(xB), w)            # X_jᴴ B · residual  (xB holds the row X_jᴴ B)
                RI[jm][g] = get(RI[jm], g, zero(ComplexF64)) + r
                w .-= Y .* r
            end
            any(x -> abs(x) > 0, w) && (Wout[(g, I)] = w)
            for jm in 1:NY
                haskey(RI[jm], g) &&
                    (Rout[(g, I)] = get(Rout, (g, I), zeros(ComplexF64, NY));
                        Rout[(g, I)][jm] = RI[jm][g])
            end
        end
        Rwords[I] = RI
        for j in 1:NU, g in exps

            haskey(Wout, (g, I)) && (Wseries[j][(g, I)] = Wout[(g, I)][j])
        end
    end
    # the deterministic check (O3 at J_{(0)}): [V_0(W_∅)]_γ − [∂_y W_∅ · R_0]_γ
    drift = Dict{NTuple{NY, Int}, Vector{ComplexF64}}()
    if (0,) in words
        for g in exps
            phi_g = [get(Phi[(0,)][j], (g, ()), zero(ComplexF64)) for j in 1:NU]
            transport = zeros(ComplexF64, NU)
            for i in 1:NY, (b, r) in R0[i], j in 1:NU, (e, v) in W0[j]
                e[i] == 0 && continue
                f = ntuple(k -> k == i ? e[k] - 1 + b[k] : e[k] + b[k], NY)
                f == g && (transport[j] += e[i] * v * r)
            end
            drift[g] = phi_g .- transport
        end
    end
    return (; W = Wout, R = Rout, drift_residual = drift, Phi)
end

function _exponents!(out, ::Val{NY}, degree) where {NY}
    function rec(prefix, remaining, position)
        if position == NY
            push!(out, (prefix..., remaining))
            return
        end
        for k in 0:remaining
            rec((prefix..., k), remaining - k, position + 1)
        end
    end
    rec((), degree, 1)
    return out
end

end # module
