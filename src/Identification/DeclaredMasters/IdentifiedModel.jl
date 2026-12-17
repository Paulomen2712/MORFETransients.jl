# IdentifiedModel — the identification of Chapter 7 of the thesis, `identify`: the identified model: records, the blocks of the identified model, one free-run loss, the split test that chooses the masters
# from data, trimming of low-amplitude samples, the four stages in the triangular order, and the backbone. Data-driven only:
# nothing here reads a model's operators.
#
# A record is `(; t, Y, path)`: sample times `t` (uniform step h, n + 1 samples), readings `Y` (N × (n + 1)), and the recorded
# input as increments `path` ((1 + L) × n: row 1 the time steps, row 1 + l the increment ΔX^l_k of letter l over [t_k, t_{k+1}]),
# one sample interval per column.

using LinearAlgebra: eigvals

# ───────────────────────────────────────────────────────────────────────────── the object

"""
    WordSpec(:one, letter, μ)           Z_(lμ):  Z(t_{k+1}) = e^{μh} Z(t_k) + ΔX^l_k            (cf. eq. (7.2))
    WordSpec(:product, a, b)            Z_a · Z_b                                               (a product of two words)
    WordSpec(:nest, a, letter, μ)       Z_(a, lμ): Z(t_{k+1}) = e^{μh} Z(t_k) + Z_a(t_k) ΔX^l_k (a nest)

A kernel word of Chapter 7 (`Z_w`, `Z_∅ = 1`), referenced by the blocks of a [`IdentifiedModel`](@ref); `a`, `b` are
indices of earlier words of the same list.
"""
struct WordSpec
    kind::Symbol
    letter::Int
    μ::ComplexF64
    a::Int
    b::Int
end
function WordSpec(kind::Symbol, letter::Integer, μ::Number)
    (kind === :one || throw(ArgumentError("WordSpec(:one, l, μ)"));
        WordSpec(:one, Int(letter), ComplexF64(μ), 0, 0))
end
function WordSpec(kind::Symbol, a::Integer, b::Integer)
    (kind === :product || throw(ArgumentError("WordSpec(:product, a, b)"));
        WordSpec(:product, 0, 0.0im, Int(a), Int(b)))
end
function WordSpec(kind::Symbol, a::Integer, letter::Integer, μ::Number)
    (kind === :nest || throw(ArgumentError("WordSpec(:nest, a, l, μ)"));
        WordSpec(:nest, Int(letter), ComplexF64(μ), Int(a), 0))
end

"""
    IdentificationBlock(place, row, γ, word, letter)

One mixed or two-letter block `(γ, w)` of Chapter 7 (the blocks of step 5, Section 7.3, Identification workflow):
`place = :W` adds `2 Re(c z^γ Z_w)` to the readings (`c ∈ ℂ^N`); `place = :R` adds `c z^γ Z_w` to `ż_row` (`letter = 0`) or
`c z^γ Z_w ΔX^letter` to the master's increment over a step (`letter = l`, the `R^l_{γ,w} ẋ_l` term of eq. (7.1)).
`γ` has length `2 n_m`: the exponents of `(z_1 … z_{n_m}, z̄_1 … z̄_{n_m})`; `word = 0` is `Z_∅ = 1`, else an index into the
model's `words`.
"""
struct IdentificationBlock
    place::Symbol
    row::Int
    γ::Vector{Int}
    word::Int
    letter::Int
end

"""
    IdentifiedModel

The identified model of Chapter 7 (eq. (7.1)) written in the readings `y` of `N` sensors:

    ż_j = λ_j z_j + Σ_m G_jm z_j |z_m|² + Σ_l B_jl ẋ_l + (R blocks)          masters, simulated from the input
    Z_ql(t_{k+1}) = e^{μ_q h} Z_ql(t_k) + ΔX^l_k                              one-letter words of the pairs that are not masters
    y = Σ_j 2 Re(Φ_j z_j) + Σ_{q,l} 2 Re(A_ql Z_ql) + (W blocks)

Fields: `h`; masters `λ` (n_m), `B` (n_m × L, the load projected on the master, `R^l_{0,∅}`), `Φ` (N × n_m, the master's shape
`W_{e_j,∅}`, gauge `Φ[gauge, j] = 1/√2`), `G` (n_m × n_m, the resonant blocks `R_{j, e_j+e_m+ē_m}` of step 4 in Section 7.3); words `μ` (n_q)
and `A` (N × n_q × L, `W_{0,(lμ_q)}`), a word at a real rate (`imag(μ_q) == 0`, a real mode) with a real amplitude; the further
blocks `blocks` with coefficients `coef` (a vector of length N for a W block, length 1 for an R block) and the kernel words they
read, `words`; the direct term `D` (N × L, real, nonzero only on the acceleration sensors `direct`: `y += D ẋ`, the input rate at
the sample); the integrator `substeps` (RK4 steps per sample, even) and `sampling` (CHOICES D2):

- `:hit` — the increment of a step acts at its start, an exact jump at the sample (a hit at a sample time); the reading at that
  sample is taken after the jump;
- `:midpoint` — the increment acts at the midpoint of its step (a sampled smooth input; second order);
- `:end` — the increment enters at the end of its step (the word update of an earlier draft, not in the thesis; kept to
  reproduce old numbers);
- `:strang` — (option; not adopted) half a step of decay of every word, the step's increments applied along the
  straight path as at an impact (`:hit`), half a step of decay: the words keep the shuffle identity at every sample whatever the
  rates, where `:midpoint` keeps it to second order in the step. The one-letter words and the masters are as under `:midpoint`;
  only the words of two and more letters differ.

`:impulse` and `:chapter` are the old names of `:hit` and `:end`.
"""
struct IdentifiedModel
    h::Float64
    λ::Vector{ComplexF64}
    B::Matrix{ComplexF64}
    Φ::Matrix{ComplexF64}
    G::Matrix{ComplexF64}
    μ::Vector{ComplexF64}
    A::Array{ComplexF64, 3}
    blocks::Vector{IdentificationBlock}
    coef::Vector{Vector{ComplexF64}}
    words::Vector{WordSpec}
    D::Matrix{Float64}
    direct::Vector{Int}
    gauge::Int
    substeps::Int
    sampling::Symbol
    # the constructor checks what `simulate` and the words assume, as MORFE.jl's structs do
    function IdentifiedModel(h, λ, B, Φ, G, μ, A, blocks, coef, words, D, direct, gauge, substeps, sampling)
        s = _sampling(Symbol(sampling))
        _check_identified_model(h, λ, B, Φ, G, μ, A, blocks, coef, words, D, direct, gauge, substeps, s)
        return new(h, λ, B, Φ, G, μ, A, blocks, coef, words, D, direct, gauge, substeps, s)
    end
end

function _check_identified_model(h, λ, B, Φ, G, μ, A, blocks, coef, words, D, direct, gauge, substeps, sampling)
    nm, N, L, nq, nw = length(λ), size(Φ, 1), size(B, 2), length(μ), length(words)
    (isfinite(h) && h > 0) || throw(ArgumentError("the sample step h must be positive, not $h"))
    substeps >= 1 || throw(ArgumentError("substeps must be at least 1, not $substeps"))
    (sampling in (:midpoint, :strang) && isodd(substeps)) && throw(ArgumentError(
        "substeps = $substeps is odd: under :$sampling the increment acts at the midpoint of the step, which an odd number of " *
        "substeps does not have; give an even number"))
    size(B, 1) == nm || throw(DimensionMismatch("B has $(size(B, 1)) rows for $nm masters"))
    size(Φ, 2) == nm || throw(DimensionMismatch("Φ has $(size(Φ, 2)) columns for $nm masters"))
    size(G) == (nm, nm) || throw(DimensionMismatch("G is $(size(G)) for $nm masters"))
    size(A) == (N, nq, L) || throw(DimensionMismatch("A is $(size(A)), not (sensors, words of the pairs, letters) = $((N, nq, L))"))
    size(D) == (N, L) || throw(DimensionMismatch("D is $(size(D)), not (sensors, letters) = $((N, L))"))
    all(i -> 1 <= i <= N, direct) || throw(ArgumentError("direct names sensors outside 1:$N: $direct"))
    (N == 0 || 1 <= gauge <= N) || throw(ArgumentError("the gauge row $gauge is not a sensor (1:$N)"))
    length(coef) == length(blocks) || throw(DimensionMismatch("$(length(coef)) coefficients for $(length(blocks)) blocks"))
    for (i, w) in enumerate(words)
        if w.kind === :one
            0 <= w.letter <= L || throw(ArgumentError("word $i reads letter $(w.letter); the model has the time (0) and $L letters"))
        elseif w.kind === :product
            (1 <= w.a < i && 1 <= w.b < i) || throw(ArgumentError(
                "word $i is the product of words $(w.a) and $(w.b): each must be an earlier word"))
        elseif w.kind === :nest
            (1 <= w.a < i) || throw(ArgumentError("word $i nests word $(w.a): it must be an earlier word"))
            0 <= w.letter <= L || throw(ArgumentError("word $i reads letter $(w.letter); the model has the time (0) and $L letters"))
        else
            throw(ArgumentError("word $i is of kind :$(w.kind), not :one, :product or :nest"))
        end
    end
    for (i, b) in enumerate(blocks)
        0 <= b.word <= nw || throw(ArgumentError("block $i reads word $(b.word); the model has $nw"))
        length(b.γ) == 2nm || throw(DimensionMismatch("block $i has an exponent of length $(length(b.γ)), not 2 × $nm"))
    end
    return nothing
end
function IdentifiedModel(h, λ, B, Φ, G, μ, A, blocks, coef, words,
        gauge::Integer, substeps::Integer, sampling::Symbol)
    IdentifiedModel(h, λ, B, Φ, G, μ, A, blocks, coef, words,
        zeros(size(Φ, 1), size(A, 3)), Int[], gauge, substeps,
        _sampling(sampling))
end

# The records' sample step: every record's `t` uniform with the step `h` of the first record, and the path's time
# row summing to the sample interval over each interval's columns (a path whose columns do not divide into the intervals
# is refused). Returns `h`, the number every caller read from the first record
# before; throws ArgumentError otherwise. Tolerance: 1e-9 |h| plus a few ulps of the largest time.
function _record_step(records)
    recs = [r for r in records if r !== nothing]
    isempty(recs) && throw(ArgumentError("no records"))
    h = recs[1].t[2] - recs[1].t[1]
    for (i, r) in enumerate(recs)
        t = r.t
        n_int = length(t) - 1
        n_int >= 1 || continue
        tol = 1e-9 * abs(h) + 8 * eps(Float64(maximum(abs, t)))
        dt = maximum(abs(t[k + 1] - t[k] - h) for k in 1:n_int)
        dt <= tol || throw(ArgumentError("record $i: its sample times are not uniform with the step $h of the first record " *
                                         "(off by up to $dt); the identification reads one step for every record"))
        if hasproperty(r, :path)
            # a path that does not divide evenly was let through unchecked
            size(r.path, 2) % n_int == 0 || throw(DimensionMismatch("record $i: its path has $(size(r.path, 2)) columns " *
                "for $n_int sample intervals; they do not divide evenly"))
            s = size(r.path, 2) ÷ n_int
            dp = maximum(abs(sum(real(r.path[1, j]) for j in ((k - 1) * s + 1):(k * s)) - (t[k + 1] - t[k])) for k in 1:n_int)
            dp <= s * tol || throw(ArgumentError("record $i: the path's time row (row 1) does not sum to the sample step " *
                                                 "over each interval (off by up to $dp)"))
        end
    end
    return h
end

# the sampling conventions (CHOICES D2) and their old names
function _sampling(s::Symbol)
    s === :impulse && return :hit
    s === :chapter && return :end
    s in (:hit, :midpoint, :end, :strang) ||
        throw(ArgumentError("sampling = :hit, :midpoint, :end or :strang, not :$s"))
    return s
end

_nm(m::IdentifiedModel) = length(m.λ)
function _with(m::IdentifiedModel; λ = m.λ, B = m.B, Φ = m.Φ,
        G = m.G, μ = m.μ, A = m.A, blocks = m.blocks, coef = m.coef,
        words = m.words, D = m.D)
    IdentifiedModel(
        m.h, λ, B, Φ, G, μ, A, blocks, coef, words, D, m.direct, m.gauge,
        m.substeps, m.sampling)
end

# the input rate ẋ_l at sample k (0-based) under the model's sampling, for the direct term: the increment of the step that acts at
# the sample (`:hit`), else the mean of the two steps' rates around the sample
function _input_rate(path, k, sampling)
    n = size(path, 2)
    L = size(path, 1) - 1
    rate(kk) = view(path, 2:(L + 1), kk + 1) ./ path[1, kk + 1]
    sampling === :hit && return k < n ? rate(k) : zeros(L)
    k == 0 && return rate(0) ./ 2
    k == n && return rate(n - 1) ./ 2
    return (rate(k - 1) .+ rate(k)) ./ 2
end

"""The linear truncation of an identified model: resonant blocks and every further block removed."""
function linear_part(m::IdentifiedModel)
    _with(m; G = zero(m.G), blocks = IdentificationBlock[], coef = Vector{ComplexF64}[])
end

# ───────────────────────────────────────────────────────────────────────────── the free run

function _mono(γ, z)
    (nm = length(z); p = one(ComplexF64);
        for j in 1:nm
            γ[j] > 0 && (p *= z[j]^γ[j])
            γ[nm + j] > 0 && (p *= conj(z[j])^γ[nm + j])
        end; p)
end

# Under `:hit`: word i along the straight path through the jump at sample kk (0-based), as the coefficients c of its polynomial
# c[1] + c[2] s + … in s ∈ [0, 1] (c[1] = the word before the jump; the rates do not act within the jump). A letter moves by s·Δ,
# a nest by Δ_l ∫₀ˢ (its inner word), a product is the product of the polynomials. The rows of the inner words of Z are final.
function _hit_poly(words, Z, path, h, i, kk)
    w = words[i]
    if w.kind === :product
        a = _hit_poly(words, Z, path, h, w.a, kk)
        b = _hit_poly(words, Z, path, h, w.b, kk)
        c = zeros(ComplexF64, length(a) + length(b) - 1)
        for p in eachindex(a), q in eachindex(b)

            c[p + q - 1] += a[p] * b[q]
        end
        return c
    end
    pre = kk == 0 ? 0.0im : Z[i, kk] * exp(w.μ * h)
    Δ = path[1 + w.letter, kk + 1]
    w.kind === :one && return ComplexF64[pre, Δ]
    a = _hit_poly(words, Z, path, h, w.a, kk)
    return vcat(pre, Δ .* a ./ (1:length(a)))
end

# Under `:strang` (option): word i over step kk (0-based) after half a step of decay, along the straight path of the step's
# increments, as the coefficients of its polynomial in s ∈ [0, 1]: `_hit_poly` with the half-decayed value of the sample before.
function _strang_poly(words, Z, path, h, i, kk)
    w = words[i]
    if w.kind === :product
        a = _strang_poly(words, Z, path, h, w.a, kk)
        b = _strang_poly(words, Z, path, h, w.b, kk)
        c = zeros(ComplexF64, length(a) + length(b) - 1)
        for p in eachindex(a), q in eachindex(b)

            c[p + q - 1] += a[p] * b[q]
        end
        return c
    end
    pre = Z[i, kk + 1] * exp(w.μ * h / 2)
    Δ = path[1 + w.letter, kk + 1]
    w.kind === :one && return ComplexF64[pre, Δ]
    a = _strang_poly(words, Z, path, h, w.a, kk)
    return vcat(pre, Δ .* a ./ (1:length(a)))
end

# The kernel words of a record (eq. (7.2), nests and products), words × (n + 1), in the model's sampling convention.
function _word_values(words::Vector{WordSpec}, path, h, sampling)
    sampling = _sampling(sampling)
    n = size(path, 2)
    Z = zeros(ComplexF64, length(words), n + 1)
    isempty(words) && return Z
    if sampling === :strang          # half a step of decay, the increments along the straight path, half a step of decay
        for (i, w) in enumerate(words)
            if w.kind === :product
                Z[i, :] .= view(Z, w.a, :) .* view(Z, w.b, :)
                continue
            end
            e2 = exp(w.μ * h / 2)
            for kk in 0:(n - 1)
                Z[i, kk + 2] = e2 * sum(_strang_poly(words, Z, path, h, i, kk))
            end
        end
        return Z
    end
    for (i, w) in enumerate(words)
        if w.kind === :product
            Z[i, :] .= view(Z, w.a, :) .* view(Z, w.b, :)
            continue
        end
        e = exp(w.μ * h)
        e2 = exp(w.μ * h / 2)
        z = 0.0im
        for k in 0:n
            # the drive of step k: the increment, or for a nest the inner word times it (at the midpoint: the inner word's mean
            # over the step, the midpoint rule)
            # at an impact (`:hit`) every letter jumps along the straight path between the two states, as in the online propagation
            # (Section 5.4; Appendix D.1, An impact as the limit of pulses): a nest jumps by its letter's increment times the
            # integral over s ∈ [0, 1] of its inner word along that path. On a one-letter inner word this is the mean before and
            # after the jump (an increment ΔB gives (ΔB)²/2, eq. (D.2); two letters at one sample take half of Δ₁Δ₂ each); on a longer
            # inner word the integral of its polynomial in s, so that k equal letters jump by Δᵏ/k! and mixed letters share the
            # product of the jumps equally among the orderings
            function inner_at_hit(kk)
                inner = words[w.a]
                post = Z[w.a, kk + 1]
                if inner.kind === :one
                    pre = kk == 0 ? zero(post) : Z[w.a, kk] * exp(inner.μ * h)
                    return (pre + post) / 2
                end
                c = _hit_poly(words, Z, path, h, w.a, kk)
                return sum(c[j] / j for j in eachindex(c))
            end
            drive(kk) = kk < n ?
                        (w.kind === :one ? path[1 + w.letter, kk + 1] :
                         (sampling === :midpoint ? (Z[w.a, kk + 1] + Z[w.a, kk + 2]) / 2 :
                          sampling === :hit ? inner_at_hit(kk) : Z[w.a, kk + 1]) *
                         path[1 + w.letter, kk + 1]) : 0.0
            if sampling === :hit
                z += drive(k)
                Z[i, k + 1] = z
                z *= e
            elseif sampling === :midpoint
                Z[i, k + 1] = z
                z = e * z + e2 * drive(k)
            else
                Z[i, k + 1] = z
                z = e * z + drive(k)
            end
        end
    end
    return Z
end

function _drift!(dz, m, z, Zk)
    @inbounds for j in eachindex(z)
        s = m.λ[j]
        for q in eachindex(z)
            s += m.G[j, q] * abs2(z[q])
        end
        dz[j] = s * z[j]
    end
    for (b, c) in zip(m.blocks, m.coef)
        (b.place === :R && b.letter == 0) || continue
        dz[b.row] += c[1] * _mono(b.γ, z) * (b.word == 0 ? 1.0 : Zk[b.word])
    end
    return dz
end

function _kick!(z, m, dX, Zk)
    any(!iszero, dX) || return z
    zb = copy(z)
    for (b, c) in zip(m.blocks, m.coef)
        (b.place === :R && b.letter > 0) || continue
        z[b.row] += c[1] * _mono(b.γ, zb) * (b.word == 0 ? 1.0 : Zk[b.word]) * dX[b.letter]
    end
    z .+= m.B * dX
    return z
end

function _read!(y, m, z, Zq, Zk)
    fill!(y, 0.0)
    for j in eachindex(z), i in eachindex(y)

        y[i] += 2 * real(m.Φ[i, j] * z[j])
    end
    nq, L = size(Zq)
    for q in 1:nq, l in 1:L, i in eachindex(y)
        y[i] += 2 * real(m.A[i, q, l] * Zq[q, l])
    end
    for (b, c) in zip(m.blocks, m.coef)
        b.place === :W || continue
        f = _mono(b.γ, z) * (b.word == 0 ? 1.0 : Zk[b.word])
        for i in eachindex(y)
            y[i] += 2 * real(c[i] * f)
        end
    end
    return y
end

function _rk4!(z, m, Zk, nsub, hs, k1, k2, k3, k4, zt)
    for _ in 1:nsub
        _drift!(k1, m, z, Zk)
        zt .= z .+ (hs / 2) .* k1
        _drift!(k2, m, zt, Zk)
        zt .= z .+ (hs / 2) .* k2
        _drift!(k3, m, zt, Zk)
        zt .= z .+ hs .* k3
        _drift!(k4, m, zt, Zk)
        z .+= (hs / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return z
end

"""
    simulate(model, path; z0 = nothing, Zw = nothing, blowup = 1e8, zout = nothing, report = false) -> Y or nothing

The free run of eq. (7.3): the identified model integrated along the recorded input `path` only, from rest (`z0 = nothing`)
or from the master state `z0`, never reset from readings. Masters by RK4 with `model.substeps` steps per sample (the words of
the blocks held over a step), words exactly (eq. (7.2)). Returns the readings `N × (n + 1)`, or `nothing` when the run
leaves `|z| < blowup`. `Zw` passes the block words when they are already computed for this path; `zout` (an `n_m × (n + 1)`
matrix) receives the masters at every reading. `report = true` returns `(Y or nothing, step)`, `step` the sample step at
which the run left `|z| < blowup` (`nothing` when it did not). `blowup = 1e8` is a stop no finite run reaches (no derivation
stored: an option); `predict` uses the default.

```julia
y = simulate(model, record.path)
```
"""
function simulate(m::IdentifiedModel, path::AbstractMatrix;
        z0 = nothing, Zw = nothing, blowup::Real = 1e8, zout = nothing, report::Bool = false)
    n = size(path, 2)
    N = size(m.Φ, 1)
    nm = _nm(m)
    nq = length(m.μ)
    L = size(path, 1) - 1
    size(m.B, 2) == L ||
        throw(DimensionMismatch("the model has $(size(m.B, 2)) letters, the path $L"))
    # the model steps with m.h and reads one path column per step; a path at another step is refused
    n > 0 && (dh = maximum(x -> abs(real(x) - m.h), view(path, 1, :))) > 1e-6 * abs(m.h) && throw(ArgumentError(
        "the path's time row (row 1) is not the model's step h = $(m.h) (off by up to $dh); the model steps with h"))
    ZW = Zw === nothing ? _word_values(m.words, path, m.h, m.sampling) : Zw
    z = z0 === nothing ? zeros(ComplexF64, nm) : ComplexF64.(collect(z0))
    Zq = zeros(ComplexF64, nq, L)
    eμ = exp.(m.μ .* m.h)
    Y = zeros(N, n + 1)
    y = zeros(N)
    hs = m.h / m.substeps
    k1, k2, k3, k4, zt = (zeros(ComplexF64, nm) for _ in 1:5)
    dX = zeros(L)
    zero_dX = zeros(L)
    eμ2 = exp.(m.μ .* (m.h / 2))
    hasD = !isempty(m.direct)
    rk!(nsub, Zk) = _rk4!(z, m, Zk, nsub, hs, k1, k2, k3, k4, zt)
    for k in 0:n
        dX .= k < n ? view(path, 2:(L + 1), k + 1) : zero_dX
        Zk = view(ZW, :, k + 1)
        if m.sampling === :hit
            _kick!(z, m, dX, Zk)
            Zq .+= dX'
        end
        _read!(y, m, z, Zq, Zk)
        zout === nothing || (zout[:, k + 1] .= z)                 # the masters at the reading (for the readout solve)
        hasD && (y .+= m.D * _input_rate(path, k, m.sampling))
        Y[:, k + 1] .= y
        k == n && break
        if m.sampling === :midpoint || m.sampling === :strang     # the increment at the midpoint of its step
            h1 = m.substeps ÷ 2
            rk!(h1, Zk)
            _kick!(z, m, dX, Zk)
            rk!(m.substeps - h1, Zk)
            Zq .= eμ .* Zq .+ eμ2 .* dX'
        else
            rk!(m.substeps, Zk)
            Zq .*= eμ
            if m.sampling === :end
                _kick!(z, m, dX, Zk)
                Zq .+= dX'
            end
        end
        (all(isfinite, z) && (nm == 0 || maximum(abs, z) < blowup)) || return report ? (nothing, k + 1) : nothing
    end
    return report ? (Y, nothing) : Y
end

"""
    predict(model::IdentifiedModel, path; readings = nothing, K = 0, weights = nothing, report = false) -> Y

The identified model's prediction of a new input (Section 7.2, The records and the loss): its free run from rest, or with
`readings` and `K > 0` from the starting state identified on the first `K` readings (`least_squares_start`, weights `S`). A run that blows up
(a non-finite master, or one above `1e8`) returns a matrix of `NaN` of the full size, so a loss summed over records
is NaN for it. No warning is given (the identification calls it in its loops); `report = true` returns
`(Y, step)` instead, `step` the sample step at which the run blew up (`nothing` when it did not).
"""
function predict(m::IdentifiedModel, path::AbstractMatrix;
        readings = nothing, K::Integer = 0, weights = nothing, report::Bool = false)
    z0 = (readings === nothing || K == 0) ? nothing :
         _fit_start(
        m, path, readings, K, weights === nothing ? ones(size(readings, 1)) : weights)
    Y, step = simulate(m, path; z0, report = true)
    Y === nothing && (Y = fill(NaN, size(m.Φ, 1), size(path, 2) + 1))
    return report ? (Y, step) : Y
end

# The starting state of eq. (7.3): ẑ(0) = argmin Σ_{k<K} ‖S(y_k − ŷ_k)‖², by `least_squares_start` on (Re z, Im z).
function _fit_start(m, path, Y, K, S; Zw = nothing)
    nm = _nm(m)
    nm == 0 && return nothing
    pK = path[:, 1:(K - 1)]
    ZK = Zw === nothing ? nothing : Zw[:, 1:K]
    sim(x) = simulate(m, pK; z0 = complex.(x[1:nm], x[(nm + 1):end]), Zw = ZK)
    x = least_squares_start(sim, zeros(2nm), Y[:, 1:K]; weights = S)
    return complex.(x[1:nm], x[(nm + 1):end])
end

