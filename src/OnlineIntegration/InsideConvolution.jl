# The master inside the convolution: a probe, not a new model. A factor of element
# (r, γ) and kernel eigenvalue λ_j has the rate μ = λ_j − γ·λ_m: it stands for the slave's memory ∫ e^{λ_j(t−s)} z(s)^γ dX(s)
# written as z(t)^γ ∫ e^{μ(t−s)} dX(s), which assumes the master follows its linear decay over the slave's memory. When
# Re μ ≥ 0 the factor alone grows. With the flag, the factor is replaced by Q = z^γ Y integrated with the actual master:
# dQ = λ_j Q dt + z^γ D(Y) dX, and every term z^{γ'} P(Y) that holds the factor is read as z^{γ'−γ} (P/Y) Q.
# The chart's coefficients were solved for the factor form; reading them this way may count an effect twice.

# one term of the rewritten system: target (state index; 0 = the sensor), coefficient, factors (state indices > 0, letters −ℓ)
struct _ICTerm
    target::Int
    coef::ComplexF64
    factors::Vector{Int}
end

struct _InsideSystem
    d::Int
    n::Int
    rate::Vector{ComplexF64}
    drift::Vector{_ICTerm}         # terms without a letter
    input::Vector{_ICTerm}         # terms with one letter factor (−ℓ)
    out::Vector{_ICTerm}           # sensor terms (sensor index in `target`)
    unseparable::Int               # terms that hold a flagged factor without its master monomial (dropped, counted)
    dropped::Vector{NamedTuple}    # those terms: where (:master, :drive, :sensor), row, coefficient, z factors, factors
end

function _inside_system(c::ProductParametrisation, inside::AbstractVector{Bool})
    length(inside) == length(c.rates) ||
        throw(DimensionMismatch("one flag per factor: $(length(c.rates)) factors"))
    isempty(c.feed0) ||
        throw(ArgumentError("the master inside the convolution: acceleration sensors are not supported"))
    d = length(c.lm)
    na = length(c.rates)
    n = d + na
    L = length(c.drive)
    np = c.p
    nz = size(c.exponents, 1)
    zf = [reduce(vcat, [fill(v, c.exponents[i, v]) for v in 1:d]; init = Int[])
          for i in 1:nz]
    pf = Vector{Vector{Int}}(undef, length(c.mono_parent))
    pf[1] = Int[]
    for i in 2:length(c.mono_parent)
        pf[i] = vcat(pf[c.mono_parent[i]], d + c.mono_atom[i])
    end
    γ = [collect(Int, c.atom_element[a][2:end]) for a in 1:na]
    rate = vcat(ComplexF64.(c.lm),
        [inside[a] ? c.rates[a] + sum(γ[a][v] * c.lm[v] for v in 1:d; init = 0.0im) :
         c.rates[a] for a in 1:na])
    bad = Ref(0)
    dropped = NamedTuple[]
    # z factors zs and atom factors as (state indices); a flagged atom takes its master monomial off the z factors
    function rewrite(zs::Vector{Int}, at::Vector{Int}, extra::Vector{Int})
        z = copy(zs)
        for s in at
            a = s - d
            inside[a] || continue
            for v in 1:d, _ in 1:γ[a][v]

                k = findfirst(==(v), z)
                k === nothing && return nothing
                deleteat!(z, k)
            end
        end
        return vcat(z, at, extra)
    end
    drift = _ICTerm[]
    input = _ICTerm[]
    out = _ICTerm[]
    function push_term!(V, t, co, f; kind = :master, zs = Int[], at = Int[])
        if f === nothing
            bad[] += 1
            push!(dropped, (; kind, row = t, coefficient = co, z = zs, factors = at))
        elseif !iszero(co)
            push!(V, _ICTerm(t, co, f))
        end
    end
    for l in 1:L, v in 1:d

        push_term!(input, v, c.gM[v, l], [-l])
    end
    for col in axes(c.rows, 2)
        i = (col - 1) ÷ d + 1
        v = col - (i - 1) * d
        for q in nzrange(c.rows, col)
            push_term!(drift, v, nonzeros(c.rows)[q],
                rewrite(zf[i], pf[rowvals(c.rows)[q]], Int[]);
                zs = zf[i], at = pf[rowvals(c.rows)[q]])
        end
    end
    for l in 1:L
        G = c.grows[l]
        nnz(G) == 0 && continue
        for col in axes(G, 2)
            i = (col - 1) ÷ d + 1
            v = col - (i - 1) * d
            for q in nzrange(G, col)
                push_term!(
                    input, v, nonzeros(G)[q], rewrite(zf[i], pf[rowvals(G)[q]], [-l]);
                    zs = zf[i], at = pf[rowvals(G)[q]])
            end
        end
    end
    for l in 1:L, a in 1:na, q in nzrange(c.drive[l], a)
        # a flagged target: the drive gains the target's master monomial z^γ_a (dQ = λ_j Q + z^γ D(Y) dX)
        zs = inside[a] ? reduce(vcat, [fill(v, γ[a][v]) for v in 1:d]; init = Int[]) : Int[]
        push_term!(input, d + a, nonzeros(c.drive[l])[q],
            rewrite(zs, pf[rowvals(c.drive[l])[q]], [-l]);
            kind = :drive, zs, at = pf[rowvals(c.drive[l])[q]])
    end
    for col in axes(c.obs, 2)
        i = (col - 1) ÷ np + 1
        s = col - (i - 1) * np
        for q in nzrange(c.obs, col)
            push_term!(
                out, s, nonzeros(c.obs)[q], rewrite(zf[i], pf[rowvals(c.obs)[q]], Int[]);
                kind = :sensor, zs = zf[i], at = pf[rowvals(c.obs)[q]])
        end
    end
    return _InsideSystem(d, n, rate, drift, input, out, bad[], dropped)
end

@inline function _ic_prod(f::Vector{Int}, s, u)
    p = one(ComplexF64)
    @inbounds for x in f
        p *= x > 0 ? s[x] : u[-x]
    end
    return p
end

# the field without its diagonal linear part, at state s and letter rates u
function _ic_field!(out, S::_InsideSystem, s, u)
    fill!(out, 0)
    @inbounds for t in S.drift
        out[t.target] += t.coef * _ic_prod(t.factors, s, u)
    end
    @inbounds for t in S.input
        out[t.target] += t.coef * _ic_prod(t.factors, s, u)
    end
    return out
end
# the letter part only (the field of an impulse)
function _ic_jumpfield!(out, S::_InsideSystem, s, w)
    fill!(out, 0)
    @inbounds for t in S.input
        out[t.target] += t.coef * _ic_prod(t.factors, s, w)
    end
    return out
end

@doc raw"""
    integrate_product_inside(chart, h, X[, hits]; inside) -> (; obs, Z, blowup, unseparable, max_factor)

The product chart with the master inside the convolution for the factors flagged in `inside` (one `Bool` per factor of
`chart.rates`; reached also as `integrate_product(chart, h, X[, hits]; inside)`). A flagged factor ``Y_a`` of element
``(r, \gamma)`` and kernel eigenvalue ``\lambda_j`` is replaced by ``Q_a = z^\gamma Y_a`` integrated with the actual master,
``\dot Q_a = \lambda_j Q_a + z^\gamma D_a(Y)\dot X``, and every term ``z^{\gamma'} P(Y)`` that holds it is read as
``z^{\gamma'-\gamma}(P/Y_a)\,Q_a``. Terms that hold a flagged factor without its master monomial cannot be read so; they are
dropped, counted in `unseparable` and listed in `dropped` (where, row, coefficient, master and factor indices).

The rewritten polynomial system is stepped by the integrating-factor RK4 (the diagonal rates exactly, the rest by RK4 on the
three samples per step); a hit is the flow of the letters' part of the field over the impulse (RK4, 16 sub-steps). This is
a different integrator from the chart's own, so with every flag off the run agrees with [`integrate_product`](@ref) to
the step's accuracy, not to the bit (the flag-off path of `integrate_product` itself is the unchanged evaluator).
`max_factor` is the largest factor (or Q) magnitude reached. **A probe**: the coefficients were solved for the factor form.
"""
function integrate_product_inside(
        c::ProductParametrisation, h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing;
        inside::AbstractVector{Bool}, z0 = nothing, blowup::Real = 1.0e8)
    S = _inside_system(c, inside)
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    # the letters' rates are read by letter under @inbounds below, so a column count other than the
    # chart's letters is refused here, as integrate_product refuses it
    size(xs, 2) == length(c.drive) || throw(DimensionMismatch(
        "X has $(size(xs, 2)) column(s); the chart has $(length(c.drive)) load letter(s), one column each"))
    isodd(size(xs, 1)) || throw(ArgumentError(
        "X needs 2N + 1 rows (the letters' rates at t_k and t_k + h/2, k = 0 … N); got $(size(xs, 1))"))
    h > 0 || throw(ArgumentError("h must be positive; got $h"))
    N = (size(xs, 1) - 1) ÷ 2
    n = S.n
    d = S.d
    L = size(xs, 2)
    s = zeros(ComplexF64, n)
    z0 === nothing || (s[1:d] .= z0)
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, d, N + 1)
    eh = exp.(S.rate .* (h / 2))
    ef = exp.(S.rate .* h)
    k1 = similar(s)
    k2 = similar(s)
    k3 = similar(s)
    k4 = similar(s)
    st = similar(s)
    u = zeros(L)
    w = zeros(L)
    sense!(k) = (y = view(obs, :, k); fill!(y, 0.0);
        for t in S.out
            y[t.target] += real(t.coef * _ic_prod(t.factors, s, u))
        end)
    function jump!(imp)
        ns = 16
        hs = 1.0 / ns
        for _ in 1:ns
            _ic_jumpfield!(k1, S, s, imp)
            @. st = s + hs / 2 * k1
            _ic_jumpfield!(k2, S, st, imp)
            @. st = s + hs / 2 * k2
            _ic_jumpfield!(k3, S, st, imp)
            @. st = s + hs * k3
            _ic_jumpfield!(k4, S, st, imp)
            @. s += hs / 6 * (k1 + 2k2 + 2k3 + k4)
        end
    end
    next = 1
    function hits_at!(k)
        hits === nothing && return
        fill!(w, 0.0)
        any_ = false
        while next <= length(hits.steps) && hits.steps[next] == k
            w[hits.letters[next]] += hits.impulses[next]
            next += 1
            any_ = true
        end
        any_ && jump!(w)
    end
    hits_at!(0)
    u .= view(xs, 1, :)
    sense!(1)
    Z[:, 1] .= view(s, 1:d)
    bad = -1
    mf = 0.0
    for k in 1:N
        # integrating-factor RK4: v = e^{−Λτ}s; the stages in s at τ = 0, h/2, h
        u .= view(xs, 2k - 1, :)
        _ic_field!(k1, S, s, u)
        @. st = eh * (s + h / 2 * k1)
        u .= view(xs, 2k, :)
        _ic_field!(k2, S, st, u)
        @. st = eh * s + h / 2 * k2
        _ic_field!(k3, S, st, u)
        @. st = ef * s + h * eh * k3
        u .= view(xs, 2k + 1, :)
        _ic_field!(k4, S, st, u)
        @. s = ef * s + h / 6 * (ef * k1 + 2eh * k2 + 2eh * k3 + k4)
        hits_at!(k)
        mf = max(mf, maximum(abs, view(s, (d + 1):n); init = 0.0))
        u .= view(xs, 2k + 1, :)
        sense!(k + 1)
        Z[:, k + 1] .= view(s, 1:d)
        maximum(abs, view(s, 1:d)) < blowup || (bad = k; break)
    end
    return (; obs, Z, blowup = bad, unseparable = S.unseparable,
        dropped = S.dropped, max_factor = mf)
end

"""
    growing_factors(chart) -> Vector{Bool}

The factors whose rate has a non-negative real part, `real(chart.rates) .>= 0` (the flags of variant 2 of the evening order).
"""
growing_factors(c::ProductParametrisation) = real.(c.rates) .>= 0
"""
    master_factors(chart) -> Vector{Bool}

The factors whose element carries a master monomial, ``\\gamma \\ne 0`` (the flags of variant 3).
"""
function master_factors(c::ProductParametrisation)
    [any(!iszero, c.atom_element[a][2:end]) for a in eachindex(c.rates)]
end
