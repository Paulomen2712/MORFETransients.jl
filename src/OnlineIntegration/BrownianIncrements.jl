# The product chart under Brownian letters with the one-letter factors sampled exactly (generalised to
# multiplying letters and several masters).
#
# A one-letter factor obeys dY = μY dt + Σ_ℓ b_ℓ dB_ℓ with constant drives b: over one step its exact increment
# ξ = Σ_ℓ b_ℓ ∫ e^{μ(h−s)} dB_ℓ(s) is Gaussian and correlated with the step's increments ΔB. Drawing (ΔB, Re ξ, Im ξ) jointly
# removes the stepped scheme's O((μh)²) bias in the factors' variance (rate held at ΔB/h); the higher factors and the master
# are stepped as in `integrate_product` with the rate ΔB/h.

# (e^{s t} − 1)/s without cancellation (Re s may vanish to round-off under mass-proportional damping)
function _pcn_em1(s, t)
    abs(s * t) < 1.0e-4 ? t * (1 + s * t / 2 + (s * t)^2 / 6 + (s * t)^3 / 24) :
    (exp(s * t) - 1) / s
end

@doc raw"""
    BrownianSampler(chart, h; σ = ones(L))

The joint law of one step's Brownian increments ``\Delta B`` (unscaled) and the exact increments of the chart's one-letter
factors under the letters ``\sigma_\ell B_\ell`` (a real Gaussian vector, factorised once): see [`integrate_product_noise`](@ref).

# Fields
- `h`: the step; `σ`: the letters' scales;
- `ia`: the one-letter factors with a constant drive, `nl` the number of letters, `E` the factors' ``e^{\mu h}``;
- `L`: the factor of the joint covariance, ``g = L\varepsilon`` with ``\varepsilon`` standard normal and
  ``g = (\Delta B, \operatorname{Re}\xi, \operatorname{Im}\xi)``.
"""
struct BrownianSampler
    h::Float64
    σ::Vector{Float64}
    ia::Vector{Int}                   # the one-letter factors with a constant drive
    nl::Int
    E::Vector{ComplexF64}             # e^{μ h} of those factors
    L::Matrix{Float64}                # g = L ε, ε standard normal: g = (ΔB, Re ξ, Im ξ)
end

function BrownianSampler(c::ProductParametrisation, h::Real; σ = nothing)
    nl = length(c.drive)
    sg = σ === nothing ? ones(nl) : collect(Float64, σ)
    ia = [a
          for a in eachindex(c.rates)
          if c.atom_letters[a] == 1 &&
        all(l -> all(==(1), rowvals(c.drive[l])[nzrange(c.drive[l], a)]), 1:nl)]
    n1 = length(ia)
    μ = c.rates[ia]
    b = ComplexF64[sg[l] * c.drive[l][1, a] for a in ia, l in 1:nl]                    # drives of σ_ℓ dB_ℓ
    φ(s) = _pcn_em1(s, h)
    Sxx = [sum(b[i, l] * b[j, l] for l in 1:nl) * φ(μ[i] + μ[j]) for i in 1:n1, j in 1:n1]                 # E[ξ_i ξ_j]
    Sxh = [sum(b[i, l] * conj(b[j, l]) for l in 1:nl) * φ(μ[i] + conj(μ[j]))
           for i in 1:n1, j in 1:n1]     # E[ξ_i conj ξ_j]
    SBx = [b[i, l] * φ(μ[i]) for l in 1:nl, i in 1:n1]                                                       # E[ΔB_l ξ_i], ΔB unscaled
    Crr = real.(Sxh .+ Sxx) ./ 2
    Cii = real.(Sxh .- Sxx) ./ 2
    Cri = imag.(Sxx .- Sxh) ./ 2
    Cf = [Matrix(Float64(h) * I, nl, nl) real.(SBx) imag.(SBx);
          transpose(real.(SBx)) Crr Cri; transpose(imag.(SBx)) transpose(Cri) Cii]
    Cf = (Cf .+ transpose(Cf)) ./ 2
    d = sqrt.(max.([Cf[i, i] for i in axes(Cf, 1)], 1.0e-300))                 # factor the correlation matrix (accuracy per component)
    ev = eigen(Cf ./ (d * transpose(d)))
    L = Diagonal(d) * ev.vectors * Diagonal(sqrt.(max.(ev.values, 0.0)))
    return BrownianSampler(Float64(h), sg, ia, nl, exp.(μ .* h), Matrix(L))
end

@doc raw"""
    integrate_product_noise(chart, h, N, rng; σ = ones(L), z0 = nothing, sampler = nothing)
        -> (; obs, Z, dB)

One path of `N` steps of `h` under independent Brownian letters ``\sigma_\ell B_\ell`` (Stratonovich), drawn here from `rng`.
The one-letter factors with constant drives take their exact increment over each step, drawn jointly with
the step's increments ``\Delta B`` (a [`BrownianSampler`](@ref), made once per `h` and reusable through `sampler`); the
other factors and the master are stepped as in [`integrate_product`](@ref) with the rate held at ``\sigma\Delta B/h``. Returns the sensors, the master and the
increments `dB` (`N × L`, unscaled) for driving a reference with the same path, and the factors `Y` at the end.
"""
integrate_product_noise(c::ProductParametrisation, h::Real, N::Integer, rng; σ = nothing,
    z0 = nothing, sampler = nothing) = _propagate_product_chart_noise(
    c, h, N, rng; σ, z0, sampler, exact = true)

# internal: `exact = false` steps every factor (the plain scheme on the same increments, for comparisons)
function _propagate_product_chart_noise(c::ProductParametrisation, h::Real, N::Integer,
        rng; σ = nothing, z0 = nothing, exact::Bool = true,
        sampler = nothing)
    nl = length(c.drive)
    # an acceleration sensor reads the letters' own rate (the direct part, `feed0`), which a
    # Brownian letter does not have; integrate_product adds it, this run would leave it out without a word: refused
    isempty(c.feed0) || throw(ArgumentError(
        "integrate_product_noise: the chart has acceleration sensors, whose direct part reads the letters' rate; a Brownian " *
        "letter has none. Build the chart with displacement or velocity sensors, or run integrate_product on a sampled path"))
    sg = σ === nothing ? ones(nl) : collect(Float64, σ)
    ns = sampler === nothing ? BrownianSampler(c, h; σ = sg) : sampler
    (ns.h == h && ns.σ == sg) ||
        throw(ArgumentError("the sampler was made for h = $(ns.h), σ = $(ns.σ)"))
    cache = ProductIntegrationCache(c)
    E, w, v, _ = _pc_weights!(cache, c, h)
    Y0, Ym, Y1 = cache.Y
    p0, pm, p1 = cache.p
    f0, fm, f1 = cache.f
    R0, Rm, R1 = cache.R
    G0, Gm, G1 = cache.G
    sl = cache.sl
    st = !isempty(sl)
    zm = cache.zm
    z = cache.z
    zt = cache.stage
    k1, k2, k3, k4 = cache.k
    foreach(A -> fill!(A, zero(ComplexF64)), (Y0, p0))
    p0[1] = 1
    pm[1] = 1
    p1[1] = 1
    _pc_check_z0(c, z0)
    z0 === nothing ? fill!(z, zero(ComplexF64)) : copyto!(z, z0)
    n1 = length(ns.ia)
    pos = Dict(a => i for (i, a) in enumerate(ns.ia))
    xs = zeros(3, nl)
    dBs = zeros(N, nl)
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, length(z), N + 1)
    for L in eachindex(c.levels)
        _pc_monomials!(p0, c, Y0, L)
    end
    obs[:, 1] .= _pc_observe!(cache.y, c, z, p0, zm)
    Z[:, 1] .= z
    for k in 1:N
        g = ns.L * randn(rng, nl + 2n1)
        for l in 1:nl
            dBs[k, l] = g[l]
            for j in 1:3
                xs[j, l] = sg[l] * g[l] / h
            end
        end
        for L in eachindex(c.levels)
            @inbounds for a in c.levels[L]
                f0[a] = _pc_force(c, a, p0, xs, 1)
                fm[a] = _pc_force(c, a, pm, xs, 2)
                f1[a] = _pc_force(c, a, p1, xs, 3)
                y0 = Y0[a]
                Ym[a] = E[2, a] * y0 + v[1, a] * f0[a] + v[2, a] * fm[a] + v[3, a] * f1[a]
                Y1[a] = E[1, a] * y0 + w[1, a] * f0[a] + w[2, a] * fm[a] + w[3, a] * f1[a]
                if exact && haskey(pos, a)                       # the exact increment, scaled per letter through the sampler's drives
                    i = pos[a]
                    Y1[a] = ns.E[i] * y0 + complex(g[nl + i], g[nl + n1 + i])
                end
            end
            _pc_monomials!(pm, c, Ym, L)
            _pc_monomials!(p1, c, Y1, L)
        end
        _pc_rows!(R0, c, p0)
        _pc_rows!(Rm, c, pm)
        _pc_rows!(R1, c, p1)
        if st
            _pc_grows!(G0, c, p0, sl)
            _pc_grows!(Gm, c, pm, sl)
            _pc_grows!(G1, c, p1, sl)
            _pc_field!(k1, c, z, R0, G0, sl, xs, 1, zm)
            zt .= z .+ h / 2 .* k1
            _pc_field!(k2, c, zt, Rm, Gm, sl, xs, 2, zm)
            zt .= z .+ h / 2 .* k2
            _pc_field!(k3, c, zt, Rm, Gm, sl, xs, 2, zm)
            zt .= z .+ h .* k3
            _pc_field!(k4, c, zt, R1, G1, sl, xs, 3, zm)
        else
            _pc_field!(k1, c, z, R0, xs, 1, zm)
            zt .= z .+ h / 2 .* k1
            _pc_field!(k2, c, zt, Rm, xs, 2, zm)
            zt .= z .+ h / 2 .* k2
            _pc_field!(k3, c, zt, Rm, xs, 2, zm)
            zt .= z .+ h .* k3
            _pc_field!(k4, c, zt, R1, xs, 3, zm)
        end
        z .+= h / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
        Y0, Y1 = Y1, Y0
        p0, p1 = p1, p0
        obs[:, k + 1] .= _pc_observe!(cache.y, c, z, p0, zm)
        Z[:, k + 1] .= z
    end
    return (; obs, Z, dB = dBs, Y = copy(Y0))
end
