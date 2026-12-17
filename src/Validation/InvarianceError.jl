# The invariance residual of a product chart on the full model,
# along a reduced run. It needs the chart's kept fields (`parametrise(…; fields = true)`): the slices x⁽ᵏ⁾(t) are rebuilt
# from the fields and the run's master and factors, the top slice's time derivative from the reduced equations (the master's
# field and the factors' own equations, through the monomial chain: no finite differences), and the model's own operators.

using LinearAlgebra: norm, dot
using Random: AbstractRNG, default_rng
using ..StochasticParametrisationMethod: ModelOperators, linear_mul, force_degree, force_slices, model_load,
                                         model_sensors, letter_state_slices, load_force2,
                                         load_force3, model_dofs, dynamic_stiffness,
                                         release_factorisation!, _direct_part, _direct_mul

# the buffers of one residual evaluation
struct _IRWork
    zm::Vector{ComplexF64}
    dzm::Vector{ComplexF64}
    zdot::Vector{ComplexF64}
    R::Vector{ComplexF64}
    G::Matrix{ComplexF64}
    sl::Vector{Int}
    pdot::Vector{ComplexF64}
    ydot::Vector{ComplexF64}
    arow::Vector{Int}
    a::Vector{ComplexF64}
    md::Vector{ComplexF64}
end
function _IRWork(c::ProductParametrisation)
    nz = size(c.exponents, 1)
    d = length(c.lm)
    nm = length(c.mono_parent)
    na = length(c.rates)
    nc = length(c.fields.cols)
    arow = zeros(Int, na)
    for i in 2:nm
        c.mono_parent[i] == 1 && (arow[c.mono_atom[i]] = i)         # the monomial of one atom: the atom's value
    end
    return _IRWork(zeros(ComplexF64, nz), zeros(ComplexF64, nz),
        zeros(ComplexF64, d), zeros(ComplexF64, d * nz),
        zeros(ComplexF64, d * nz, length(c.drive)), _pc_state_letters(c), zeros(ComplexF64, nm), zeros(
            ComplexF64, na), arow,
        zeros(ComplexF64, nc), zeros(ComplexF64, nc))
end

# the model's nonlinear restoring force at the slices (left-hand-side sign, as the build reads it)
function _ir_force(ops, xs::Vector{Vector{ComplexF64}})
    f = force_slices(ops, [xs, xs]) .+ force_slices(ops, [xs, xs, xs])   # every slice the terms read (any order)
    for d in 4:force_degree(ops)
        f .+= force_slices(ops, fill(xs, d))
    end
    return f
end
# one letter's load at the slices: g⁰ + G¹x + G¹ᵛẋ + G²(x, x) + G³(x, x, x)
function _ir_load(ops, l::Int, xs::Vector{Vector{ComplexF64}})
    u = xs[1]
    v = length(xs) >= 2 ? xs[2] : ComplexF64[]
    g = ComplexF64.(model_load(ops)[:, l]) .+ letter_state_slices(ops, l, xs)
    g2 = load_force2(ops, l, u, u)
    g2 === nothing || (g .+= g2)
    g3 = load_force3(ops, l, u, u, u)
    g3 === nothing || (g .+= g3)
    return g
end

# a singular B_p: the direct part e = Z(Σ_ℓ G_ℓ ẋ_ℓ − [f(…, x⁽ᵖ⁻¹⁾ + e) − f(…, x⁽ᵖ⁻¹⁾)]) of x⁽ᵖ⁻¹⁾ at one state (f affine in e, by iteration)
function _ir_direct(ops, Z, xs::Vector{Vector{ComplexF64}}, x::AbstractVector)
    np = length(xs)
    g = reduce(+, [_ir_load(ops, l, xs) .* x[l] for l in eachindex(x)])
    f0 = _ir_force(ops, xs)
    e = _direct_mul(Z, g)
    δ = Inf
    for _ in 1:50
        ws = copy(xs)
        ws[np] = xs[np] .+ e
        new = _direct_mul(Z, g .- (_ir_force(ops, ws) .- f0))
        δ = norm(new .- e)
        e = new
        δ <= 1.0e-15 * norm(e) && break
    end
    # the iteration converges only while the force's Jacobian on the kernel, times Z, has spectral
    # radius below one; past it the 50th iterate is no direct part at all. Stop instead of returning it (a last change above
    # 1e-6 of the iterate: a slow but converging iteration, ratio 0.7, ends near 2e-8 and passes).
    (all(isfinite, e) && δ <= 1.0e-6 * max(norm(e), norm(_direct_mul(Z, g)))) || throw(ArgumentError(
        "the direct part of the invariance residual does not converge at this state (last change $(δ), size $(norm(e))): " *
        "the force's Jacobian on the kernel of the leading matrix is too large here for the fixed point; take a smaller state"))
    return e
end

# the residual at one state: master z, monomials p (with the atoms' values), the letters' rates x (a vector, one per letter);
# `cplx = true` keeps the complex values (the complexified chart: z and z̄ independent, as MORFE.jl's cloud draws them)
function _ir_point!(w::_IRWork, c::ProductParametrisation, ops, z, p,
        x::AbstractVector; cplx::Bool = false, direct = nothing)
    F = c.fields
    nz = size(c.exponents, 1)
    d = length(c.lm)
    xs = reshape(collect(Float64, x), 1, :)
    _pc_rows!(w.R, c, p)
    if isempty(w.sl)
        _pc_field!(w.zdot, c, z, w.R, xs, 1, w.zm)
    else
        _pc_grows!(w.G, c, p, w.sl)
        _pc_field!(w.zdot, c, z, w.R, w.G, w.sl, xs, 1, w.zm)
    end
    for i in 1:nz                                                    # d/dt z^γ through the master monomials' chain
        pa = c.zmono_parent[i]
        w.dzm[i] = pa == 0 ? zero(ComplexF64) :
                   w.dzm[pa] * z[c.zmono_var[i]] + w.zm[pa] * w.zdot[c.zmono_var[i]]
    end
    for a in eachindex(c.rates)                                     # Ẏ_a = μ_a Y_a + Σ_ℓ D_a^ℓ(p) ẋ_ℓ
        w.ydot[a] = c.rates[a] * p[w.arow[a]] + _pc_force(c, a, p, xs, 1)
    end
    w.pdot[1] = 0
    for i in 2:length(c.mono_parent)                                 # d/dt of each monomial: parent × atom
        pa = c.mono_parent[i]
        at = c.mono_atom[i]
        w.pdot[i] = w.pdot[pa] * p[w.arow[at]] + p[pa] * w.ydot[at]
    end
    for (k, (P, g)) in enumerate(F.cols)
        w.a[k] = w.zm[g] * p[P]
        w.md[k] = w.dzm[g] * p[P] + w.zm[g] * w.pdot[P]
    end
    np = length(F.W)
    re(v) = cplx ? v : real.(v)
    xsl = [ComplexF64.(re(F.W[k] * w.a)) for k in 1:np]             # the slices x⁽⁰⁾ … x⁽ᵖ⁻¹⁾ (real fields)
    (direct === nothing || all(iszero, x)) ||
        (xsl[np] = xsl[np] .+ _ir_direct(ops, direct, xsl, x))   # singular B_p: the load's direct part
    top = re(F.W[np] * w.md)                                         # d/dt x⁽ᵖ⁻¹⁾ from the reduced equations
    gaps = [norm(re(xsl[k + 1]) .- re(F.W[k] * w.md)) for k in 1:(np - 1)]   # x⁽ᵏ⁺¹⁾ − d/dt x⁽ᵏ⁾
    terms = cplx ? Vector{Vector{ComplexF64}}() : Vector{Vector{Float64}}()
    for k in 0:(np - 1)
        push!(terms, re(linear_mul(ops, k, xsl[k + 1])))
    end
    push!(terms, re(linear_mul(ops, np, top)))
    push!(terms, re(_ir_force(ops, xsl)))
    for l in eachindex(x)
        iszero(x[l]) && continue
        push!(terms, -re(_ir_load(ops, l, xsl)) .* x[l])
    end
    r = reduce(+, terms)
    return r, maximum(norm, terms), gaps, re.(xsl)
end

@doc raw"""
    invariance_error_residual(chart, ops, z) -> (; r, scale, gaps, x)
    invariance_error_residual(chart, ops, h, X[, hits::ImpactTrain]; z0 = nothing, every = 1) -> NamedTuple

The invariance residual of the chart on the model it was built from, for a chart built with `fields = true`:
```math
r(t) = \sum_{k<p} B_k x^{(k)} + B_p\,\dot x^{(p-1)} + f(x, \dots) - \sum_\ell G_\ell(x, \dots)\,\dot X_\ell(t),
```
with the slices ``x^{(k)}(t) = \sum W^{(k)}_{\gamma,P}\,z^\gamma P(t)`` rebuilt from the kept fields and ``\dot x^{(p-1)}`` from the
reduced equations (the master's field and the factors' equations; no finite differences); ``f`` the restoring force with the
build's sign. The slice gaps ``x^{(k+1)} - \tfrac{d}{dt}x^{(k)}`` are returned beside it.

The first form evaluates one state with no input (the factors at rest): letter-free, it is MORFE.jl's invariance defect
``\partial_z W^{(p-1)}R`` of the same ``(W, R)``. The second runs [`integrate_product`](@ref MORFETransients.OnlineIntegration.integrate_product) along the rates `X` (as
there; for a Brownian path the rates ``\Delta X/h``) and evaluates every `every` steps. It returns the times `t`, ``\|r\|_2``
(`norm`), ``\|r\|_2 / \max_t`` (largest single force term) (`rel`, with that `scale`), the residual on the sensors (`sensors`,
``S^{\mathsf T}r``), the slice gaps, the rms of `norm` and of `rel` over the record, and at each hit the jump gap
``B_p[x^{(p-1)}] - \sum_\ell G_\ell\Delta_\ell`` relative to ``\|\sum_\ell G_\ell\Delta_\ell\|`` (`jumps`; the load read before the jump).
"""
function invariance_error_residual(c::ProductParametrisation, ops::ModelOperators, z::AbstractVector{<:Number})
    c.fields === nothing &&
        throw(ArgumentError("the chart keeps no fields: build it with parametrise(…; fields = true)"))
    w = _IRWork(c)
    p = zeros(ComplexF64, length(c.mono_parent))
    p[1] = 1
    r, scale, gaps, x = _ir_point!(w, c, ops, ComplexF64.(z), p, zeros(length(c.drive)))
    return (; r, scale, gaps, x)
end

function invariance_error_residual(c::ProductParametrisation, ops::ModelOperators,
        h::Real, X::AbstractVecOrMat{<:Real},
        hits::Union{Nothing, ImpactTrain} = nothing; z0 = nothing, every::Integer = 1)
    c.fields === nothing &&
        throw(ArgumentError("the chart keeps no fields: build it with parametrise(…; fields = true)"))
    xs = X isa AbstractVector ? reshape(X, :, 1) : X
    N = (size(xs, 1) - 1) ÷ 2
    w = _IRWork(c)
    S = model_sensors(ops)
    direct = _direct_part(ops)
    ts = Float64[]
    rn = Float64[]
    sc = Float64[]
    sens = Vector{Vector{Float64}}()
    gp = Vector{Vector{Float64}}()
    function onstep(k, z, p)
        k % every == 0 || return
        r, s, g, _ = _ir_point!(w, c, ops, z, p, view(xs, 2k + 1, :); direct)
        push!(ts, k * h)
        push!(rn, norm(r))
        push!(sc, s)
        push!(sens, transpose(S) * r)
        push!(gp, g)
    end
    jumps = NamedTuple[]
    before = Ref{Any}(nothing)
    pj = zeros(ComplexF64, length(c.mono_parent))
    function monos!(Y)
        pj[1] = 1
        for i in 2:length(c.mono_parent)
            pj[i] = pj[c.mono_parent[i]] * Y[c.mono_atom[i]]
        end
        return pj
    end
    function onjump(k, when, z, Y)
        p = monos!(Y)
        _, _, _, x = _ir_point!(w, c, ops, z, p, zeros(length(c.drive)))
        if when === :before
            before[] = x
        else
            np = length(x)
            Δ = zeros(length(c.drive))
            for (st, l, imp) in zip(hits.steps, hits.letters, hits.impulses)
                st == k && (Δ[l] += imp)
            end
            xb = [ComplexF64.(v) for v in before[]]
            GΔ = reduce(+,
                [real.(_ir_load(ops, l, xb)) .* Δ[l] for l in eachindex(Δ) if !iszero(Δ[l])];
                init = zeros(model_dofs(ops)))
            nG = norm(GΔ)
            if direct !== nothing                                    # singular B_p: x⁽ᵖ⁻²⁾ jumps too, and the forces read the direct part
                eΔ = copy(xb)
                eΔ[np] = xb[np] .+ _ir_direct(ops, direct, xb, Δ)
                GΔ = GΔ .- real.(_ir_force(ops, eΔ) .- _ir_force(ops, xb))
                np >= 2 &&
                    (GΔ = GΔ .- real.(linear_mul(ops, np - 1, ComplexF64.(x[np - 1] .-
                                                                    before[][np - 1]))))
            end
            jg = real.(linear_mul(ops, np, ComplexF64.(x[np] .- before[][np]))) .- GΔ
            push!(jumps, (;
                t = k * h, gap = norm(jg), rel = norm(jg) / max(nG, floatmin())))
        end
    end
    obs = zeros(c.p, N + 1)
    Z = zeros(ComplexF64, length(c.lm), N + 1)
    bad = _pc_run!(obs, Z, c, ProductIntegrationCache(c), h, X, hits, z0;
        onstep, onjump = hits === nothing ? nothing : onjump)
    scale = maximum(sc; init = 0.0)
    rel = rn ./ max(scale, floatmin())
    return (; t = ts, norm = rn, rel, scale,
        sensors = reduce(hcat, sens; init = zeros(size(S, 2), 0)),
        gaps = reduce(hcat, gp; init = zeros(length(c.fields.W) - 1, 0)), rms = sqrt(sum(abs2, rn) /
                                                                                     max(length(rn), 1)),
        rel_rms = sqrt(sum(abs2, rel) / max(length(rel), 1)), jumps, blowup = bad)
end

# the median of real numbers (no Statistics dependency)
function _ir_median(v::AbstractVector{<:Real})
    s = sort(v)
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

@doc raw"""
    invariance_error_cloud(chart, ops; n_samples = 1000, amplitude = 1.0, rng = default_rng(), path_amplitude = nothing,
        z = nothing) -> (; z, force_errors, state_errors, backward, s_bar, s_path, scale)

The validation numbers of MORFE.jl's `invariance_error_convergence` for a product chart with kept fields, on the complexified chart (no real part taken):
- the cloud: every master coordinate drawn as `amplitude * complex(randn(rng), randn(rng))`, coordinate by coordinate and
  sample by sample (all samples first, the paths after), as MORFE.jl's `invariance_error_convergence(model, W, R; r_external, master_amplitude = amplitude, rng)`
  draws them, so the same `rng` gives the same cloud (or the samples given as the columns of `z`);
- `force_errors[k] = ‖E(z_k)‖₂`, ``E = \sum_{k<p} B_k W^{(k)} + B_p\,\partial W^{(p-1)}R + f(W)``, MORFE.jl's defect;
- `state_errors[k] = ‖L(s̄)⁻¹E(z_k)‖₂` with ``\bar s`` the median (real and imaginary parts apart) of ``z^{\mathsf H}R(z)/z^{\mathsf H}z``
  over the cloud, MORFE.jl's installed rule (all master coordinates);
- `backward[k] = ‖E(z_k)‖₂ / (the largest single term)`, the backward error of the main package's metric (a third output).
With `path_amplitude` and a chart with factors, each sample draws a path too: every factor ``Y_a = \rho^{r_a}(\xi + i\eta)``,
``r_a`` its letter count, and every letter rate ``\dot X_\ell = \rho\,\xi``, ``\rho`` = `path_amplitude`; the force residual is
that of the whole equation at ``(z, Y, \dot X)``, and the state error reads the part the path adds, ``E - E(z, 0, 0)``, at the
factor block's own shift ``\bar s_Y`` (the cloud's median of ``Y^{\mathsf H}\dot Y / Y^{\mathsf H}Y``, the factors' equations with the drives)
and the letter-free part at ``\bar s`` (decision C5-1 of RESIDUAL.md).
"""
function invariance_error_cloud(c::ProductParametrisation, ops::ModelOperators;
        n_samples::Integer = 1000, amplitude::Real = 1.0,
        rng::AbstractRNG = default_rng(), path_amplitude = nothing, z = nothing)
    c.fields === nothing &&
        throw(ArgumentError("the chart keeps no fields: build it with parametrise(…; fields = true)"))
    d = length(c.lm)
    na = length(c.rates)
    nl = length(c.drive)
    nm = length(c.mono_parent)
    words = path_amplitude !== nothing && na > 0
    Z = z === nothing ? zeros(ComplexF64, d, n_samples) : Matrix{ComplexF64}(z)
    N = size(Z, 2)
    Ys = zeros(ComplexF64, na, words ? N : 0)
    Xs = zeros(nl, words ? N : 0)
    if z === nothing                                                  # the master cloud first (MORFE.jl's draws), then the paths
        for k in 1:N, j in 1:d

            Z[j, k] = amplitude * complex(randn(rng), randn(rng))
        end
    end
    if words
        for k in 1:N
            for a in 1:na
                Ys[a, k] = Float64(path_amplitude)^c.atom_letters[a] *
                           complex(randn(rng), randn(rng))
            end
            for l in 1:nl
                Xs[l, k] = Float64(path_amplitude) * randn(rng)
            end
        end
    end
    w = _IRWork(c)
    direct = words ? _direct_part(ops) : nothing
    monos(Y) = (p = zeros(ComplexF64, nm); p[1] = 1;
        for i in 2:nm
            p[i] = p[c.mono_parent[i]] * Y[c.mono_atom[i]]
        end; p)
    p0 = monos(zeros(ComplexF64, na))
    x0 = zeros(nl)
    # pass 1: the shifts (the master's quotient on the letter-free field; the factors' on their equations)
    sr = zeros(N)
    si = zeros(N)
    yr = zeros(words ? N : 0)
    yi = zeros(words ? N : 0)
    for k in 1:N
        zk = view(Z, :, k)
        _ir_point!(w, c, ops, zk, p0, x0; cplx = true)
        q = dot(zk, w.zdot) / real(dot(zk, zk))
        sr[k] = real(q)
        si[k] = imag(q)
        if words
            p = monos(view(Ys, :, k))
            _ir_point!(w, c, ops, zk, p, view(Xs, :, k); cplx = true)
            Y = view(Ys, :, k)
            qy = dot(Y, w.ydot) / real(dot(Y, Y))
            yr[k] = real(qy)
            yi[k] = imag(qy)
        end
    end
    s_bar = complex(_ir_median(sr), _ir_median(si))
    s_path = words ? complex(_ir_median(yr), _ir_median(yi)) : nothing
    L0 = dynamic_stiffness(ops, s_bar)
    LY = words ? dynamic_stiffness(ops, s_path) : nothing
    fe = zeros(N)
    se = zeros(N)
    be = zeros(N)
    sc = zeros(N)
    for k in 1:N
        zk = view(Z, :, k)
        E0, s0, _, _ = _ir_point!(w, c, ops, zk, p0, x0; cplx = true)
        if words
            E, s1, _, _ = _ir_point!(
                w, c, ops, zk, monos(view(Ys, :, k)), view(Xs, :, k); cplx = true, direct)
            fe[k] = norm(E)
            sc[k] = s1
            se[k] = norm((L0 \ E0) .+ (LY \ (E .- E0)))
        else
            fe[k] = norm(E0)
            sc[k] = s0
            se[k] = norm(L0 \ E0)
        end
        be[k] = fe[k] / max(sc[k], floatmin())
    end
    release_factorisation!(ops, L0)
    LY === nothing || release_factorisation!(ops, LY)
    return (; z = Z, force_errors = fe, state_errors = se,
        backward = be, s_bar, s_path, scale = sc,
        Y = Ys, X = Xs)
end
