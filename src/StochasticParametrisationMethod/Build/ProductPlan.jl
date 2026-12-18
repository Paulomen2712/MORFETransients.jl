# ---- the plan ------------------------------------------------------------------------------------------------------------

@doc raw"""
    ProductParametrisation

The online plan of a parametrisation in product form (built by [`parametrise`](@ref), stepped by
[`integrate_product`](@ref MORFETransients.OnlineIntegration.integrate_product)). The state is the master ``z`` (one pair, or ``m`` pairs: ``2m`` coordinates) and the **atoms** ``Y_a``, one per ring
element ``(r, \gamma)`` with ``r \ge 1`` letters and kernel eigenvalue ``\lambda_j`` (with a non-zero drive):

```math
dY_a = \mu_a Y_a\, dt + \sum_{\ell} D^\ell_a(Y)\, dB^\ell, \qquad \mu_a = \lambda_j - \lambda_\gamma, \qquad Y_a(0) = 0,
```

one drive ``D^\ell_a`` per letter, a polynomial in atoms with ``r - 1`` letters in all (a constant for ``r = 1``): an atom
collects the free-response words of its element and mode whatever their letters, since they share one rate. Everything
else is algebraic in the atoms: the reduced dynamics ``\dot z = \Lambda z + \sum_\ell g^\ell_M \dot X_\ell +
\sum_\gamma z^\gamma f_\gamma(Y)`` and the sensor
rows ``y = \operatorname{Re}\sum_\gamma z^\gamma c_\gamma(Y)``, with ``f_\gamma``, ``c_\gamma`` polynomials in the atoms
held in unique-monomial form.

# Fields

``m`` master pairs, ``2m`` master coordinates ``z = (z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)``, ``L`` letters.

- `lm`: the master eigenvalues (``2m`` entries); `gM`: the letters' master load shares (``2m \times L``).
- `rates`, `atom_letters`: each atom's rate ``\mu_a`` and letter count ``r``; `atom_element`, `atom_mode`: the element
  ``(r, \gamma)`` the atom belongs to (``\gamma`` over the ``2m`` master coordinates) and its kernel mode ``j``; `levels`: the
  atoms grouped by letter count.
- `drive`: one monomials × atoms matrix per letter, ``D^\ell_a`` in column ``a``.
- `mono_atoms`, `mono_parent`, `mono_atom`, `mono_letters`, `mono_levels`: the monomials in the atoms. Monomial ``i`` is its
  parent times one atom (monomial 1 the constant); `mono_atoms[i]` lists its atoms, `mono_letters` its letter count,
  `mono_levels` the monomials grouped by letter count.
- `exponents`, `zmono_parent`, `zmono_var`: the master monomials ``z^\gamma`` and their evaluation chain (monomial ``i`` is
  monomial `zmono_parent[i]` times ``z`` of index `zmono_var[i]`; parent 0 is the constant).
- `rows`: monomials × ``2m``·master monomials, column ``2m(\gamma - 1) + v``, ``v`` the master coordinate (the reduced
  dynamics' ``f_\gamma``).
- `obs`: monomials × `p`·master monomials, column ``p(\gamma - 1) + s`` for sensor ``s`` (the sensor rows' ``c_\gamma``).
- `grows`: per letter, the master rows of the letters that multiply the state (``\Gamma_\ell(z, t) - g_{M,\ell}``), laid out
  as `rows`.
- `feed0`, `feed`: the acceleration sensors' direct part of the load (sensors × letters; ``0 \times 0`` when there is none)
  and, for the letters that multiply the state, its state-dependent part (per letter, laid out as `obs`).
- `p`: the number of sensors (here ``p`` is not the master order).
- `counts`: atoms, monomials, factorisations, element forces, …, and the seconds spent in factorisations,
  back-substitutions and element forces; `log`: one entry per element.
- `fields`: with `fields = true` in [`parametrise`](@ref), `(; cols, W)`: column ``c`` of `W[k + 1]` is slice ``k`` of the
  coefficient of ``z^\gamma P`` for ``(P, \gamma) =`` `cols[c]`; `nothing` otherwise.
- `truncation`: the orders ``p`` and ``q`` and the rules that chose them (shown with the chart).
"""
struct ProductParametrisation
    lm::Vector{ComplexF64}
    gM::Matrix{ComplexF64}
    rates::Vector{ComplexF64}
    atom_letters::Vector{Int}
    atom_element::Vector{Tuple{Vararg{Int}}}       # (r, γ) of the atom's element, γ over the 2m master coordinates
    atom_mode::Vector{Int}
    levels::Vector{Vector{Int}}
    drive::Vector{SparseMatrixCSC{ComplexF64, Int}}
    mono_atoms::Vector{Vector{Int}}
    mono_parent::Vector{Int}
    mono_atom::Vector{Int}
    mono_letters::Vector{Int}
    mono_levels::Vector{Vector{Int}}
    exponents::Matrix{Int}
    zmono_parent::Vector{Int}
    zmono_var::Vector{Int}
    rows::SparseMatrixCSC{ComplexF64, Int}
    obs::SparseMatrixCSC{ComplexF64, Int}
    grows::Vector{SparseMatrixCSC{ComplexF64, Int}}
    feed0::Matrix{ComplexF64}                       # p × letters: acceleration sensors' direct part S_aᵀM⁻¹g⁰ (0 × 0: none)
    feed::Vector{SparseMatrixCSC{ComplexF64, Int}}  # per letter, as `obs`: S_aᵀM⁻¹(G¹u + G¹ᵛv); both times the letter's rate
    p::Int
    counts::NamedTuple
    log::Vector{NamedTuple}
    fields::Union{Nothing, NamedTuple}             # fields = true: (; cols, W) — column c of W[k + 1] is slice k of the coefficient of
    # z^γ P for (P, γ) = cols[c] (plan monomial, master monomial); nothing otherwise
    truncation::NamedTuple
end

# the kept fields (fields = true): every element's item vectors, one column per (plan monomial P, master monomial z^γ), the
# slices x⁽⁰⁾ = U and x⁽¹⁾ = V (a mirrored element's are its partner's, conjugated); the masters' own items φ_v z_v included
function _pc_fields(B::_PCBuilder, idx, zidx)
    cols = Tuple{Int, Int}[]
    Ws = [Vector{ComplexF64}[] for _ in 1:B.p]
    for (ie, E) in enumerate(B.E), a in eachindex(E.item_mono)

        P = E.item_mono[a]
        haskey(idx, P) || continue
        isempty(_iu(B, ie, a)) && continue
        push!(cols, (idx[P], zidx[_kgamma(E.key, B.m)]))
        for k in 0:(B.p - 1)
            push!(Ws[k + 1], Vector{ComplexF64}(_is(B, ie, a, k)))
        end
    end
    n = B.n
    nc = length(cols)
    W = [nc == 0 ? zeros(ComplexF64, n, 0) : reduce(hcat, Ws[k]) for k in 1:B.p]
    return (; cols, W)
end

function _pc_plan(B::_PCBuilder, truncation::NamedTuple)
    na = length(B.factor_block_index)
    # the monomials the online pass evaluates: those of the drives, master rows and sensor rows, and their parents
    used = Set{Int}([1])
    for d in B.factor_drive, dl in d, (Q, _) in dl
        push!(used, Q)
    end
    for E in B.E, D in (E.rho, E.out)

        for P in keys(D)
            push!(used, P)
        end
    end
    for E in B.E, (_, P) in keys(E.gam)

        push!(used, P)
    end
    for E in B.E, (_, P) in keys(E.feed)

        push!(used, P)
    end
    parent_of(P) = begin
        at = B.mono_atoms[P]
        k = argmax([B.atom_letters[a] for a in at])
        (_mono_without!(B, P, k), at[k])
    end
    stack = collect(used)
    while !isempty(stack)
        P = pop!(stack)
        P == 1 && continue
        pa, _ = parent_of(P)
        pa in used || (push!(used, pa); push!(stack, pa))
    end
    order = sort!(collect(used); by = P -> (
        B.mono_letters[P], length(B.mono_atoms[P]), B.mono_atoms[P]))
    idx = Dict(P => i for (i, P) in enumerate(order))
    nm = length(order)
    mparent = zeros(Int, nm)
    matom = zeros(Int, nm)
    for (i, P) in enumerate(order)
        P == 1 && continue
        pa, a = parent_of(P)
        mparent[i] = idx[pa]
        matom[i] = a
    end
    mlet = [B.mono_letters[P] for P in order]
    mlevels = [findall(==(L), mlet) for L in 1:B.letter_order]
    # drives
    drive = map(1:size(B.gM, 2)) do l
        dr = Int[]
        dc = Int[]
        dv = ComplexF64[]
        for a in 1:na, (Q, d) in B.factor_drive[a][l]

            push!(dr, idx[Q])
            push!(dc, a)
            push!(dv, d)
        end
        sparse(dr, dc, dv, nm, na)
    end
    # master monomials z^γ, |γ| ≤ P, and their chain
    ex = Vector{Int}[]
    m = B.m
    for d in 0:max(B.joint_degree, B.master_order)
        append!(ex, _compositions(d, 2m))
    end
    exps = permutedims(reduce(hcat, ex))
    nz = size(exps, 1)
    zidx = Dict(Tuple(exps[i, :]) => i for i in 1:nz)
    zpar = zeros(Int, nz)
    zvar = zeros(Int, nz)
    for i in 1:nz
        sum(exps[i, :]) == 0 && continue
        v = findfirst(>(0), exps[i, :])
        zpar[i] = zidx[Tuple(exps[i, :] .- (1:2m .== v))]
        zvar[i] = v
    end
    rr = Int[]
    rc = Int[]
    rv = ComplexF64[]
    orr = Int[]
    oc = Int[]
    ov = ComplexF64[]
    p = B.n_sensors
    for E in B.E
        zi = zidx[_kgamma(E.key, m)]
        for (P, x) in E.rho, v in 1:(2m)

            iszero(x[v]) ||
                (push!(rr, idx[P]); push!(rc, 2m * (zi - 1) + v); push!(rv, x[v]))
        end
        for (P, x) in E.out, s in 1:p

            iszero(x[s]) ||
                (push!(orr, idx[P]); push!(oc, p * (zi - 1) + s); push!(ov, x[s]))
        end
    end
    rows = sparse(rr, rc, rv, nm, 2m * nz)
    obs = sparse(orr, oc, ov, nm, p * nz)
    # the master rows of the letter channels (letters that multiply the state): Γ_ℓ(z, t) − g_M,ℓ, column 2(γ − 1) + v
    grows = map(1:size(B.gM, 2)) do l
        gr = Int[]
        gc = Int[]
        gv = ComplexF64[]
        for E in B.E
            zi = zidx[_kgamma(E.key, m)]
            for ((ll, P), x) in E.gam, v in 1:(2m)

                (ll == l && !iszero(x[v])) &&
                    (push!(gr, idx[P]); push!(gc, 2m * (zi - 1) + v); push!(gv, x[v]))
            end
        end
        sparse(gr, gc, gv, nm, 2m * nz)
    end
    # the acceleration sensors' direct part: times the letter's rate at the output time (none: empty)
    feed0 = _has_acc(B) ? transpose(B.MSA) * ComplexF64.(model_load(B.ops)) :
            zeros(ComplexF64, 0, 0)
    if size(B.ST, 2) > 0                            # a singular B_p: the sensors that read x⁽ᵖ⁻¹⁾ read its direct part too
        e0 = transpose(B.ST) * reduce(hcat, [_direct_mul(B.direct, g)
                           for g in eachcol(ComplexF64.(model_load(B.ops)))])
        feed0 = isempty(feed0) ? Matrix{ComplexF64}(e0) : feed0 .+ e0
    end
    feed = !_has_feed(B) ? SparseMatrixCSC{ComplexF64, Int}[] :
           map(1:size(B.gM, 2)) do l
        fr = Int[]
        fc = Int[]
        fv = ComplexF64[]
        for E in B.E
            zi = zidx[_kgamma(E.key, m)]
            for ((ll, P), x) in E.feed, s in 1:p

                (ll == l && !iszero(x[s])) &&
                    (push!(fr, idx[P]); push!(fc, p * (zi - 1) + s); push!(fv, x[s]))
            end
        end
        sparse(fr, fc, fv, nm, p * nz)
    end
    levels = [findall(==(L), B.atom_letters) for L in 1:B.letter_order]
    counts = (; atoms = na, monomials = nm, particular = B.nparticular,
        factorisations = B.cache.misses, solves = B.nsolve, f2 = B.nf2, f3 = B.nf3, fhigh = B.nfh,
        resonant = B.nresonant, bordered = B.nbordered, conjugate_skips = B.nskip,
        mirrored = B.nmirror, top_shifts = B.top_shifts,
        adjoint_samples = B.basis === nothing ? 0 : length(B.basis.samples),
        adjoint_columns = B.basis === nothing ? 0 : size(B.basis.V, 2), adjoint_residual = B.adjoint_residual,
        cache_peak_bytes = B.cache.peak, cache_evicted = B.cache.evicted, cache_hits = B.cache.hits +
                                                                                       B.cache.conj_hits,
        seconds_factorise = B.cache.t_factorise, seconds_solve = B.cache.t_solve, seconds_force = B.t_force)
    # Re μ ≥ 0 was once counted with no tolerance; now growing (Re μ > tol) and neutral (|Re μ| ≤ tol) apart,
    # tol = 1e-9 |λ_j| (the round-off of λ_j − λ_γ is ~1e-16 of the eigenvalues)
    cls = [_rate_class(B.factor_rate[a], B.klam[B.atom_mode[a]], B.klam[B.atom_mode[a]] -
                                                                 B.factor_rate[a])
           for a in eachindex(B.factor_rate)]
    counts = merge(counts, (; growing = count(==(1), cls), neutral = count(==(0), cls)))
    fields = B.keep_fields ? _pc_fields(B, idx, zidx) : nothing
    return ProductParametrisation(
        copy(B.lm), copy(B.gM), copy(B.factor_rate), copy(B.atom_letters),
        Tuple{Vararg{Int}}[_kshow(B.E[e].key, m) for e in B.factor_block_index],
        copy(B.atom_mode), levels, drive, [B.mono_atoms[P] for P in order],
        mparent, matom, mlet, mlevels, exps, zpar, zvar,
        rows, obs, grows, feed0, feed, p, counts, copy(B.log), fields, truncation)
end

# ---- the builder: elements (0, γ) to the master-only order pm, (r ≥ 1, γ) to the joint degree P, letters to q ------------
_masters(master::SpectralPair) = SpectralPair[master]
# any number of master pairs ≥ 1 (the limit of four was the width of the key, now a type parameter); the cost grows
# with the master monomials, C(2m + p, p) at master order p
function _masters(masters::AbstractVector{SpectralPair})
    (length(masters) >= 1 ||
            throw(ArgumentError("at least one master pair; got none"));
        collect(SpectralPair, masters))
end
function _pc_builder(
        @nospecialize(ops::ModelOperators), master, kernel::AbstractVector{SpectralPair},
        joint_degree::Int, master_order::Int, letter_order::Int,
        kernel_levels, adjoint_tol::Real, cache_bytes::Real, symbolic::Bool; trace::Bool = false,
        store::Symbol = :memory, store_dir::AbstractString = tempdir(),
        free_vectors::Bool = false, field_bytes::Real = Inf,
        screen_tol::Real = 0.02, keep_fields::Bool = false, general::Bool = false, bordered_tol::Real = 1.0e-8,
        adjoint_cap::Integer = 400, outer_tol::Real = 1.0e-8, shift_digits::Integer = 10)
    store in (:memory, :disk) ||
        throw(ArgumentError("store must be :memory or :disk; got :$store"))
    keep_fields && (store === :memory && !free_vectors ||
     throw(ArgumentError("fields = true keeps every vector in memory: store = :memory and free_vectors = false")))
    joint_degree >= 1 && master_order >= 1 && letter_order >= 0 ||
        throw(ArgumentError("joint_order and master_order must be ≥ 1, max_load_letters ≥ 0"))
    (letter_order == 0 || master_order >= joint_degree) ||
        throw(ArgumentError("master_order p = $master_order < joint_order q = $joint_degree: a one-letter block of degree q − 1 reads the letter-free blocks of degree q through the master's jump (p = q − 1 drops that term)"))
    n = model_dofs(ops)
    b = model_load(ops)
    S = model_sensors(ops)
    n_sensors = size(S, 2)
    # The projectors onto the master and kernel coordinates are the left modes ψ (ψᵀL(λ) = 0) normalised by ψᵀL′(λ)φ = 1, and
    # their slice shares (shares_p below). Symmetric operators: ψ = φ (the transposed right mode). Otherwise the true left
    # modes (given in the SpectralPair, or computed: left_mode) and the transposed partial sums (for non-symmetric operators).
    sym = _operators_symmetric(ops)
    lft(M::SpectralPair) = sym ? nothing :
                           (M.ψ === nothing ? left_mode(ops, M.λ, M.φ) : M.ψ)
    cnj(ψ) = ψ === nothing ? nothing : conj.(ψ)
    masters = _masters(master)
    mm = length(masters)
    mleft = [lft(M) for M in masters]
    mpairs = vcat([(M.λ, M.φ, mleft[i]) for (i, M) in enumerate(masters)],
        [(conj(M.λ), conj.(M.φ), cnj(mleft[i])) for (i, M) in enumerate(masters)])
    any(_real_mode, masters) &&
        throw(ArgumentError("a master is an oscillating pair (Im λ > 0); a real eigenvalue enters the kernel only"))
    # the kernel entries: a pair gives two (λ, φ, ψ) and (λ̄, φ̄, ψ̄), a real eigenvalue one, its own conjugate (step 2f);
    # kent[i] = the entries of kernel factor i
    kpairs = Tuple{ComplexF64, Vector{ComplexF64}, Union{Nothing, Vector{ComplexF64}}}[]
    kent = Vector{Int}[]
    for k in kernel
        ψ = lft(k)
        push!(kpairs, (k.λ, k.φ, ψ))
        if _real_mode(k)
            push!(kent, [length(kpairs)])
        else
            push!(kpairs, (conj(k.λ), conj.(k.φ), cnj(ψ)))
            push!(kent, [length(kpairs) - 1, length(kpairs)])
        end
    end
    # the general path (native order p): ψ̂ = ψ / ψᵀL′(λ)φ, L′(λ) = Σ_k k B_k λ^{k−1}, and the slice shares
    # H_k = L_k⁺(λ)ᵀψ̂ (thesis (3.7)); for p = 2, H_0 = (C + λM)ᵀψ̂ and H_1 = Mᵀψ̂, the same quantities as `shares`
    pord = model_order(ops)
    gen = true                             # one path: `general` has no effect
    function shares_p(pairs)
        H = [zeros(ComplexF64, n, length(pairs)) for _ in 1:pord]
        Hf = zeros(ComplexF64, n, length(pairs))
        for (i, (λ, φ, ψ)) in enumerate(pairs)
            l = sym ? φ : ψ
            h = l ./ _tdot(l, _dL_mul(ops, λ, φ))
            for k in 0:(pord - 1)
                H[k + 1][:, i] .= sym ? partial_sum_mul(ops, k, λ, h) :
                                  partial_sum_tmul(ops, k, λ, h)
            end
            Hf[:, i] .= h
        end
        return H, Hf
    end
    MH, Mf = shares_p(mpairs)
    KH, Kf = shares_p(kpairs)
    Mu = MH[1]
    Mv = pord >= 2 ? MH[2] : zeros(ComplexF64, n, size(Mf, 2))
    Ku = KH[1]
    Kv = pord >= 2 ? KH[2] : zeros(ComplexF64, n, size(Kf, 2))
    Kn = length(kpairs)
    klam = ComplexF64[x[1] for x in kpairs]
    kphi = Kn == 0 ? zeros(ComplexF64, n, 0) : reduce(hcat, [x[2] for x in kpairs])
    kconj = zeros(Int, Kn)                                          # a pair's entries point to each other, a real entry to itself
    for e in kent
        kconj[e[1]] = e[end]
        kconj[e[end]] = e[1]
    end
    m = length(kernel)
    lev = if kernel_levels === nothing
        [collect(1:m) for _ in 1:letter_order]
    else
        length(kernel_levels) == letter_order ||
            throw(ArgumentError("kernel_levels needs one set per letter level 1:$letter_order"))
        L = [sort!(collect(Int, k)) for k in kernel_levels]
        all(k -> all(in(1:m), k), L) ||
            throw(ArgumentError("kernel_levels: pair indices must lie in 1:$m"))
        all(i -> issubset(L[i + 1], L[i]), 1:(letter_order - 1)) ||
            throw(ArgumentError("kernel_levels must be nested, K₁ ⊇ K₂ ⊇ …"))
        L
    end
    depth = zeros(Int, Kn)
    for (r, K) in enumerate(lev), pr in K, j in kent[pr]
        depth[j] = r
    end
    levels = [sort!([j for pr in K for j in kent[pr]]) for K in lev]
    SC = ComplexF64.(S)
    # the sensor kinds: displacement Sᵀu, velocity Sᵀv, acceleration Sᵀa (a = sv − τ_v per monomial, plus the letters' direct part)
    kinds = model_sensor_kinds(ops)
    allD = all(==(:displacement), kinds)
    mask(kind) = SC .* transpose([k == kind for k in kinds])
    SD, SV, SA = allD ? (SC, zeros(ComplexF64, n, 0), zeros(ComplexF64, n, 0)) :
                 (mask(:displacement), mask(:velocity), mask(:acceleration))
    MSA = zeros(ComplexF64, n, 0)
    # the general path: one mask per slice, the last the top x⁽ᵖ⁾; the letters' direct part through B_p⁻ᵀ S_top (native order, 2d)
    SK = Matrix{ComplexF64}[]
    if gen && !allD
        SK = [SC .* transpose([_kind_slice(k) == i for k in kinds]) for i in 0:pord]
        MSA = any(!iszero, SK[end]) ? ComplexF64.(mass_tsolve(ops, real.(SK[end]))) :
              zeros(ComplexF64, n, 0)
    end
    # a singular leading matrix: the load's direct part in x⁽ᵖ⁻¹⁾, and the sensors that read it (nothing for an invertible one)
    dpart = letter_order == 0 ? nothing : _direct_part(ops)
    ST = dpart === nothing ? zeros(ComplexF64, n, 0) :
         SC .* transpose([_kind_slice(k) == pord - 1 for k in kinds])
    (dpart !== nothing && all(iszero, transpose(ST) * dpart.P)) &&
        (ST = zeros(ComplexF64, n, 0))
    NK = 1 + 2mm                                                     # the width of an element key
    B = _PCBuilder{ModelOperators, NK}(ops, n, joint_degree, letter_order, n_sensors,
        ComplexF64[x[1] for x in mpairs], reduce(hcat, [x[2] for x in mpairs]),
        Mu, Mv, Mf, klam, kphi, Ku, Kv, Kf, _tdot(SC, kphi), kconj, depth,
        reduce(hcat, [linear_mul(ops, 2, x[2]) for x in mpairs]), reduce(
            hcat, [linear_mul(ops, 1, x[2]) for x in mpairs]),
        levels, _tdot(Mf, b), _tdot(Kf, b), S, SC,
        vcat(klam, ComplexF64[x[1] for x in mpairs]),
        _PCBlock{NK}[], Dict{_PCKey{NK}, Int}(), Int[], Int[],
        Int[], Int[], ComplexF64[], Int[], Vector{Vector{Tuple{Int, ComplexF64}}}[], Int[],
        Vector{Int}[], Dict{Vector{Int}, Int}(), ComplexF64[], Int[], Int[], Int[],
        _FactorisationCache(ops, cache_bytes; shift_digits), nothing, 0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0.0,
        NamedTuple[], master_order, symbolic, Set{ComplexF64}(),
        Dict{Tuple{Int, Int}, Int}(), Int[], Dict{Int, _PCTerms}(),
        mm, vcat((mm + 1):(2mm), 1:mm), [letter_linear(ops, l) for l in 1:size(b, 2)],
        [letter_poly(ops, l) for l in 1:size(b, 2)], Int[],
        0.0, trace, (store === :disk && !symbolic) ? _ItemStore(n, store_dir) : nothing,
        Dict{Int, Vector{Int}}(), 0, Float64(field_bytes), 0, Float64(screen_tol), NamedTuple[], NamedTuple[], sym,
        kinds, allD, SD, SV, SA, MSA, 0, 0, keep_fields, model_order(ops), gen, MH,
        KH, SK, Float64(bordered_tol), Int(adjoint_cap), Float64(outer_tol),
        dpart, Int[], ST)
    _mono!(B, Int[])                                                    # monomial 1: the constant
    keys_ = _PCKey{NK}[]
    for d in 1:master_order, γ in _compositions(d, 2mm)                           # the master-only blocks: deterministic MORFE to order p

        push!(keys_, _pckey(0, γ, Val(NK)))
    end
    for r in 1:letter_order, d in 0:(joint_degree - r), γ in _compositions(d, 2mm)            # the word blocks: r + |γ| ≤ q
        push!(keys_, _pckey(r, γ, Val(NK)))
    end
    sort!(keys_; by = k -> (_kdeg(k) + k[1], k[1], ntuple(v -> -k[_kslot(mm, v)], 2mm)...))
    for k in keys_
        push!(B.E, _PCBlock(k, k[1] >= 1 && _kdeg(k) + k[1] == joint_degree))
        B.eidx[k] = length(B.E)
    end
    for v in 1:(2mm)                                                    # the masters' own items: graph style, φ_v z_v
        k = _pckey(0, [i == v ? 1 : 0 for i in 1:(2mm)], Val(NK))
        E = B.E[B.eidx[k]]
        λv, φv = mpairs[v][1], mpairs[v][2]
        Wv = Vector{ComplexF64}[(λv^k) .* φv for k in 0:(pord - 1)]
        _push_item!(E, 1, Wv)
        E.out[1] = _srow_p(B, Wv, (λv^pord) .* φv)
        _feed_rows_p!(B, E, 1, Wv)
        _finish!(B, B.eidx[k])
    end
    order = [B.eidx[k] for k in keys_ if !_is_master(k)]
    lower = [i for i in order if !B.E[i].top]
    tops = [i for i in order if B.E[i].top]
    (free_vectors && !symbolic) && (B.free_at = _free_schedule(B, vcat(lower, tops)))
    for ie in lower
        _build_block!(B, ie)
    end
    if !isempty(tops)
        ta = time()
        symbolic ? (B.top_shifts = length(_top_shifts(B, tops))) :
        (keep_fields || pord != 2) ?
        (B.top_shifts = length(_top_shifts(B, tops)); empty!(B.terms)) :   # fields / p ≠ 2: the top in full below
        _grow_adjoint!(B, _top_shifts(B, tops), adjoint_tol)
        B.trace && (
            println(
                "parametrise: adjoint basis for the top, ", B.top_shifts, " shifts, ",
                B.basis === nothing ? 0 : length(B.basis.samples), " samples, ", round(
                    time() - ta; digits = 2), " s; peak RSS ",
                round(Sys.maxrss() / 1.0e9; digits = 3), " GB");
            flush(stdout))
    end
    for ie in tops
        _build_block!(B, ie)
    end
    return B
end

@doc raw"""
    product_parametrisation_count(ops, master, kernel; joint_order, master_order, max_load_letters, kernel_levels = nothing) -> NamedTuple

The cost of a [`parametrise`](@ref) build counted before building: the builder's own triangular pass with no solve and
no element force, every source monomial taken as present and an atom made wherever its driving residual has a term (an
upper bound: the build drops what vanishes exactly, such as a master row or a drive cancelled by symmetry). Returns the elements,
atoms, distinct shifts below the top joint degree (`factorisations`, conjugates merged), back-substitutions (`solves`),
`f2` and `f3` evaluations, and the top joint degree's distinct shifts (`top_shifts`, read through the adjoint basis).
"""
function product_parametrisation_count(@nospecialize(ops::ModelOperators), master,
        kernel::AbstractVector{SpectralPair}; joint_order::Integer,
        master_order::Integer, max_load_letters::Integer, kernel_levels = nothing,
        screen_tol::Real = 0.02, outer_tol::Real = 1.0e-8)
    B = _pc_builder(ops, master, kernel, Int(joint_order), Int(master_order),
        Int(max_load_letters), kernel_levels, 0.0, 0.0, true;
        screen_tol, outer_tol)
    return (; elements = length(B.E) - 2,
        atoms = length(B.factor_block_index), particular = B.nparticular,
        factorisations = length(B.shiftkeys), solves = B.nsolve,
        f2 = B.nf2, f3 = B.nf3, fhigh = B.nfh, top_shifts = B.top_shifts,
        monomials = length(B.mono_atoms),
        growing = unique(B.screen_r3), near_singular = unique(
            x -> (x.element, round(x.shift; digits = 9)), B.screen_r4),
        outer = B.nresonant - B.nbordered)                              # exact outer resonances (they stop the build)
end
