# ---- the native order-p path: the same element in any order p, through the partial sums
# L_j⁺(s) = Σ_{k>j} B_k s^{k−1−j}. τ⁽ᵏ⁾ is the transport of the lower items' slice k. Thesis (3.10), (3.13), (3.7):
#   σ = B_p τ⁽ᵖ⁻¹⁾ − F,  ρ = ψ̂ᵀσ + Σ_{k≤p−2} H_kᵀτ⁽ᵏ⁾  (graph style: the master row),
#   L(s)U = σ − Σ_{j<p} L_j⁺(s)ΦΛʲρ + Σ_{j≤p−2} L_j⁺(s)τ⁽ʲ⁾,  W⁽⁰⁾ = U,  W⁽ᵏ⁺¹⁾ = sW⁽ᵏ⁾ − τ_s⁽ᵏ⁾,  τ_s⁽ᵏ⁾ = τ⁽ᵏ⁾ − ΦΛᵏρ.
# Used for every p since the merge (the p = 2 path `_build_full!` is deleted); the p = 2 top keeps the adjoint basis.
function _dL_mul(ops, λ, x)
    (p = model_order(ops); acc = zeros(ComplexF64, length(x));
        foreach(k -> (acc .+= (k * ComplexF64(λ)^(k - 1)) .* linear_mul(ops, k, x)), 1:p); acc)
end
_lam_pow(B::_PCBuilder, k::Int) = k == 0 ? ones(ComplexF64, length(B.lm)) : B.lm .^ k

_general_check(B::_PCBuilder) = nothing

# the sensor rows of an item given by its slices W and its top derivative x⁽ᵖ⁾ (native order, step 2d)
function _srow_p(B::_PCBuilder, W, top)
    B.allD && return _tdot(B.SC, W[1])
    y = _tdot(B.SK[1], W[1])
    for k in 1:(B.p - 1)
        y .+= _tdot(B.SK[k + 1], W[k + 1])
    end
    any(!iszero, B.SK[end]) && (y .+= _tdot(B.SK[end], top))
    return y
end
# a top-derivative sensor's direct rows for the item: the letters' state parts through B_p⁻ᵀS_top (non-top elements)
function _feed_rows_p!(B::_PCBuilder, E::_PCBlock, P::Int, W)
    (_has_acc(B) && !B.symbolic && !E.top) || return nothing
    for l in eachindex(B.slin)
        B.slin[l] || continue
        x = _tdot(B.MSA, letter_state_slices(B.ops, l, W))
        any(!iszero, x) && (E.feed[(l, P)] = x)
    end
    return nothing
end

function _bordered_solve_p(B::_PCBuilder, s, R, τs, vs)
    n = B.n
    p = B.p
    Bc = reduce(hcat, [_dL_mul(B.ops, s, B.phim[:, v]) for v in vs])                       # L′(s)φ_v
    Cc = reduce(hcat, [sum(ComplexF64(s)^k .* B.MH[k + 1][:, v] for k in 0:(p - 1))
                       for v in vs])   # Σ_k s^k H_k,v
    d = [sum((k == 0 ? zero(ComplexF64) :
              _tdot(B.MH[k + 1][:, v], sum(ComplexF64(s)^(k - 1 - i) .* τs[i + 1]
             for i in 0:(k - 1))))
         for k in 0:(p - 1)) for v in vs]
    A = [dynamic_stiffness_matrix(B.ops, s) sparse(Bc);
         sparse(transpose(Cc)) spzeros(ComplexF64, length(vs), length(vs))]
    x = lu(A) \ vcat(R, d)
    B.nbordered += 1
    B.nsolve += 1
    return x[1:n]
end

function _store_particular_p!(
        B::_PCBuilder, E::_PCBlock, P::Int, s, U::Vector{ComplexF64}, τs)
    p = B.p
    W = Vector{Vector{ComplexF64}}(undef, p)
    W[1] = U
    for k in 1:(p - 1)
        W[k + 1] = s .* W[k] .- τs[k]
    end
    ρU = _tdot(B.MH[1], W[1])                                         # the graph gauge's round-off, removed slice by slice
    for k in 2:p
        ρU .+= _tdot(B.MH[k], W[k])
    end
    for k in 0:(p - 1)
        W[k + 1] .-= B.phim * (_lam_pow(B, k) .* ρU)
    end
    kp = _tdot(B.KH[1], W[1])
    for k in 2:p
        kp .+= _tdot(B.KH[k], W[k])
    end
    E.kproj[P] = kp
    E.out[P] = _srow_p(B, W, s .* W[p] .- τs[p])
    _feed_rows_p!(B, E, P, W)
    (E.top && !B.keep_fields) || _push_item!(B, E, P, W)
    B.nparticular += 1
    return nothing
end

function _build_full_p!(B::_PCBuilder, ie::Int)
    _general_check(B)
    E = B.E[ie]
    n = B.n
    p = B.p
    sg = _sg(B, E.key)
    quad, cub, tra, high = _block_terms(B, ie)
    F = Dict{Int, Vector{ComplexF64}}()
    T = [Dict{Int, Vector{ComplexF64}}() for _ in 1:p]
    acc!(D, P, x) = haskey(D, P) ? (D[P] .+= x) : (D[P] = Vector{ComplexF64}(x))
    _product_forces(B, ie, quad, cub, (P, f) -> acc!(F, P, f); high)
    for t in tra, k in 0:(p - 1)

        acc!(T[k + 1], t.mono, t.coef .* _is(B, t.i1, t.a, k))
    end
    monos = sort!(collect(union(keys(F), keys(T[1]))))
    groups = Dict{ComplexF64, Vector{Any}}()
    gkeys = ComplexF64[]
    z = zeros(ComplexF64, n)
    for P in monos
        τ = [get(T[k + 1], P, z) for k in 0:(p - 1)]
        σ = linear_mul(B.ops, p, τ[p])
        haskey(F, P) && (σ .-= F[P])             # B_p τ⁽ᵖ⁻¹⁾ − F
        ρ = _tdot(B.Mf, σ)
        for k in 0:(p - 2)
            ρ .+= _tdot(B.MH[k + 1], τ[k + 1])
        end
        any(!iszero, ρ) && (E.rho[P] = ρ)
        s = sg + B.mono_rate[P]
        res = _resonant(B, s)
        vs = res ? _master_resonances(B, s) : Int[]
        res && (B.nresonant += 1; isempty(vs) && continue)          # an outer (kernel) resonance: skipped
        τs = [τ[k + 1] .- B.phim * (_lam_pow(B, k) .* ρ) for k in 0:(p - 1)]
        R = copy(σ)
        for j in 0:(p - 1)
            R .-= partial_sum_mul(B.ops, j, s, B.phim * (_lam_pow(B, j) .* ρ))
            j <= p - 2 && (R .+= partial_sum_mul(B.ops, j, s, τ[j + 1]))
        end
        if res
            _store_particular_p!(B, E, P, s, _bordered_solve_p(B, s, R, τs, vs), τs)
            continue
        end
        k = _pc_round(s; shift_digits = B.cache.shift_digits)
        haskey(groups, k) || (groups[k] = []; push!(gkeys, k))
        push!(groups[k], (P, s, R, τs))
    end
    sorted_keys = sort(gkeys; by = x -> (
        round(abs(imag(x)); digits = 6), round(real(x); digits = 6), imag(x)))
    nt = Threads.nthreads()
    for (ik, k) in enumerate(sorted_keys)
        # the next shifts factorised together just before they are solved, a thread's worth at a time (the p = 2 path's
        # scheme, kept at the merge, C4): an element's shifts factorised all at once could pass the cache's budget
        (nt > 1 && (ik - 1) % nt == 0) && _prefactorise!(B.cache, [groups[kk][1][2]
                                 for kk in sorted_keys[ik:min(ik + nt - 1, end)]])
        lst = groups[k]
        s = lst[1][2]
        X = _solve!(B.cache, s, reduce(hcat, [x[3] for x in lst]))
        B.nsolve += length(lst)
        for (c, (P, s, _, τs)) in enumerate(lst)
            _store_particular_p!(B, E, P, s, Vector{ComplexF64}(X[:, c]), τs)
        end
    end
    return E
end

# the top joint degree through the adjoint basis: master rows and kernel shares without a solve (Proposition 2.1, part 1),
# the sensor rows from y_r(s)
function _build_top_adjoint!(B::_PCBuilder, ie::Int)
    E = B.E[ie]
    sg = _sg(B, E.key)
    A = B.basis
    quad, cub, tra, high = haskey(B.terms, ie) ? pop!(B.terms, ie) : _block_terms(B, ie)
    Ar = Dict{Int, Vector{ComplexF64}}()
    Ak = Dict{Int, Vector{ComplexF64}}()
    Ag = Dict{Int, Vector{ComplexF64}}()
    acc!(D, P, x) = haskey(D, P) ? (D[P] .+= x) : (D[P] = Vector{ComplexF64}(x))
    Vt = transpose(A.V)
    # Vᵀ M x and Vᵀ C x: (MV)ᵀx for symmetric operators (the arithmetic of before), (MᵀV)ᵀx otherwise ((MV)ᵀx = VᵀMᵀx
    # gave the top's sensor rows of non-symmetric M or C wrong, test N2 O3's 4.7e-3)
    MVg = B.symmetric ? A.MV : A.MtV
    CVg = B.symmetric ? A.CV : A.CtV
    # an inner resonance at the top is solved in full by the bordered system (gap 2): its full force and transport vectors kept
    inner(P) = (
        s = sg + B.mono_rate[P]; _resonant(B, s) && !isempty(_master_resonances(B, s)))
    Fres = Dict{Int, Vector{ComplexF64}}()
    Tures = Dict{Int, Vector{ComplexF64}}()
    Tvres = Dict{Int, Vector{ComplexF64}}()
    _product_forces(B, ie, quad, cub, (P, f) -> begin
            acc!(Ar, P, .-_tdot(B.Mf, f))
            acc!(Ak, P, .-_tdot(B.Kf, f))
            acc!(Ag, P, .-(Vt * f))
            inner(P) && acc!(Fres, P, f)
        end; high)
    proj = Dict{Tuple{Int, Int}, NTuple{5, Vector{ComplexF64}}}()
    sproj = Dict{Tuple{Int, Int}, NTuple{2, Vector{ComplexF64}}}()
    Su = Dict{Int, Vector{ComplexF64}}()
    Sv = Dict{Int, Vector{ComplexF64}}()
    for t in tra
        key = (t.i1, t.a)
        if !haskey(proj, key)
            u = _iu(B, t.i1, t.a)
            v = _iv(B, t.i1, t.a)
            proj[key] = (
                _tdot(B.Mu, u) .+ _tdot(B.Mv, v), B.E[t.i1].kproj[B.E[t.i1].item_mono[t.a]],
                transpose(MVg) * u, transpose(CVg) * u, transpose(MVg) * v)
            B.allD || (sproj[key] = (_tdot(B.SC, u), _tdot(B.SC, v)))
        end
        am, ak, gu, gc, gv = proj[key]
        s = sg + B.mono_rate[t.mono]
        acc!(Ar, t.mono, t.coef .* am)
        acc!(Ak, t.mono, t.coef .* ak)
        acc!(Ag, t.mono, t.coef .* (gv .+ s .* gu .+ gc))
        if !B.allD                                  # Sᵀτ and Sᵀτ_v: the transport of the items' sensor values
            su, sv = sproj[key]
            acc!(Su, t.mono, t.coef .* su)
            acc!(Sv, t.mono, t.coef .* sv)
        end
        if inner(t.mono)
            acc!(Tures, t.mono, t.coef .* _iu(B, t.i1, t.a))
            acc!(Tvres, t.mono, t.coef .* _iv(B, t.i1, t.a))
        end
    end
    Sφ = B.allD ? zeros(ComplexF64, 0, 0) : transpose(B.SC) * B.phim
    VMφ = transpose(MVg) * B.phim
    VCφ = transpose(CVg) * B.phim
    xs = Dict{ComplexF64, Matrix{ComplexF64}}()
    for P in sort!(collect(keys(Ar)))
        ρ = Ar[P]
        any(!iszero, ρ) && (E.rho[P] = ρ)
        s = sg + B.mono_rate[P]
        if _resonant(B, s)
            B.nresonant += 1
            vs = _master_resonances(B, s)
            isempty(vs) && continue      # an outer (kernel) resonance: skipped, as before
            # the bordered solve on the full right-hand side, as below the top (σ = M τ_v − f, τ the transport of the u items)
            n = B.n
            τ = get(Tures, P, zeros(ComplexF64, n))
            σ = linear_mul(B.ops, 2, get(Tvres, P, zeros(ComplexF64, n))) .-
                get(Fres, P, zeros(ComplexF64, n))
            τs = τ .- B.phim * ρ
            R = σ .- B.Mphim * (B.lm .* ρ) .- s .* (B.Mphim * ρ) .- B.Cphim * ρ .+
                s .* linear_mul(B.ops, 2, τ) .+ linear_mul(B.ops, 1, τ)
            τvs = get(Tvres, P, zeros(ComplexF64, n)) .- B.phim * (B.lm .* ρ)
            _store_particular_p!(
                B, E, P, s, _bordered_solve_p(B, s, R, [τs, τvs], vs), [τs, τvs])
            continue
        end
        E.kproj[P] = Ak[P] ./ (s .- B.klam)
        g = Ag[P] .- VMφ * ((B.lm .+ s) .* ρ) .- VCφ * ρ
        k = _pc_round(s; shift_digits = B.cache.shift_digits)
        X = get!(() -> _adjoint_x(A, s), xs, k)
        y = transpose(X) * g                                            # Sᵀu, every sensor column
        if !B.allD                                                      # Sᵀv = s Sᵀu − Sᵀτ_s; Sᵀa = s Sᵀv − Sᵀτ_v,s
            np_ = length(y)
            z0 = zeros(ComplexF64, np_)
            yv = s .* y .- (get(Su, P, z0) .- Sφ * ρ)
            ya = s .* yv .- (get(Sv, P, z0) .- Sφ * (B.lm .* ρ))
            y = [B.kinds[i] === :displacement ? y[i] :
                 B.kinds[i] === :velocity ? yv[i] : ya[i] for i in 1:np_]
        end
        E.out[P] = y
        B.nparticular += 1
    end
    return E
end

# the atoms of an element: the kernel shares of its driving channel minus the dB parts of its particular monomials
function _make_factors!(B::_PCBuilder, ie::Int)
    E = B.E[ie]
    key = E.key
    r = key[1]
    r >= 1 || return E
    Kn = length(B.klam)
    sg = _sg(B, E.key)
    nl = size(B.gM, 2)
    res = [Dict{Int, Vector{ComplexF64}}() for _ in 1:nl]               # one driving-channel residual per letter
    add!(l, Q, x) = haskey(res[l], Q) ? (res[l][Q] .+= x) :
                    (res[l][Q] = Vector{ComplexF64}(x))
    if r == 1 && _kdeg(key) == 0
        for l in 1:nl
            add!(l, 1, view(B.kB, :, l))
        end
    end
    for v in 1:(2B.m)
        sv = _kslot(B.m, v)
        src = _kbump(Base.setindex(key, r - 1, 1), sv, 1)
        _is_master(src) && continue
        is = get(B.eidx, src, 0)
        is == 0 && continue
        gv = key[sv] + 1
        for (Q, kp) in B.E[is].kproj
            _admissible(B, Q, r) || continue
            for l in 1:nl
                add!(l, Q, (-gv * B.gM[v, l]) .* kp)
            end
        end
    end
    for (P, kp) in collect(E.kproj)
        at = B.mono_atoms[P]
        for k in eachindex(at)
            rest = _mono_without!(B, P, k)
            for l in 1:nl, (Qd, d) in B.factor_drive[at[k]][l]

                Q = _mono_mul!(B, rest, Qd)
                _admissible(B, Q, r) || continue
                add!(l, Q, (-d) .* kp)
            end
        end
    end
    if any(B.slin) || any(x -> x[1] || x[2], B.spoly) || B.direct !== nothing
        gres = [Dict{Int, Vector{ComplexF64}}() for _ in 1:nl]
        gadd!(l, Q, x) = haskey(gres[l], Q) ? (gres[l][Q] .+= x) :
                         (gres[l][Q] = Vector{ComplexF64}(x))
        _state_letter_channel!(B, E, add!, gadd!)
        for l in 1:nl, (Q, x) in gres[l]

            (B.symbolic || any(!iszero, x)) && (E.gam[(l, Q)] = x)
        end
    end
    Qs = [sort!(collect(keys(res[l]))) for l in 1:nl]
    selfconj = _conj_key(E.key) == E.key
    made = Dict{Int, Int}()
    for j in B.levels[r]
        # a dry run decides by structure (any term in the residual), not by its placeholder values, which can cancel: an upper bound
        drive = B.symbolic ?
                [Tuple{Int, ComplexF64}[(Q, one(ComplexF64)) for Q in Qs[l]] for l in 1:nl] :
                [Tuple{Int, ComplexF64}[(Q, res[l][Q][j])
                                        for Q in Qs[l] if !iszero(res[l][Q][j])]
                 for l in 1:nl]
        if all(isempty, drive)
            selfconj || continue
            jc = B.kconj[j]
            any(l -> any(Q -> !iszero(res[l][Q][jc]), Qs[l]), 1:nl) || continue
        end
        a = _new_factor!(B, ie, j, B.klam[j] - sg, r, drive)
        made[j] = a
        (B.symbolic && _kdeg(key) >= 1 &&
         _rate_class(B.klam[j] - sg, B.klam[j], sg) >= 0) &&
            push!(B.screen_r3, (;
                element = _kshow(key, B.m), kernel_entry = j, rate = B.klam[j] - sg))
        push!(E.atoms, a)
        Pa = _mono!(B, [a])
        E.kproj[Pa] = [i == j ? one(ComplexF64) : zero(ComplexF64) for i in 1:Kn]
        Wa = Vector{ComplexF64}[(B.klam[j]^k) .* B.kphi[:, j] for k in 0:(B.p - 1)]
        E.out[Pa] = B.allD ? B.kout[:, j] : _srow_p(B, Wa, (B.klam[j]^B.p) .* B.kphi[:, j])
        _feed_rows_p!(B, E, Pa, Wa)
        (E.top && !B.keep_fields) ||
            (B.symbolic ? _push_item!(E, Pa, _NOVEC, _NOVEC) : _push_item!(B, E, Pa, Wa))
    end
    if selfconj
        for (j, a) in made
            B.factor_conj[a] = get(made, B.kconj[j], 0)
        end
    end
    return E
end

# the letter channel of a letter that multiplies the state, at the element E = (r, γ) (DESIGN.md): the letter's load on the
# chart one letter below, [G_ℓ(W)]_(r−1,γ) — the linear parts on the items of (r − 1, γ) and the quadratic and cubic parts on
# products of items whose keys sum to (r − 1, γ) — split into kernel shares (`add!`: the drive of E's atoms) and master
# shares (`gadd!`: the master rows Γ of the letter channel, exact since the items are in graph gauge); and the transport
# −D_zΨ·Γ of the lower elements' master rows Γ into the kernel shares (the constant part g_M is today's transport)
function _state_letter_channel!(B::_PCBuilder, E::_PCBlock, add!, gadd!)
    key = E.key
    r = key[1]
    nl = size(B.gM, 2)
    Kn = length(B.klam)
    km = Base.setindex(key, r - 1, 1)
    G = Dict{Tuple{Int, Int}, Vector{ComplexF64}}()                     # singular B_p: the letter's whole load G^eff, for its direct part
    function share!(l, P, f)
        B.symbolic ?
        (add!(l, P, ones(ComplexF64, Kn)); gadd!(l, P, ones(ComplexF64, 2B.m))) :
        (add!(l, P, _tdot(B.Kf, f)); gadd!(l, P, _tdot(B.Mf, f)))
        B.direct === nothing ||
            (haskey(G, (l, P)) ? (G[(l, P)] .+= f) : (G[(l, P)] = Vector{ComplexF64}(f)))
        return nothing
    end
    is = get(B.eidx, km, 0)
    if is != 0 && any(B.slin)
        S = B.E[is]
        for a in eachindex(S.item_mono)
            P = S.item_mono[a]
            _admissible(B, P, r) || continue
            for l in 1:nl
                B.slin[l] || continue
                share!(l,
                    P,
                    B.symbolic ? _NOVEC :
                    B.p != 2 ? letter_state_slices(B.ops, l, _islices(B, is, a)) :
                    load_state_part(B.ops, l, _iu(B, is, a), _iv(B, is, a)))
            end
        end
    end
    if any(x -> x[1] || x[2], B.spoly) && r - 1 + _kdeg(key) >= 2
        quad, cub = _product_terms(B, km, r)
        for l in 1:nl
            has2, has3 = B.spoly[l]
            if has2
                for t in quad
                    share!(l,
                        t.mono,
                        B.symbolic ? _NOVEC :
                        t.mult .*
                        load_force2(B.ops, l, _iu(B, t.i1, t.a), _iu(B, t.i2, t.b)))
                end
            end
            if has3
                for t in cub
                    share!(l,
                        t.mono,
                        B.symbolic ? _NOVEC :
                        t.mult .* load_force3(B.ops, l, _iu(B, t.i1, t.a),
                            _iu(B, t.i2, t.b), _iu(B, t.i3, t.c)))
                end
            end
        end
    end
    B.direct === nothing || _direct_channel!(B, E, G, share!)
    for ie2 in B.with_gam
        E2 = B.E[ie2]
        for v in 1:(2B.m)
            sv = _kslot(B.m, v)
            k1 = _kbump(map(-, key, E2.key), sv, 1)              # (r − r₂, γ + e_v − γ₂)
            all(>=(0), k1) || continue
            gv = k1[sv]
            (gv >= 1 && !_is_master(k1)) || continue
            i1 = get(B.eidx, k1, 0)
            (i1 == 0 || !B.E[i1].built) && continue
            E1 = B.E[i1]
            for ((l, P2), Γ) in sort!(collect(E2.gam); by = first)
                cf = gv * Γ[v]
                iszero(cf) && continue
                for (Q1, kp) in sort!(collect(E1.kproj); by = first)
                    Q = _mono_mul!(B, Q1, P2)
                    _admissible(B, Q, r) || continue
                    add!(l, Q, (-cf) .* kp)
                end
            end
        end
    end
    return nothing
end

# a singular B_p (DirectPart.jl): the forces that read the load's direct part of the lower elements, d·f_d(E, W, …, W), are a
# load of the same letter at this element (`share!`, on the load's side: the opposite sign of the element forces); the element's own direct part
# is then Z times its whole load `G` (with the additive load at (1, 0)), and its rows in the sensors that read x⁽ᵖ⁻¹⁾
function _direct_channel!(B::_PCBuilder, E::_PCBlock, G, share!)
    key = E.key
    r = key[1]
    p = B.p
    for id in B.with_direct
        kr = map(-, key, B.E[id].key)
        (all(>=(0), kr) && sum(kr) >= 1) || continue
        others = Tuple{Vector{Tuple{Int, Int}}, Float64, Int}[]         # the other d − 1 items, their multiplicity, their monomial
        i1 = get(B.eidx, kr, 0)
        (i1 != 0 && B.E[i1].built) &&
            append!(others, [([(i1, a)], 1.0, P) for (a, P) in enumerate(B.E[i1].item_mono)])
        quad, cub = _product_terms(B, kr, r)
        append!(others, [([(t.i1, t.a), (t.i2, t.b)], t.mult, t.mono) for t in quad])
        force_degree(B.ops) >= 4 &&
            append!(others, [([(t.i1, t.a), (t.i2, t.b), (t.i3, t.c)], t.mult, t.mono)
                             for t in cub])
        append!(others,
            [(t.slots, t.mult, t.mono)
             for t in _product_terms_high(B, kr, r)
             if length(t.slots) < force_degree(B.ops)])
        for ((l, Pd), e) in sort!(collect(B.E[id].direct); by = first),
            (slots, mult, P2) in others

            P = _mono_mul!(B, Pd, P2)
            _admissible(B, P, r) || continue
            B.symbolic && (share!(l, P, _NOVEC); continue)
            f = (-(length(slots) + 1) * mult) .*
                force_slices(B.ops, vcat([_direct_item(p, e)], [_islices(B, x...)
                                                                for x in slots]))
            any(!iszero, f) && share!(l, P, f)
        end
    end
    if r == 1 && _kdeg(key) == 0
        for (l, g) in enumerate(eachcol(ComplexF64.(model_load(B.ops))))
            haskey(G, (l, 1)) ? (G[(l, 1)] .+= g) : (G[(l, 1)] = Vector{ComplexF64}(g))
        end
    end
    for ((l, P), g) in G
        if B.symbolic
            E.direct[(l, P)] = _NOVEC
            continue
        end
        e = _direct_mul(B.direct, g)
        any(!iszero, e) || continue
        E.direct[(l, P)] = e
        (size(B.ST, 2) == 0 || (r == 1 && _kdeg(key) == 0 && P == 1)) && continue       # the constant part is the plan's feed0
        x = _tdot(B.ST, e)
        any(!iszero, x) &&
            (E.feed[(l, P)] = haskey(E.feed, (l, P)) ? E.feed[(l, P)] .+ x : x)
    end
    return nothing
end

# the conjugate of a built element (no solve, no assembly)
function _mirror!(B::_PCBuilder, ie::Int, ic::Int)
    E = B.E[ie]
    C = B.E[ic]
    r = E.key[1]
    Kn = length(B.klam)
    for a in C.atoms
        drive = [Tuple{Int, ComplexF64}[(_mono_conj!(B, Q), conj(d)) for (Q, d) in dl]
                 for dl in B.factor_drive[a]]
        b = _new_factor!(B, ie, B.kconj[B.atom_mode[a]], conj(B.factor_rate[a]), r, drive)
        B.factor_conj[a] = b
        B.factor_conj[b] = a
        push!(E.atoms, b)
    end
    for (P, x) in C.rho
        E.rho[_mono_conj!(B, P)] = conj.(x[B.cperm])
    end
    for ((l, P), x) in C.gam
        E.gam[(l, _mono_conj!(B, P))] = conj.(x[B.cperm])
    end
    for (P, x) in C.kproj
        E.kproj[_mono_conj!(B, P)] = conj.(x[B.kconj])
    end
    for (P, x) in C.out
        E.out[_mono_conj!(B, P)] = conj.(x)
    end
    for ((l, P), x) in C.feed
        E.feed[(l, _mono_conj!(B, P))] = conj.(x)
    end
    for ((l, P), x) in C.direct
        E.direct[(l, _mono_conj!(B, P))] = conj.(x)
    end
    # lazy conjugates: the mirrored items are C's, conjugated when read (_iu, _iv); C.mirror_of == 0 (C was built, not mirrored)
    for (i, P) in enumerate(C.item_mono)
        Pc = _mono_conj!(B, P)
        push!(E.item_mono, Pc)
        E.item_of[Pc] = i
    end
    E.mirror_of = ic
    B.nmirror += 1
    return E
end

function _finish!(B::_PCBuilder, ie::Int)
    E = B.E[ie]
    E.built = true
    E.top || push!(B.avail, ie)
    isempty(E.rho) || push!(B.with_rho, ie)
    isempty(E.gam) || push!(B.with_gam, ie)
    isempty(E.direct) || push!(B.with_direct, ie)
end

function _build_block!(B::_PCBuilder, ie::Int)
    E = B.E[ie]
    t0 = time()
    f0 = (B.nf2, B.nf3)
    n0 = B.cache.misses
    ic = get(B.eidx, _conj_key(E.key), 0)
    mirrored = ic != ie && B.E[ic].built
    if mirrored
        _mirror!(B, ie, ic)
    else
        B.symbolic ? _count_element!(B, ie) :
        (E.top && !B.keep_fields && B.p == 2) ? _build_top_adjoint!(B, ie) :
        _build_full_p!(B, ie)
        _make_factors!(B, ie)
    end
    _finish!(B, ie)
    foreach(e -> _free_items!(B, e), get(B.free_at, ie, Int[]))
    B.stored += sum((16.0 * sum(length, w; init = 0) for w in E.item_s); init = 0.0)
    push!(B.log,
        (; element = _kshow(E.key, B.m), top = E.top, mirrored,
            atoms = length(E.atoms), particular = length(E.kproj) - length(E.atoms),
            factorisations = B.cache.misses - n0, f2 = B.nf2 - f0[1], f3 = B.nf3 - f0[2], seconds = time() -
                                                                                                    t0,
            stored_GB = B.stored / 1.0e9, cache_GB = B.cache.total / 1.0e9, maxrss_GB = Sys.maxrss() /
                                                                                        1.0e9))
    if B.trace
        x = B.log[end]
        println("parametrise: element ", x.element, x.top ? " (top)" : "",
            x.mirrored ? " (mirrored)" : "", ": ", x.atoms, " atoms, ",
            x.particular, " particular, ", x.factorisations,
            " factorisations, f2 ", x.f2, ", f3 ", x.f3, ", ",
            round(x.seconds; digits = 2), " s; stored vectors ", round(x.stored_GB; digits = 3), " GB, factor cache ",
            round(x.cache_GB; digits = 3), " GB, peak RSS ", round(x.maxrss_GB; digits = 3), " GB; fields ", B.nfield)
        flush(stdout)
    end
    return E
end

# the distinct shifts of the top elements' particular monomials (conjugates merged), from their terms alone
function _top_shifts(B::_PCBuilder, tops)
    S = Dict{ComplexF64, ComplexF64}()
    for ie in tops
        ic = get(B.eidx, _conj_key(B.E[ie].key), 0)
        (ic != 0 && ic < ie) && continue
        sg = _sg(B, B.E[ie].key)
        quad, cub, tra, high = B.terms[ie] = _block_terms(B, ie)
        for P in Iterators.flatten(((t.mono for t in quad), (t.mono for t in cub),
            (t.mono for t in tra), (t.mono for t in high)))
            s = sg + B.mono_rate[P]
            _resonant(B, s) && continue
            k = _pc_round(s; shift_digits = B.cache.shift_digits)
            kc = _pc_round(conj(s); shift_digits = B.cache.shift_digits)
            (haskey(S, k) || haskey(S, kc)) || (S[k] = s)
        end
    end
    return collect(values(S))
end

# the greedy adjoint basis: from the median shift, the exact adjoint at the unsampled shift with the largest residual,
# until every unsampled residual is ≤ tol (a sampled shift is never picked again)
function _grow_adjoint!(B::_PCBuilder, shifts::Vector{ComplexF64}, tol::Real)
    A = _AdjointBasis(B.S, B.n)
    B.basis = A
    B.top_shifts = length(shifts)
    isempty(shifts) && return A
    shifts = sort(shifts; by = x -> (abs(x), real(x), imag(x)))
    if tol <= 0 || !B.symmetric                                         # the exact top: every shift sampled, no residual sweep
        # (non-symmetric operators: always, from L(s)ᵀY = S; the residual sweep reads the symmetric pencil)
        for s in shifts
            Y = B.symmetric ? _solve!(B.cache, s, B.SC) : _solve_t!(B.cache, s, B.SC)
            B.nsolve += size(B.SC, 2)
            _adjoint_add!(A, B.ops, Y, s; symmetric = B.symmetric)
        end
        B.adjoint_residual = 0.0
        return A
    end
    done = falses(length(shifts))
    j = length(shifts) ÷ 2 + 1
    res = fill(Inf, length(shifts))
    while true
        Y = _solve!(B.cache, shifts[j], B.SC)
        B.nsolve += size(B.SC, 2)
        _adjoint_add!(A, B.ops, Y, shifts[j])
        done[j] = true
        res = [_adjoint_residual(A, s) for s in shifts]
        worst = 0.0
        jn = 0
        for i in eachindex(shifts)
            done[i] && continue
            res[i] > worst && (worst = res[i]; jn = i)
        end
        (jn == 0 || worst <= tol || length(A.samples) >= B.adjoint_cap) && break
        j = jn
    end
    B.adjoint_residual = maximum(res[.!done]; init = 0.0)
    (length(A.samples) >= B.adjoint_cap && B.adjoint_residual > tol) &&
        @warn "parametrise: the top's adjoint basis stopped at its cap of $(B.adjoint_cap) samples with the residual " *
              "$(round(B.adjoint_residual; sigdigits = 3)) > adjoint_tol = $tol (raise ProductOptions(adjoint_cap = …))"
    return A
end

