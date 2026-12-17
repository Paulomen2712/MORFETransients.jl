# ---- the time-channel source terms of one element (symbolic: items and monomials, no vector) --------------------------
# (the term types _PCQuad, _PCCubic, _PCTransport are defined before the builder state, which caches them)

function _block_terms(B::_PCBuilder, ie::Int)
    key = B.E[ie].key
    quad, cub = _product_terms(B, key, key[1])
    tra = _PCTransport[]
    av = B.avail
    _block_transport!(tra, B, key, av)
    return quad, cub, tra, _product_terms_high(B, key, key[1])
end

# the products of d = 4 … force_degree(ops) lower items whose keys sum to `key` (none for operators of degree 3: no term and
# no monomial is formed), as multisets: element positions in `avail` and items nondecreasing, the partial key sum bounded by
# the key, admissible monomials at `radm` letters; multiplicity d!/Π(repeats!)
function _product_terms_high(B::_PCBuilder, key::_PCKey, radm::Int)
    high = _PCMulti[]
    D = force_degree(B.ops)
    D <= 3 && return high
    av = B.avail
    nk = length(key)
    for d in 4:D
        xs = zeros(Int, d)
        sl = Vector{Tuple{Int, Int}}(undef, d)
        function items!(k, P)
            if k > d
                _admissible(B, P, radm) || return
                c = 1
                m = factorial(d) * 1.0
                for j in 2:(d + 1)
                    if j <= d && sl[j] == sl[j - 1]
                        c += 1
                    else
                        m /= factorial(c)
                        c = 1
                    end
                end
                push!(high, _PCMulti(copy(sl), m, P))
                return
            end
            i = av[xs[k]]
            mk = B.E[i].item_mono
            a0 = (k > 1 && xs[k] == xs[k - 1]) ? sl[k - 1][2] : 1
            for a in a0:length(mk)
                Q = _mono_mul!(B, P, mk[a])
                _admissible(B, Q, radm) || continue
                sl[k] = (i, a)
                items!(k + 1, Q)
            end
        end
        function elements!(k, x0, ks)
            if k > d
                ks == key && items!(1, 1)
                return
            end
            for x in x0:length(av)
                kn = map(+, ks, B.E[av[x]].key)
                all(j -> kn[j] <= key[j], 1:nk) || continue
                xs[k] = x
                elements!(k + 1, x, kn)
            end
        end
        elements!(1, 1, ntuple(_ -> 0, nk))
    end
    return high
end

# the products of two and of three lower items whose keys sum to `key`, monomials admissible at `radm` letters
function _product_terms(B::_PCBuilder, key::_PCKey, radm::Int)
    quad = _PCQuad[]
    cub = _PCCubic[]
    av = B.avail
    for (x, i1) in enumerate(av), i2 in view(av, x:length(av))

        k1 = B.E[i1].key
        k2 = B.E[i2].key
        map(+, k1, k2) == key || continue
        m1 = B.E[i1].item_mono
        m2 = B.E[i2].item_mono
        for a in eachindex(m1), b in (i1 == i2 ? (a:length(m2)) : eachindex(m2))

            P = _mono_mul!(B, m1[a], m2[b])
            _admissible(B, P, radm) || continue
            push!(quad, _PCQuad(i1, a, i2, b, (i1 == i2 && a == b) ? 1.0 : 2.0, P))
        end
    end
    for (x1, i1) in enumerate(av), x2 in x1:length(av), x3 in x2:length(av)
        i2 = av[x2]
        i3 = av[x3]
        k1 = B.E[i1].key
        k2 = B.E[i2].key
        k3 = B.E[i3].key
        map(+, k1, k2, k3) == key || continue
        m1 = B.E[i1].item_mono
        m2 = B.E[i2].item_mono
        m3 = B.E[i3].item_mono
        for a in eachindex(m1), b in (i2 == i1 ? (a:length(m2)) : eachindex(m2)),
            c in (i3 == i2 ? (b:length(m3)) : eachindex(m3))
            P = _mono_mul!(B, _mono_mul!(B, m1[a], m2[b]), m3[c])
            _admissible(B, P, radm) || continue
            s1 = (i1, a)
            s2 = (i2, b)
            s3 = (i3, c)
            mult = (s1 == s2 == s3) ? 1.0 : (s1 == s2 || s2 == s3 || s1 == s3) ? 3.0 : 6.0
            push!(cub, _PCCubic(i1, a, i2, b, i3, c, mult, P))
        end
    end
    return quad, cub
end

# the transport terms −D_zΨ f of an element (r, γ): lower items times the master rows of the time channel
function _block_transport!(tra, B::_PCBuilder, key::_PCKey, av)
    r = key[1]
    for i1 in av
        k1 = B.E[i1].key
        _is_master(k1) && continue
        for i2 in B.with_rho, v in 1:(2B.m)

            k2 = B.E[i2].key
            sv = _kslot(B.m, v)
            gv = k1[sv]
            (gv >= 1 && k1[1] + k2[1] == r) || continue
            map(+, k1, k2) == _kbump(key, sv, 1) || continue
            m1 = B.E[i1].item_mono
            for (P2, ρ2) in sort!(collect(B.E[i2].rho); by = first)
                cf = gv * ρ2[v]
                iszero(cf) && continue
                _admissible(B, P2, r) || continue
                for a in eachindex(m1)
                    P = _mono_mul!(B, m1[a], P2)
                    _admissible(B, P, r) || continue
                    push!(tra, _PCTransport(i1, a, -cf, P))
                end
            end
        end
    end
    return tra
end

# the conjugate of an item (element, item) — (0, 0) when it is not stored
function _item_conj(B::_PCBuilder, i::Int, a::Int)
    ic = get(B.eidx, _conj_key(B.E[i].key), 0)
    ic == 0 && return (0, 0)
    pc = _mono_conj!(B, B.E[i].item_mono[a])
    pc == 0 && return (0, 0)
    ac = get(B.E[ic].item_of, pc, 0)
    return ac == 0 ? (0, 0) : (ic, ac)
end

# inside a self-conjugate element: 0 = assemble alone, 1 = assemble and add the conjugate, −1 = skip (the partner does it)
function _conj_role(B::_PCBuilder, slots)
    cs = [_item_conj(B, s...) for s in slots]
    any(c -> c == (0, 0), cs) && return 0
    a = sort(collect(slots))
    b = sort(cs)
    return b < a ? -1 : b > a ? 1 : 0
end

# ---- one element -------------------------------------------------------------------------------------------------------
# products of items through the element forces, as (monomial, force) pairs, conjugate partners included
function _product_forces(
        B::_PCBuilder, ie::Int, quad, cub, sink!; high::Vector{_PCMulti} = _PCMulti[])
    _product_forces23(B, ie, quad, cub, sink!)
    isempty(high) || _product_forces_high(B, ie, high, sink!)
    return nothing
end

# the products of d ≥ 4 items (after the quadratic and cubic ones, whose sums are untouched), one at a time
function _product_forces_high(B::_PCBuilder, ie::Int, high, sink!)
    selfconj = _conj_key(B.E[ie].key) == B.E[ie].key
    vel = velocity_forces(B.ops)
    t0 = time_ns()
    for t in high
        role = selfconj ? _conj_role(B, Tuple(t.slots)) : 0
        role < 0 && (B.nskip += 1; continue)
        B.nfh += 1
        us = [_iu(B, x...) for x in t.slots]
        f = B.p != 2 ? t.mult .* force_slices(B.ops, [_islices(B, x...) for x in t.slots]) :
            t.mult .* (vel ? force_n_items(B.ops, us, [_iv(B, x...) for x in t.slots]) :
             force_n(B.ops, us))
        sink!(t.mono, f)
        role > 0 && sink!(_mono_conj!(B, t.mono), conj.(f))
    end
    B.t_force += (time_ns() - t0) / 1.0e9
    return nothing
end

function _product_forces23(B::_PCBuilder, ie::Int, quad, cub, sink!)
    selfconj = _conj_key(B.E[ie].key) == B.E[ie].key
    # which products to assemble (and whether their conjugate is added), in the terms' order
    jobs = Tuple{Bool, Int, Int}[]                                    # (cubic?, term, role)
    for (k, t) in enumerate(quad)
        role = selfconj ? _conj_role(B, ((t.i1, t.a), (t.i2, t.b))) : 0
        role < 0 ? (B.nskip += 1) : (push!(jobs, (false, k, role)); B.nf2 += 1)
    end
    for (k, t) in enumerate(cub)
        role = selfconj ? _conj_role(B, ((t.i1, t.a), (t.i2, t.b), (t.i3, t.c))) : 0
        role < 0 ? (B.nskip += 1) : (push!(jobs, (true, k, role)); B.nf3 += 1)
    end
    vel = velocity_forces(B.ops)
    (force_fields(B.ops) && !vel) &&
        return _product_forces_fields(B, jobs, quad, cub, sink!)
    # the element forces: independent of each other, evaluated a thread's worth at a time (on several threads when the operators
    # allow it) and accumulated in the terms' order right after, so that the sums are those of one at a time and no more than
    # a thread's worth of force vectors is held at once
    par = Threads.nthreads() > 1 && threadsafe_operators(B.ops)
    nt = par ? Threads.nthreads() : 1
    Fs = Vector{Vector{ComplexF64}}(undef, nt)
    function evaluate(c, i)
        cubic, k, _ = jobs[i]
        if B.p != 2                                                     # native order p ≠ 2: every slice the terms read (step 2e)
            t = cubic ? cub[k] : quad[k]
            slots = cubic ? ((t.i1, t.a), (t.i2, t.b), (t.i3, t.c)) :
                    ((t.i1, t.a), (t.i2, t.b))
            Fs[c] = t.mult .* force_slices(B.ops, [_islices(B, x...) for x in slots])
            return
        end
        Fs[c] = if cubic
            t = cub[k]
            t.mult .* (vel ?
             force3_items(B.ops, _iu(B, t.i1, t.a), _iv(B, t.i1, t.a),
                _iu(B, t.i2, t.b), _iv(B, t.i2, t.b),
                _iu(B, t.i3, t.c), _iv(B, t.i3, t.c)) :
             force3(B.ops, _iu(B, t.i1, t.a), _iu(B, t.i2, t.b), _iu(B, t.i3, t.c)))
        else
            t = quad[k]
            t.mult .* (vel ?
             force2_items(B.ops, _iu(B, t.i1, t.a), _iv(B, t.i1, t.a),
                _iu(B, t.i2, t.b), _iv(B, t.i2, t.b)) :
             force2(B.ops, _iu(B, t.i1, t.a), _iu(B, t.i2, t.b)))
        end
    end
    for chunk in Iterators.partition(eachindex(jobs), nt)
        t0 = time_ns()
        if par && length(chunk) > 1
            _one_blas_thread() do
                Threads.@threads for c in eachindex(chunk)
                    evaluate(c, chunk[c])
                end
            end
        else
            for (c, i) in enumerate(chunk)
                evaluate(c, i)
            end
        end
        B.t_force += (time_ns() - t0) / 1.0e9
        for (c, i) in enumerate(chunk)
            cubic, k, role = jobs[i]
            mono = cubic ? cub[k].mono : quad[k].mono
            sink!(mono, Fs[c])
            role > 0 && sink!(_mono_conj!(B, mono), conj.(Fs[c]))
        end
    end
end

# the same through the operators' field form (`force_fields`): the field of every item the element reads, once; the products
# grouped by monomial (and by whether their conjugate is added), their integrands summed at the field level, and one
# assembly per group — a thread's worth of groups at a time (on several threads when the operators allow it), handed to the
# sink in the groups' order
function _product_forces_fields(B::_PCBuilder, jobs, quad, cub, sink!)
    t0 = time_ns()
    groups = Dict{Tuple{Int, Bool}, Vector{Int}}()
    gkeys = Tuple{Int, Bool}[]
    fields = Dict{Tuple{Int, Int}, Vector{ComplexF64}}()
    budgeted = isfinite(B.field_budget)
    fld!(i, a) = haskey(fields, (i, a)) ||
                 (fields[(i, a)] = force_field(B.ops, _iu(B, i, a)); B.nfield += 1)
    slots(j) = (cj = jobs[j];
        cj[1] ? (t = cub[cj[2]]; ((t.i1, t.a), (t.i2, t.b), (t.i3, t.c))) :
        (t = quad[cj[2]]; ((t.i1, t.a), (t.i2, t.b))))
    for (j, (cubic, k, role)) in enumerate(jobs)
        budgeted || foreach(x -> fld!(x...), slots(j))
        key = (cubic ? cub[k].mono : quad[k].mono, role > 0)
        haskey(groups, key) || (groups[key] = Int[]; push!(gkeys, key))
        push!(groups[key], j)
    end
    # a byte budget: the fields a chunk of groups reads computed before it, the least recently used others dropped after
    lastuse = Dict{Tuple{Int, Int}, Int}()
    tick = 0
    held = 0.0
    function ensure!(chunk)
        need = Set{Tuple{Int, Int}}()
        for g in chunk, j in groups[gkeys[g]], x in slots(j)
            push!(need, x)
        end
        for x in need
            if !haskey(fields, x)
                fld!(x...)
                held += 16.0 * length(fields[x])
            end
            tick += 1
            lastuse[x] = tick
        end
        while held > B.field_budget && length(fields) > length(need)
            old = nothing
            ot = typemax(Int)
            for (x, tu) in lastuse
                (tu < ot && !(x in need)) && (old = x; ot = tu)
            end
            old === nothing && break
            held -= 16.0 * length(fields[old])
            delete!(fields, old)
            delete!(lastuse, old)
        end
    end
    B.t_force += (time_ns() - t0) / 1.0e9
    par = Threads.nthreads() > 1 && threadsafe_operators(B.ops)
    nt = par ? Threads.nthreads() : 1
    acc = [field_zeros(B.ops) for _ in 1:nt]
    out = Vector{Vector{ComplexF64}}(undef, nt)
    function evaluate(c, g)
        T = acc[c]
        fill!(T, zero(ComplexF64))
        for j in groups[gkeys[g]]
            cubic, k, _ = jobs[j]
            if cubic
                t = cub[k]
                force3_field!(T, B.ops, fields[(t.i1, t.a)],
                    fields[(t.i2, t.b)], fields[(t.i3, t.c)], t.mult)
            else
                t = quad[k]
                force2_field!(T, B.ops, fields[(t.i1, t.a)], fields[(t.i2, t.b)], t.mult)
            end
        end
        out[c] = force_assemble(B.ops, T)
    end
    for chunk in Iterators.partition(eachindex(gkeys), nt)
        t1 = time_ns()
        budgeted && ensure!(chunk)
        if par && length(chunk) > 1
            _one_blas_thread() do
                Threads.@threads for c in eachindex(chunk)
                    evaluate(c, chunk[c])
                end
            end
        else
            for (c, g) in enumerate(chunk)
                evaluate(c, g)
            end
        end
        B.t_force += (time_ns() - t1) / 1.0e9
        for (c, g) in enumerate(chunk)
            mono, withconj = gkeys[g]
            sink!(mono, out[c])
            withconj && sink!(_mono_conj!(B, mono), conj.(out[c]))
        end
    end
    return nothing
end

# a shift that meets a kernel eigenvalue (within 1e-8, relative: an exact outer resonance) or comes within `bordered_tol` of a
# master's (an inner resonance, solved by the bordered system). The master window was the literal 1e-8 of the kernel
# one; it is the user's `bordered_tol` now (default 1e-8, the arithmetic of before)
function _resonant(B::_PCBuilder, s)
    any(p -> abs(s - p) / abs(p) < B.outer_tol, B.klam) ||
        !isempty(_master_resonances(B, s))
end
# the master coordinates whose eigenvalue the shift s meets (an inner resonance): z^{k+1}z̄^k on an undamped model
function _master_resonances(B::_PCBuilder, s)
    [v for v in eachindex(B.lm) if abs(s - B.lm[v]) / abs(B.lm[v]) < B.bordered_tol]
end

