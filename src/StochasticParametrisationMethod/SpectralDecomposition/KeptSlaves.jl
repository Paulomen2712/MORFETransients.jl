# =============================================================================
# The default kernel rule of the product chart: kernel pairs from every letter's load and from the master's quadratic
# coupling (static participation, as `CarriedBasis.k_from_participation`), and the per-letter kernel share check
# =============================================================================

# per pair (with its conjugate): the scalars that give the static modal part v = −2 Re(w φ) of a real load f, w = s/λ,
# s = ψᵀf / ψᵀ(C + 2λM)φ, without forming v: its K-energy and M-norm from the Gram entries of (Re φ, Im φ). ψ is the left mode
# (ψᵀL(λ) = 0): the static response K⁻¹f = L(0)⁻¹f = −Σ_j φ_j ψ̂_jᵀf / λ_j over every eigenpair, so v_j is pair j's term for any
# operators. Symmetric operators: ψ = φ, the transposed right mode (and the arithmetic of before). Non-symmetric:
# the true left mode, given in the SpectralPair or computed (left_mode).
struct _CKPair
    λ::ComplexF64
    φ::Vector{ComplexF64}
    ψ::Vector{ComplexF64}                           # the left mode (φ itself for symmetric operators)
    d::ComplexF64                                   # ψᵀ(C + 2λM)φ
    kaa::Float64
    kab::Float64
    kbb::Float64        # aᵀKa, aᵀKb, bᵀKb (a = Re φ, b = Im φ)
    maa::Float64
    mab::Float64
    mbb::Float64
    f::Int                                          # 2 for a pair (v = −2 Re(w φ)), 1 for a real eigenvalue (v = −w φ; step 2f)
end
function _CKPair(ops::ModelOperators, M::SpectralPair; symmetric::Bool = true)
    φ = M.φ
    a = real.(φ)
    b = imag.(φ)
    ψ = symmetric ? φ : (M.ψ === nothing ? left_mode(ops, M.λ, M.φ) : M.ψ)
    # ψᵀL′(λ)φ: for p = 2 the expression of before, (C + 2λM)φ; any other order Σ_k k B_k λ^{k−1}φ (native order, step 2b)
    d = _tdot(ψ,
        model_order(ops) == 2 ? linear_mul(ops, 1, φ) .+ (2M.λ) .* linear_mul(ops, 2, φ) :
        _dL_mul(ops, M.λ, φ))
    Ka = linear_mul(ops, 0, a)
    Kb = linear_mul(ops, 0, b)
    Ma = model_order(ops) >= 2 ? linear_mul(ops, 2, a) : a
    Mb = model_order(ops) >= 2 ? linear_mul(ops, 2, b) : b   # p = 1: the norm of ℝⁿ
    return _CKPair(M.λ, φ, ψ, d, dot(a, Ka), dot(a, Kb), dot(b, Kb),
        dot(a, Ma), dot(a, Mb), dot(b, Mb), _real_mode(M) ? 1 : 2)
end
_ck_w(P::_CKPair, f) = (_tdot(P.ψ, f) / P.d) / P.λ
# v = −2(Re w · a − Im w · b): K-energy and M-norm
function _ck_energy(P::_CKPair, w)
    x = -P.f * real(w)
    y = P.f * imag(w)
    e = x^2 * P.kaa + 2x * y * P.kab + y^2 * P.kbb
    m = x^2 * P.maa + 2x * y * P.mab + y^2 * P.mbb
    return max(e, 0.0), sqrt(max(m, 0.0))
end
_ck_part(P::_CKPair, w) = -P.f .* real.(w .* P.φ)

# the real load patterns: per letter g⁰ and G¹ at each master shape (displacement φ_m, velocity λ_m φ_m); a letter with
# neither, its G²/G³ at the master shapes; and the master's quadratic coupling f₂(φ_a, φ_b) over the master coordinates
function _ck_patterns(ops::ModelOperators, masters::Vector{SpectralPair}; coupling::Bool = true)
    b = model_load(ops)
    nl = size(b, 2)
    pats = NamedTuple{
        (:kind, :letter, :label, :f), Tuple{Symbol, Int, String, Vector{Float64}}}[]
    function push_c!(kind, l, label, f)
        nf = norm(f)
        nf > 0 || return
        for (part, x) in (("re", real.(f)), ("im", imag.(f)))
            norm(x) > 1.0e-10 * nf || continue
            dup = any(
                p -> p.kind == kind && p.letter == l &&
                     abs(dot(p.f, x)) >= (1 - 1.0e-9) * norm(p.f) * norm(x),
                pats)
            dup || push!(pats, (;
                kind, letter = l, label = label * " " * part, f = Vector{Float64}(x)))
        end
    end
    mc = vcat([(M.λ, M.φ) for M in masters], [(conj(M.λ), conj.(M.φ)) for M in masters])
    for l in 1:nl
        has0 = any(!iszero, view(b, :, l))
        has1 = letter_linear(ops, l)
        has2, has3 = letter_poly(ops, l)
        has0 && push_c!(:g0, l, "g⁰", ComplexF64.(view(b, :, l)))
        if has1
            for (i, M) in enumerate(masters)
                push_c!(:G1,
                    l,
                    "G¹·master $i",
                    model_order(ops) == 2 ? load_state_part(ops, l, M.φ, M.λ .* M.φ) :
                    letter_state_slices(ops, l, [ComplexF64(M.λ)^k .* M.φ
                                                 for k in 0:(model_order(ops) - 1)]))
            end
        end
        if !has0 && !has1
            for x in eachindex(mc), y in x:length(mc)

                has2 &&
                    push_c!(:G2, l, "G²(master $x, $y)", load_force2(ops, l, mc[x][2], mc[y][2]))
                has3 && push_c!(:G3, l, "G³(master $x, $x, $y)",
                    load_force3(ops, l, mc[x][2], mc[x][2], mc[y][2]))
            end
        end
    end
    if coupling
        for x in eachindex(mc), y in x:length(mc)

            (λa, φa) = mc[x]
            (λb, φb) = mc[y]
            push_c!(:f2,
                0,
                "f₂(master $x, $y)",
                model_order(ops) == 2 ? force2_items(ops, φa, λa .* φa, φb, λb .* φb) :
                force_slices(ops,
                    [[ComplexF64(λa)^k .* φa for k in 0:(model_order(ops) - 1)],
                        [ComplexF64(λb)^k .* φb for k in 0:(model_order(ops) - 1)]]))
        end
    end
    return pats
end

# one pattern: the non-master static compliance energy E and each candidate's energy e_j and displacement ϱ_j
function _ck_pattern_shares(
        ops, F0, mpairs::Vector{_CKPair}, cpairs::Vector{_CKPair}, f::Vector{Float64})
    u = Vector{Float64}(F0 \ f)
    for P in mpairs
        u .-= _ck_part(P, _ck_w(P, f))
    end
    E = dot(u, linear_mul(ops, 0, u))
    e = zeros(length(cpairs))
    ρ = zeros(length(cpairs))
    for (j, P) in enumerate(cpairs)
        e[j], ρ[j] = _ck_energy(P, _ck_w(P, f))
    end
    return E, e, ρ
end

function _ck_not_master(c::SpectralPair, masters)
    all(M -> abs(c.λ - M.λ) > 1.0e-8 * abs(M.λ), masters)
end

@doc raw"""
    kept_slaves(ops, master, candidates; threshold = 0.95, readout = nothing, zero_share = 1e-6) -> NamedTuple

Which modes the reduced model has to keep beside the masters, chosen from the structure and the places where the loads act. No simulation
is needed.

```julia
candidates = [spectral_pair(structure, φ) for φ in eachcol(modes)]
chosen = kept_slaves(structure, candidates[1], candidates)
reduced = parametrise(structure, candidates[1], chosen.kernel; master_order = 5, joint_order = 3)
```

# Arguments
- `ops`: the structure ([`SparseModelOperators`](@ref));
- `master`: the master mode, or a vector of them;
- `candidates`: the modes to choose from, for instance the lowest few tens; the masters among them are left out.

# Keyword arguments
- `threshold = 0.95`: the share of each pattern's non-master static compliance energy the kept slaves carry (Chapter 5's 95 %);
- `readout = nothing`: the readout rule above, off by default; `:all` or a vector of sensor indices turns it on;
- `zero_share = 1e-6`: below this share of a letter's non-master energy in the kernel span the letter is warned of as zero
  share (a numerical zero; no derivation stored: an option).

# Extended help

The default kernel of [`parametrise`](@ref): the pairs chosen from the operators and the letters' loads alone (no
record, no build). Load patterns (real vectors): for every letter ``\ell`` its additive load ``g^0_\ell`` and its linear
state part at every master shape, ``G^1_\ell\varphi_m + \lambda_m G^{1v}_\ell\varphi_m`` (real and imaginary parts; a letter
with neither, its ``G^2``/``G^3`` at the master shapes), and the master's quadratic coupling (part of the method)
``f_2(\varphi_a, \varphi_b)`` over the master coordinates (velocity-reading terms included; part of the method, always on). For each pattern ``f`` the rule of
`k_from_participation` (CarriedBasis): the non-master static response ``u_s = K^{-1}f - \sum_m v_m`` (``v_j`` the static
modal part of pair ``j``, ``v_j = -2\,\mathrm{Re}(s_j\varphi_j/\lambda_j)``, ``s_j = \psi_j^{\mathsf T}f /
\psi_j^{\mathsf T}L'(\lambda_j)\varphi_j`` with ``\psi_j`` the left mode (``\varphi_j`` for symmetric operators); a real
eigenvalue's ``v_j = -s_j\varphi_j/\lambda_j``) has the compliance energy ``E = u_s^{\mathsf T}Ku_s``; the candidates are
ranked by ``\varrho_j = \|v_j\|_M`` and the pattern takes the smallest count of top-ranked ones whose energies
``e_j = v_j^{\mathsf T}Kv_j`` carry `threshold` of ``E``. When all candidates together carry less, the load lies mostly
outside the candidate modes — a limit of the kernel truncation, reported by a warning, not patched — and the pattern keeps only
the pairs that each carry at least `1 − threshold` of ``E`` (pass more candidates if they exist). The kernel is the union over the patterns,
ordered by the largest share any pattern gives a pair, so `kernel_levels = [1:k, 1:k₂]` keeps the strongest at level 2.

A letter whose patterns put less than ``10^{-6}`` of their non-master energy into the kernel span has **zero share**
(`warn`: a warning names it); a letter whose load lies on the masters only (``E = 0``) is carried by the master's noise and
is not flagged.

`candidates`: [`SpectralPair`](@ref)s, e.g. the lowest few tens of eigenpairs (any normalisation; the masters among them are
dropped). Returns `(; kernel, index, patterns, letter_share, threshold)`: the kernel modes and their indices into
`candidates`, one entry per pattern (`kind` = `:g0`, `:G1`, `:G2`, `:G3` or `:f2`, `letter` (0 for the coupling), `label`,
`chosen` (indices into `candidates`), `carried` (the energy share of the chosen pairs), `candidates_carry`, `reached`), and
per letter the share of its best-carried pattern in the kernel span (`NaN` if its load lies on the masters).

**The readout rule** (`readout`; default `nothing`: off, the rule above unchanged). With `readout = :all` or a
vector of sensor indices, a second rule adds the pairs the readout sees, and the kernel is the union (the compliance rule's
pairs first, in their order, then the added ones by their readout share). Per letter load pattern ``f`` (as above; not the
master's coupling) and readout row ``s``: the readout's linear static slave response ``y_s = s^{\mathsf T}u_s`` (``u_s`` as above)
and each candidate's part ``y_j = s^{\mathsf T}v_j = -2\,\mathrm{Re}(w_j\,s^{\mathsf T}\varphi_j)``: the pair's static share of the
load (``w_j``) times its amplitude at the readout (``s^{\mathsf T}\varphi_j``). The pairs are ranked by ``|y_j|`` and added in that
order until they cover `threshold` of ``y_s`` (``1 - |y_s - \sum y_j|/|y_s| \ge`` `threshold`; not reached: the pairs that each
carry at least ``1 -`` `threshold` of ``|y_s|``, with a warning). The result then has a field `rules = (; compliance, readout, added,
sensors, readout_patterns)` (candidate indices; per pattern and sensor `chosen`, `covered`, `candidates_cover`, `reached` and the
response ``y_s``), and an `@info` line says which pairs each rule picks.

The rule assumes, as Chapter 4 does, that the masters and the kept slaves have a full set of modes: a repeated eigenvalue with
fewer modes than its multiplicity (a defective one) is outside the method, and nothing here checks for it.
"""
kept_slaves(ops::ModelOperators, master, candidates::AbstractVector{SpectralPair};
    threshold::Real = 0.95, readout = nothing,
    zero_share::Real = 1.0e-6) = _kernel_modes(
    ops, master, candidates; threshold, readout, zero_share)

# the rule with its internal switches (`coupling = false` drops the coupled pairs, `warn = false` silences it: tests only)
function _kernel_modes(ops::ModelOperators, master,
        candidates::AbstractVector{SpectralPair}; threshold::Real = 0.95,
        coupling::Bool = true, warn::Bool = true, readout = nothing, zero_share::Real = 1.0e-6)
    0 < threshold <= 1 ||
        throw(ArgumentError("threshold must be in (0, 1]; got $threshold"))
    masters = _masters(master)
    sym = _operators_symmetric(ops)
    cidx = [i for i in eachindex(candidates) if _ck_not_master(candidates[i], masters)]
    isempty(cidx) && throw(ArgumentError("no candidate pairs besides the masters"))
    mp = [_CKPair(ops, M; symmetric = sym) for M in masters]
    cp = [_CKPair(ops, candidates[i]; symmetric = sym) for i in cidx]
    F0 = stiffness_shift(ops, 0.0)
    pats = _ck_patterns(ops, masters; coupling)
    out = NamedTuple[]
    score = zeros(length(cidx))
    chosen_all = Set{Int}()
    nl = size(model_load(ops), 2)
    for p in pats
        E, e, ρ = _ck_pattern_shares(ops, F0, mp, cp, p.f)
        if E <= 1.0e-14 * max(dot(p.f, F0 \ p.f), floatmin())           # the pattern lies on the masters
            push!(out,
                (; p.kind, p.letter, p.label, chosen = Int[], carried = NaN,
                    candidates_carry = NaN, reached = true, energy = E))
            continue
        end
        share = e ./ E
        order = sortperm(ρ; rev = true)
        cum = cumsum(share[order])
        carry = cum[end]
        reached = carry >= threshold
        # reached: the fewest top-ranked pairs that carry `threshold`; not reached (the load lies mostly outside the candidates,
        # a limit of the kernel truncation): only the pairs that each carry at least 1 − threshold of it
        sel = reached ?
              order[1:something(findfirst(>=(threshold - 1.0e-12), cum), length(order))] :
              [j for j in order if share[j] >= 1 - threshold]
        k = length(sel)
        foreach(j -> score[j] = max(score[j], share[j]), sel)
        union!(chosen_all, sel)
        if !reached && warn
            @warn "kernel_modes: the $(length(cidx)) candidates carry $(round(carry; sigdigits = 3)) of the static compliance " *
                  "energy of $(p.label)$(p.letter > 0 ? " (letter $(p.letter))" : ""), < $threshold: a limit of the kernel truncation " *
                  "(pass more candidates if they exist); kept the $k pairs that each carry ≥ $(round(1 - threshold; sigdigits = 3)) of it " *
                  "($(round(sum(share[sel]; init = 0.0); sigdigits = 3)) together)"
        end
        push!(out,
            (; p.kind, p.letter, p.label, chosen = [cidx[j] for j in sel],
                carried = sum(share[sel]; init = 0.0), candidates_carry = carry,
                reached, energy = E))
    end
    picked = sort!(collect(chosen_all); by = j -> -score[j])
    rules = nothing
    if readout !== nothing                                             # the readout rule: the pairs the readout sees, united
        nS = size(model_sensors(ops), 2)
        sens = readout === :all ? collect(1:nS) : collect(Int, readout)
        rp, rout = _ck_readout_rule(ops, F0, mp, cp, pats, sens; threshold, warn)
        added = [j for j in rp if !(j in picked)]
        rules = (; compliance = [cidx[j] for j in picked],
            readout = [cidx[j] for j in rp], added = [cidx[j] for j in added],
            sensors = sens, readout_patterns = [merge(x, (;
                                                    chosen = [cidx[j] for j in x.chosen]))
                                                for x in rout])
        @info "kernel_modes: the compliance rule picks candidates $(rules.compliance); the readout rule (sensors $sens, " *
              "$(round(100threshold; digits = 1)) % of each load pattern's static slave response at the readout) picks " *
              "$(rules.readout); it adds $(rules.added)"
        picked = vcat(picked, added)
    end
    kernel = SpectralPair[candidates[cidx[j]] for j in picked]
    ls = _ck_letter_share(ops, F0, mp, SpectralPair[candidates[cidx[j]] for j in picked],
        pats, nl; symmetric = sym)
    warn && _ck_warn_zero(ls; zero_share)
    _free_static!(F0)
    base = (; kernel, index = [cidx[j] for j in picked], patterns = out,
        letter_share = ls, threshold = Float64(threshold))
    return rules === nothing ? base : merge(base, (; rules))
end

# The readout rule: the kernel pairs the readout sees. Per letter load pattern f (the letters' g⁰, G¹·master
# shape, …; not the master's coupling) and readout row s: the readout's linear (static) slave response y_s = sᵀu_s,
# u_s = K⁻¹f − Σ_m v_m, and each candidate's part y_j = sᵀv_j = −2 Re(w_j sᵀφ_j) (the pair's static modal share of the load,
# w_j, times its amplitude at the readout, sᵀφ_j). Pairs ranked by |y_j|; the fewest top-ranked whose sum covers `threshold`
# of y_s (1 − |y_s − Σ y_j| / |y_s| ≥ threshold). Not reached: the pairs that each carry ≥ 1 − threshold of |y_s| (warned).
function _ck_readout_rule(ops, F0, mp::Vector{_CKPair}, cp::Vector{_CKPair}, pats,
        sens::Vector{Int}; threshold::Real, warn::Bool = true)
    S = model_sensors(ops)
    all(s -> 1 <= s <= size(S, 2), sens) ||
        throw(ArgumentError("kernel readout rows $sens; the model has $(size(S, 2)) sensors"))
    Ss = S[:, sens]
    sφ = [transpose(Ss) * P.φ for P in cp]
    sm = [transpose(Ss) * P.φ for P in mp]
    out = NamedTuple[]
    chosen = Set{Int}()
    score = zeros(length(cp))
    for p in pats
        p.letter > 0 || continue
        u = Vector{Float64}(F0 \ p.f)
        yfull = transpose(Ss) * u
        ys = copy(yfull)
        for (i, P) in enumerate(mp)
            ys .-= -P.f .* real.(_ck_w(P, p.f) .* sm[i])
        end
        w = [_ck_w(P, p.f) for P in cp]
        for (k, s) in enumerate(sens)
            if abs(ys[k]) <= 1.0e-12 * max(abs(yfull[k]), floatmin())   # the readout sees no slave response of this pattern
                push!(out,
                    (; p.letter, p.label, sensor = s, chosen = Int[], covered = NaN,
                        candidates_cover = NaN, reached = true, response = ys[k]))
                continue
            end
            yj = [-cp[j].f * real(w[j] * sφ[j][k]) for j in eachindex(cp)]
            order = sortperm(abs.(yj); rev = true)
            cov = 1 .- abs.(ys[k] .- cumsum(yj[order])) ./ abs(ys[k])
            kk = findfirst(>=(threshold - 1.0e-12), cov)
            reached = kk !== nothing
            sel = reached ? order[1:kk] :
                  [j for j in order if abs(yj[j]) >= (1 - threshold) * abs(ys[k])]
            foreach(j -> score[j] = max(score[j], abs(yj[j]) / abs(ys[k])), sel)
            union!(chosen, sel)
            covered = 1 - abs(ys[k] - sum(yj[sel]; init = 0.0)) / abs(ys[k])
            if !reached && warn
                @warn "kernel_modes (readout rule): the $(length(cp)) candidates cover $(round(maximum(cov); sigdigits = 3)) of sensor $s's " *
                      "static slave response to $(p.label) (letter $(p.letter)), < $threshold: a limit of the kernel truncation; kept the " *
                      "$(length(sel)) pairs that each carry ≥ $(round(1 - threshold; sigdigits = 3)) of it"
            end
            push!(out,
                (; p.letter, p.label, sensor = s, chosen = sel, covered,
                    candidates_cover = maximum(cov), reached, response = ys[k]))
        end
    end
    picked = sort!(collect(chosen); by = j -> -score[j])
    return picked, out
end

function _free_static!(F)
    (hasfield(typeof(F), :numeric) || hasfield(typeof(F), :symbolic)) ? finalize(F) :
    nothing
end

# per letter pattern: the energy share in the span of `kernel` (patterns on the masters left out); per letter: the best of its patterns
# (NaN: the letter's load lies on the masters)
function _ck_pattern_kernel_shares(
        ops, F0, mp, kernel::Vector{SpectralPair}, pats; symmetric::Bool = true)
    kp = [_CKPair(ops, K; symmetric) for K in kernel]
    out = NamedTuple{(:letter, :label, :share), Tuple{Int, String, Float64}}[]
    for p in pats
        p.letter > 0 || continue
        E, e, _ = _ck_pattern_shares(ops, F0, mp, kp, p.f)
        E <= 1.0e-14 * max(dot(p.f, F0 \ p.f), floatmin()) && continue
        push!(out, (; letter = p.letter, label = p.label, share = sum(e; init = 0.0) / E))
    end
    return out
end
function _ck_letter_share(
        ops, F0, mp, kernel::Vector{SpectralPair}, pats, nl; symmetric::Bool = true)
    ls = fill(NaN, nl)
    for x in _ck_pattern_kernel_shares(ops, F0, mp, kernel, pats; symmetric)
        ls[x.letter] = isnan(ls[x.letter]) ? x.share : max(ls[x.letter], x.share)
    end
    return ls
end

function _ck_warn_zero(ls; zero_share::Real = 1.0e-6)
    for (l, s) in enumerate(ls)
        (!isnan(s) && s < zero_share) &&
            @warn "letter $l has zero share in the kernel: its loads put $(round(s; sigdigits = 2)) of their " *
                  "non-master compliance energy into the kernel span, so the chart carries it only through the master's noise. " *
                  "Add the pairs its load moves (kernel_modes); if they are not among the candidates, this is a limit of the kernel truncation"
    end
    return nothing
end

# per pattern: zero share (< `zero_share`, 1e-6) or a share below 1 − threshold of the pattern's non-master energy
function _ck_warn_patterns(ps; threshold::Real = 0.95, zero_share::Real = 1.0e-6)
    for x in ps
        if x.share < zero_share
            @warn "letter $(x.letter) has zero share in the kernel for its $(x.label): $(round(x.share; sigdigits = 2)) of that pattern's " *
                  "non-master static compliance energy lies in the kernel span. Add the pairs it moves (kernel_modes); if they are " *
                  "not among the candidates, this is a limit of the kernel truncation"
        elseif x.share < 1 - threshold
            @warn "letter $(x.letter): the kernel carries $(round(x.share; sigdigits = 3)) of its $(x.label)'s non-master static " *
                  "compliance energy (< $(round(1 - threshold; sigdigits = 2))): a limit of the kernel truncation"
        end
    end
    return nothing
end

# the share check of a given kernel (every parametrise build with an explicit kernel; reads the operators only): per letter the
# best-carried pattern's share; warns per pattern
function kernel_share(ops::ModelOperators, master, kernel::AbstractVector{SpectralPair};
        warn::Bool = true, threshold::Real = 0.95,
        zero_share::Real = 1.0e-6)
    masters = _masters(master)
    nl = size(model_load(ops), 2)
    sym = _operators_symmetric(ops)
    F0 = try
        stiffness_shift(ops, 0.0)
    catch err                                    # a neutral mode (rate 0, e.g. the swimmer's pose): no static compliance
        err isa InterruptException && rethrow()
        warn &&
            @warn "kernel_share: the static compliance does not exist ($(sprint(showerror, err))); a mode of rate 0? " *
                  "the kernel share check is skipped"
        return fill(NaN, nl)
    end
    ps = _ck_pattern_kernel_shares(
        ops, F0, [_CKPair(ops, M; symmetric = sym) for M in masters],
        collect(SpectralPair, kernel),
        _ck_patterns(ops, masters; coupling = false); symmetric = sym)
    _free_static!(F0)
    ls = fill(NaN, nl)
    for x in ps
        ls[x.letter] = isnan(ls[x.letter]) ? x.share : max(ls[x.letter], x.share)
    end
    warn && _ck_warn_patterns(ps; threshold, zero_share)
    return ls
end
