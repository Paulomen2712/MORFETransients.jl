# =============================================================================
# The word chart in product form, built from the operators: atoms, monomials and one sparse solve per monomial
# =============================================================================
#
# Element e = (r, γ): r driving letters, master monomial z^γ. Its content is
#     ψ_e(t) = Σ_{j ∈ kernel} Y_{e,j}(t) (φ_j, λ_j φ_j) + Σ_P (U_{e,P}, V_{e,P}) P(t),
# with the atoms Y_{e,j} (dY = μ Y dt + D_{e,j} dB, μ = λ_j − λ_γ, from rest) and the monomials P (products of lower
# atoms) of the element's time-channel sources; L(s_P) U = σ_P + (s_P M + C) τ_P, V = s_P U − τ_P, s_P = λ_γ + μ_P. The
# drives D_{e,j} are the kernel shares of the driving channel left after the particular monomials' dB parts. Elements
# are built in the triangular order (joint degree r + |γ|, then r). Nothing is expanded into words: by the kernel
# shuffle every word of one product has the product's rate and coefficient, so the product is kept as it is.

# The key of an element: (r, a₁…a_m, b₁…b_m), r letters and the master monomial z^a z̄^b, a tuple of 1 + 2m integers. Its width
# is a type parameter, set by the number of master pairs m of the build (before, `const _MMAX = 4` fixed the width
# at nine and refused a fifth master; nothing in the algorithm needs a limit, MORFE.jl carries the same number in its types).
const _PCKey{N} = NTuple{N, Int}
# the key slot of master coordinate v ∈ 1:2m (z₁…z_m, then z̄₁…z̄_m)
_kslot(m::Int, v::Int) = 1 + v
_kdeg(k::_PCKey) = sum(k) - k[1]
_kbump(k::_PCKey, s::Int, d::Int) = Base.setindex(k, k[s] + d, s)
function _pckey(r::Int, γ::AbstractVector{<:Integer}, ::Val{N}) where {N}
    ntuple(i -> i == 1 ? Int(r) : Int(γ[i - 1]), Val(N))
end
_kgamma(k::_PCKey, m::Int) = ntuple(v -> k[_kslot(m, v)], 2m)
_kshow(k::_PCKey, m::Int) = (k[1], _kgamma(k, m)...)
# every γ ∈ ℕ^d with |γ| = n, the first coordinate descending (then the next, …): MORFE.jl's multiindices of total degree n,
# which come in this order (its graded-lexicographic order within one degree), as plain vectors
function _compositions(n::Int, d::Int)
    [Vector{Int}(γ) for γ in Multiindices.multiindices_with_total_degree(d, n).exponents]
end

# the key of a shift (the factor cache, the solve groups, the top shifts): ten significant digits of the shift's own modulus, so
# the key does not depend on the model's units (before: nine decimals, absolute, which merged distinct
# shifts of a model with frequencies near 1e-6 and split none of 1e6). For |s| in [1, 10) the grid is that of before.
function _pc_round(s::Number; shift_digits::Integer = 10)
    a = abs(s)
    (a == 0 || !isfinite(a)) && return ComplexF64(s)
    q = exp10(floor(log10(a)) - (shift_digits - 1))
    return complex(round(real(s) / q) * q, round(imag(s) / q) * q)
end
_tdot(a, b) = transpose(a) * b

mutable struct _PCBlock{N}
    key::_PCKey{N}
    top::Bool
    atoms::Vector{Int}
    item_mono::Vector{Int}                       # the items the products read (non-top elements only)
    item_s::Vector{Vector{Vector{ComplexF64}}}   # per item its p slices W⁽⁰⁾ … W⁽ᵖ⁻¹⁾ (native order: (u, v) for p = 2)
    item_of::Dict{Int, Int}                      # monomial → item
    rho::Dict{Int, Vector{ComplexF64}}           # monomial → master rows (2)
    kproj::Dict{Int, Vector{ComplexF64}}         # monomial → kernel shares (K)
    out::Dict{Int, Vector{ComplexF64}}           # monomial → sensor rows (p)
    built::Bool
    gam::Dict{Tuple{Int, Int}, Vector{ComplexF64}}   # (letter, monomial) → master rows (2) of the letter channel (state letters)
    mirror_of::Int                               # 0: its own item vectors; ic: item i is conj of element ic's item i (lazy)
    feed::Dict{Tuple{Int, Int}, Vector{ComplexF64}}  # (letter, monomial) → acceleration sensors' direct rows S_aᵀM⁻¹(G¹u + G¹ᵛv)
    direct::Dict{Tuple{Int, Int}, Vector{ComplexF64}}   # (letter, monomial) → the load's direct part in x⁽ᵖ⁻¹⁾ (singular B_p only; DirectPart.jl)
end
function _PCBlock(key::_PCKey{N}, top) where {N}
    _PCBlock{N}(key, top, Int[], Int[], Vector{Vector{ComplexF64}}[], Dict{Int, Int}(),
        Dict{Int, Vector{ComplexF64}}(), Dict{Int, Vector{ComplexF64}}(), Dict{
            Int, Vector{ComplexF64}}(), false,
        Dict{Tuple{Int, Int}, Vector{ComplexF64}}(), 0, Dict{
            Tuple{Int, Int}, Vector{ComplexF64}}(),
        Dict{Tuple{Int, Int}, Vector{ComplexF64}}())
end

# the item vectors of element `i` (a mirrored element's are the conjugates of its partner's, formed on read: exact)
# slice k of item a (k = 0 … p − 1); _iu and _iv are slices 0 and 1 (an empty vector for slice 1 of a first-order model)
function _is(B, i::Int, a::Int, k::Int)
    E = B.E[i]
    S = E.mirror_of == 0 ? E : B.E[E.mirror_of]
    w = S.item_s[a]
    k < length(w) || return _NOVEC
    return E.mirror_of == 0 ? w[k + 1] : conj.(w[k + 1])
end
_iu(B, i::Int, a::Int) = _is(B, i, a, 0)
_iv(B, i::Int, a::Int) = _is(B, i, a, 1)
# every slice of item a
_islices(B, i::Int, a::Int) = [_is(B, i, a, k) for k in 0:(B.p - 1)]

# ---- the builder state ----------------------------------------------------------------------------------------------------
struct _PCQuad
    i1::Int
    a::Int
    i2::Int
    b::Int
    mult::Float64
    mono::Int
end
struct _PCCubic
    i1::Int
    a::Int
    i2::Int
    b::Int
    i3::Int
    c::Int
    mult::Float64
    mono::Int
end
struct _PCTransport
    i1::Int
    a::Int
    coef::ComplexF64
    mono::Int
end
# a product of d ≥ 4 items (element forces of degree d, `force_n`; generality row 2): the slots (element, item), nondecreasing
struct _PCMulti
    slots::Vector{Tuple{Int, Int}}
    mult::Float64
    mono::Int
end
const _PCTerms = Tuple{
    Vector{_PCQuad}, Vector{_PCCubic}, Vector{_PCTransport}, Vector{_PCMulti}}
mutable struct _PCBuilder{O, N}                     # N = 1 + 2m, the width of an element's key
    ops::O
    n::Int
    joint_degree::Int
    letter_order::Int
    n_sensors::Int   # q, the letters' order, the sensors (code review #23)
    lm::Vector{ComplexF64}
    phim::Matrix{ComplexF64}
    Mu::Matrix{ComplexF64}
    Mv::Matrix{ComplexF64}
    Mf::Matrix{ComplexF64}
    klam::Vector{ComplexF64}
    kphi::Matrix{ComplexF64}
    Ku::Matrix{ComplexF64}
    Kv::Matrix{ComplexF64}
    Kf::Matrix{ComplexF64}
    kout::Matrix{ComplexF64}
    kconj::Vector{Int}
    depth::Vector{Int}
    Mphim::Matrix{ComplexF64}
    Cphim::Matrix{ComplexF64}      # M φ_m, C φ_m (n × 2), formed once
    levels::Vector{Vector{Int}}
    gM::Matrix{ComplexF64}
    kB::Matrix{ComplexF64}           # 2 × L, K × L: the letters' master and kernel shares
    S::Matrix{Float64}
    SC::Matrix{ComplexF64}
    poles::Vector{ComplexF64}
    E::Vector{_PCBlock{N}}
    eidx::Dict{_PCKey{N}, Int}
    avail::Vector{Int}
    with_rho::Vector{Int}
    factor_block_index::Vector{Int}
    atom_mode::Vector{Int}
    factor_rate::Vector{ComplexF64}
    atom_letters::Vector{Int}
    factor_drive::Vector{Vector{Vector{Tuple{Int, ComplexF64}}}}
    factor_conj::Vector{Int}   # atom → letter → (monomial, coefficient)
    mono_atoms::Vector{Vector{Int}}
    mono_id::Dict{Vector{Int}, Int}
    mono_rate::Vector{ComplexF64}
    mono_letters::Vector{Int}
    mono_depth::Vector{Int}
    mono_conj::Vector{Int}
    cache::_FactorisationCache{O}
    basis::Union{Nothing, _AdjointBasis}
    nsolve::Int
    nf2::Int
    nf3::Int
    nresonant::Int
    nparticular::Int
    nskip::Int
    nmirror::Int
    t_force::Float64
    top_shifts::Int
    adjoint_residual::Float64
    log::Vector{NamedTuple}
    master_order::Int                              # the master-only order p (the word blocks' joint degree q is joint_degree)
    symbolic::Bool                                 # count only: no solve, no element force (the cost rule's dry run)
    shiftkeys::Set{ComplexF64}                     # the distinct shifts met (conjugates merged), counted in a dry run
    mono_prod::Dict{Tuple{Int, Int}, Int}          # (p, q) → the monomial p·q
    mono_buf::Vector{Int}
    terms::Dict{Int, _PCTerms}                     # a top element's terms, formed once
    m::Int                                         # master pairs
    cperm::Vector{Int}                             # master coordinate v → its conjugate's index
    slin::Vector{Bool}                             # letters with a linear state part G¹, G¹ᵛ
    spoly::Vector{NTuple{2, Bool}}                 # letters with a quadratic / cubic state part G², G³
    with_gam::Vector{Int}                          # elements with master rows in a letter channel
    stored::Float64                                # bytes of the stored item vectors (u, v) so far
    trace::Bool                                    # print one line per element (seconds, stored vectors, cache, peak RSS)
    store::Union{Nothing, _ItemStore}              # item vectors on disk (store = :disk)
    free_at::Dict{Int, Vector{Int}}                # element built → elements whose vectors no later element reads (free_vectors)
    nfreed::Int
    field_budget::Float64                          # bytes of item fields one element may hold (field-form forces); Inf: all at once
    nfield::Int                                    # item fields computed (recomputations included)
    screen_tol::Float64                            # the pre-build screen's window (dry run only): R3, R4
    screen_r3::Vector{NamedTuple}                  # kept factors that do not decay: Re(λ_j − λ_γ) ≥ −tol (growing or neutral)
    screen_r4::Vector{NamedTuple}                  # source shifts within screen_tol of an eigenvalue (near-singular solves)
    symmetric::Bool                                # M, C, K symmetric: left modes = transposed right modes, L(s)ᵀ = L(s)
    kinds::Vector{Symbol}                          # per sensor: :displacement, :velocity, :acceleration (gap 3)
    allD::Bool                                     # every sensor a displacement: the rows Sᵀu of before
    SD::Matrix{ComplexF64}
    SV::Matrix{ComplexF64}
    SA::Matrix{ComplexF64}   # S with the other kinds' columns zero
    MSA::Matrix{ComplexF64}                        # M⁻ᵀS_a (acceleration columns; else zero): the letters' direct part
    nbordered::Int                                 # inner resonances solved by the bordered system (gap 2)
    nfh::Int                                       # element-force evaluations of degree ≥ 4 (generality row 2)
    keep_fields::Bool                              # fields = true: every element keeps its vectors, the top solved in full
    p::Int                                         # the model's order (the slices per item)
    general::Bool                                  # always true since the merge of the two paths
    MH::Vector{Matrix{ComplexF64}}                 # general path: the masters' slice shares H_k = L_k⁺(λ)ᵀψ̂, k = 0 … p − 1
    KH::Vector{Matrix{ComplexF64}}                 # … and the kernel's
    SK::Vector{Matrix{ComplexF64}}                 # general path, sensors not all displacements: S masked per slice 0 … p (p: the top)
    bordered_tol::Float64                          # a shift within this (relative) of a master eigenvalue takes the bordered solve
    adjoint_cap::Int                               # the most samples of the top's adjoint basis (was the literal 400)
    outer_tol::Float64                             # a shift within this (relative) of a kernel eigenvalue is an outer resonance (was the literal 1e-8)
    direct::Union{Nothing, _DirectPart}            # a singular B_p: the load's direct part in x⁽ᵖ⁻¹⁾ (nothing: B_p invertible, or nothing reads it)
    with_direct::Vector{Int}                       # elements with a direct part
    ST::Matrix{ComplexF64}                         # the sensors that read slice p − 1 (the others' columns zero); n × 0: none reads a direct part
end

const _NOVEC = ComplexF64[]
# a factor's rate μ = λ_j − λ_γ: 1 growing (Re μ > tol), 0 neutral (|Re μ| ≤ tol), −1 decaying; tol = 1e-9 max(|λ_j|, |λ_γ|)
function _rate_class(μ, λj, λγ)
    (t = 1.0e-9 * max(abs(λj), abs(λγ)); real(μ) > t ? 1 : real(μ) >= -t ? 0 : -1)
end
const _ONES2 = ComplexF64[1, 1]

function _count_shift!(B::_PCBuilder, s)
    k = _pc_round(s; shift_digits = B.cache.shift_digits)
    kc = _pc_round(conj(s); shift_digits = B.cache.shift_digits)
    (k in B.shiftkeys || kc in B.shiftkeys) || push!(B.shiftkeys, k)
    return nothing
end

# the element-force evaluations of an element's products, counted as _product_forces would make them (dry run)
function _count_forces!(B::_PCBuilder, ie::Int, quad, cub, high = _PCMulti[])
    selfconj = _conj_key(B.E[ie].key) == B.E[ie].key
    for t in quad
        (selfconj ? _conj_role(B, ((t.i1, t.a), (t.i2, t.b))) : 0) < 0 ? (B.nskip += 1) :
        (B.nf2 += 1)
    end
    for t in cub
        (selfconj ? _conj_role(B, ((t.i1, t.a), (t.i2, t.b), (t.i3, t.c))) : 0) < 0 ?
        (B.nskip += 1) : (B.nf3 += 1)
    end
    for t in high
        (selfconj ? _conj_role(B, Tuple(t.slots)) : 0) < 0 ? (B.nskip += 1) : (B.nfh += 1)
    end
end

# a dry-run element: every source monomial counted once (as if every master row were non-zero: an upper bound)
# R4 of the pre-build screen: a source shift within screen_tol (relative) of a master or kernel eigenvalue, short of the exact
# resonance (which the build keeps as a master row): an accidental near-singular solve. Trivially resonant pairs (thesis Definition
# 6.14: s_Q − λ_j real for every amplitude, e.g. a (k, k) block on the slave's own factor, s_Q − λ_j = 2k Re λ_m) are skipped: they
# are the slave's own amplitude-dependent frequency, bounded (Proposition 6.15), not a small divisor (THEORY, 20:2x)
function _screen_shift!(B::_PCBuilder, key, s)
    rel = Inf
    i = 0
    for (k, p) in enumerate(B.poles)
        abs(imag(s - p)) <= 1.0e-9 * abs(p) && continue                 # structurally real: trivially resonant
        r = abs(s - p) / abs(p)
        r < rel && (rel = r; i = k)
    end
    (i > 0 && rel < B.screen_tol) && push!(B.screen_r4,
        (; element = _kshow(key, B.m), shift = s, eigenvalue = B.poles[i],
            relative = rel, of = i <= length(B.klam) ? :kernel : :master))
    return nothing
end

function _count_element!(B::_PCBuilder, ie::Int)
    E = B.E[ie]
    sg = _sg(B, E.key)
    Kn = length(B.klam)
    quad, cub, tra, high = haskey(B.terms, ie) ? pop!(B.terms, ie) : _block_terms(B, ie)
    _count_forces!(B, ie, quad, cub, high)
    for P in sort!(unique!(vcat([t.mono for t in quad], [t.mono for t in cub],
        [t.mono for t in tra], [t.mono for t in high])))
        E.rho[P] = ones(ComplexF64, 2B.m)
        s = sg + B.mono_rate[P]
        res = _resonant(B, s)
        inner = res && !isempty(_master_resonances(B, s))
        res && (B.nresonant += 1; inner || continue)                    # an outer resonance: skipped, as in the build
        if inner                                                        # an inner one: one bordered solve, no cached shift
            B.nbordered += 1
            B.nsolve += 1
        else
            _screen_shift!(B, E.key, s)
            E.top || (_count_shift!(B, s); B.nsolve += 1)
        end
        E.kproj[P] = ones(ComplexF64, Kn)
        E.out[P] = ones(ComplexF64, B.n_sensors)
        E.top || _push_item!(E, P, _NOVEC, _NOVEC)
        B.nparticular += 1
    end
    return E
end

function _mono!(B::_PCBuilder, atoms::Vector{Int})
    id = get(B.mono_id, atoms, 0)
    id > 0 && return id
    push!(B.mono_atoms, atoms)
    id = length(B.mono_atoms)
    B.mono_id[atoms] = id
    push!(B.mono_rate, isempty(atoms) ? zero(ComplexF64) :
                       sum(B.factor_rate[a] for a in atoms))
    push!(B.mono_letters, isempty(atoms) ? 0 : sum(B.atom_letters[a] for a in atoms))
    push!(B.mono_depth, isempty(atoms) ? typemax(Int) :
                        minimum(B.depth[B.atom_mode[a]] for a in atoms))
    push!(B.mono_conj, 0)
    return id
end

# the product of two monomials: memoised by the pair, the atoms merged into a scratch buffer (no allocation unless the
# product is new)
function _mono_mul!(B::_PCBuilder, p::Int, q::Int)
    p == 1 && return q
    q == 1 && return p
    key = p <= q ? (p, q) : (q, p)
    id = get(B.mono_prod, key, 0)
    id > 0 && return id
    a = B.mono_atoms[p]
    b = B.mono_atoms[q]
    m = B.mono_buf
    resize!(m, length(a) + length(b))
    i = j = 1
    @inbounds for k in eachindex(m)
        if j > length(b) || (i <= length(a) && a[i] <= b[j])
            m[k] = a[i]
            i += 1
        else
            m[k] = b[j]
            j += 1
        end
    end
    id = get(B.mono_id, m, 0)
    id == 0 && (id = _mono!(B, copy(m)))
    B.mono_prod[key] = id
    return id
end

function _mono_without!(B::_PCBuilder, p::Int, k::Int)
    a = copy(B.mono_atoms[p])
    deleteat!(a, k)
    return _mono!(B, a)
end

function _mono_conj!(B::_PCBuilder, p::Int)
    B.mono_conj[p] > 0 && return B.mono_conj[p]
    ca = [B.factor_conj[a] for a in B.mono_atoms[p]]
    any(iszero, ca) && return 0
    c = _mono!(B, sort!(ca))
    B.mono_conj[p] = c
    B.mono_conj[c] = p
    return c
end

_admissible(B::_PCBuilder, P::Int, r::Int) = B.mono_depth[P] >= r

function _new_factor!(B::_PCBuilder, ie::Int, j::Int, rate, letters::Int, drive)
    push!(B.factor_block_index, ie)
    push!(B.atom_mode, j)
    push!(B.factor_rate, rate)
    push!(B.atom_letters, letters)
    push!(B.factor_drive, drive)
    push!(B.factor_conj, 0)
    return length(B.factor_block_index)
end

_sg(B::_PCBuilder, k::_PCKey) = sum(k[_kslot(B.m, v)] * B.lm[v] for v in 1:(2B.m))
# the conjugate monomial's key: z and z̄ exchanged (the two halves of the master slots swapped)
function _conj_key(k::_PCKey{N}) where {N}
    (m = (N - 1) ÷ 2; ntuple(i -> i == 1 ? k[1] : i <= 1 + m ? k[i + m] : k[i - m], Val(N)))
end
_is_master(k::_PCKey) = k[1] == 0 && _kdeg(k) == 1

function _push_item!(E::_PCBlock, mono, w::Vector{Vector{ComplexF64}})
    push!(E.item_mono, mono)
    push!(E.item_s, w)
    E.item_of[mono] = length(E.item_mono)
end
_push_item!(E::_PCBlock, mono, u, v) = _push_item!(E, mono, Vector{ComplexF64}[u, v])
function _push_item!(B::_PCBuilder, E::_PCBlock, mono, w::Vector{Vector{ComplexF64}})
    B.store === nothing ? _push_item!(E, mono, w) :
    _push_item!(E, mono, Vector{ComplexF64}[_store!(B.store, x) for x in w])
end
function _push_item!(B::_PCBuilder, E::_PCBlock, mono, u, v)
    _push_item!(B, E, mono, Vector{ComplexF64}[u, v])
end

# whether an element with key `ke` may be read by one with key `kf`: products and letter channels read keys ≤ kf, the
# transport keys ≤ kf + e_v (one master slot one higher)
function _may_read(ke::_PCKey, kf::_PCKey, m::Int)
    ke[1] <= kf[1] || return false
    over = 0
    for v in 1:(2m)
        s = _kslot(m, v)
        d = ke[s] - kf[s]
        d > 1 && return false
        d == 1 && (over += 1)
    end
    return over <= 1
end

# for each element in build order, the elements whose vectors nothing after it reads (their conjugate's mirror included)
function _free_schedule(B::_PCBuilder, seq::Vector{Int})
    pos = Dict(ie => i for (i, ie) in enumerate(seq))
    free_at = Dict{Int, Vector{Int}}()
    for e in seq
        B.E[e].top && continue
        ke = B.E[e].key
        ce = get(B.eidx, _conj_key(ke), 0)
        last = pos[e]
        # the mirror (built after e) reads e's vectors whenever it is read itself (lazy conjugates)
        kc = (ce != 0 && ce != e && pos[ce] > pos[e]) ? B.E[ce].key : nothing
        for f in seq
            pos[f] > pos[e] || continue
            (f == ce || _may_read(ke, B.E[f].key, B.m) ||
             (kc !== nothing && _may_read(kc, B.E[f].key, B.m))) &&
                (last = max(last, pos[f]))
        end
        push!(get!(free_at, seq[last], Int[]), e)
    end
    return free_at
end

function _free_items!(B::_PCBuilder, e::Int)
    E = B.E[e]
    B.stored -= sum((16.0 * sum(length, w; init = 0) for w in E.item_s); init = 0.0)
    foreach(w -> fill!(w, _NOVEC), E.item_s)
    B.nfreed += 1
    return nothing
end

# The sensor rows of an item (U, V) whose acceleration slice is A: Sᵀu for displacement sensors, Sᵀv for velocity, Sᵀa for
# acceleration (gap 3); with displacements only the rows of before. And an acceleration sensor's direct rows for the item: the
# letters' state parts through M⁻ᵀS_a, multiplied online by the letter's rate (non-top elements, masters and atoms).
_has_acc(B::_PCBuilder) = size(B.MSA, 2) > 0
_has_feed(B::_PCBuilder) = _has_acc(B) || size(B.ST, 2) > 0
