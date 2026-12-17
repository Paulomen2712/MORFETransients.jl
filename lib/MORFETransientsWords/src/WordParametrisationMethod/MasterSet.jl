# =============================================================================
# Multi-master charts: the master set y = (z, q), the weighted grading, the q-row gauge
# =============================================================================
#
# The chart's masters are `y = (z, q)`: the master pair(s) `z` of the single-master chart plus
# `k` transverse companion pairs `q`. Nothing in the word solve changes — the cohomological
# equations, the bordered operator of every word slot, the shuffle plans and the seeds are
# the ones the single-master solve uses. Three choices the theory already leaves open are
# made here:
#
#   S1  `MasterSet` — which spectral columns are `z` and which are `q`;
#   S2  a weighted monomial grading — `q` enters to degree one, `z` to the chart degree `p`
#       (`weighted_multiindex_set`, `master_set_multiindex_set`);
#   S3  the gauge table (`master_set_gauge`): at the empty word the ordinary resonance flags —
#       pure-`z` monomials unflagged on the `q` rows, `q`-linear monomials flagged, the noise
#       seed `e_σ` flagged; at every word carrying an input letter the slot borders on every
#       kept row (`z` and
#       `q`), at every monomial, so `W`'s letter words hold nothing but the tail. Why: under
#       `word_rule = :input` no word `(…ℓ, 0)` is admitted, so kept-band content left in
#       `W_{γ,(…ℓ)}` has no drift equation — frozen in `J` over a window, a flat drift residual.
#       The S3 table at every word is the test-only ablation `_chart_gauge_solve`.
#
# The deterministic seed stays MORFE's chart over `z` (and the external coordinates): the
# pure-`z` monomials are copied from it, the `q` units are the companion modes, and the
# `q`-linear monomials `z^γ q_j` (|γ| ≥ 1) are extra empty-word slots solved here, with this
# package's own bordered operator — the deterministic homological equation
#
#     (A − s_α B) W_α − B Y_S R_{S,α} = −q_α,     X_Sᴴ B W_α = 0,     s_α = ⟨α, λ⟩,
#
# whose right-hand side `q_α` is the drift-channel right-hand side at the empty prefix
# (target word `(0)`) assembled by `_assemble_stochastic_rhs_predecoded!` with the unknown
# slot still zero. By the gauge the pure-`z` block of the multi-master chart is the
# single-master chart exactly (the `q` rows never border there), which a test checks.

"""
    MasterSet(eigenvalues, right, left; z = 1:2, q = Int[],
              right_derivatives = nothing, left_derivatives = nothing)

The masters of a multi-master chart, `y = (z, q)`: `z` and `q` name **columns** of the
spectral basis `(eigenvalues, right, left)` — `z` the master pair(s) of the single-master
chart, `q` the kept slaves, carried as extra masters. The reduced coordinates are ordered `(z…, q…)` followed by the model's external
coordinates, so the chart's master rows are `1:nz` and `nz+1:nz+nq` (`q_rows`).

`left_derivatives` (`(n, ORD − 1, ncols)`) is required for a model of order `ORD > 1`, as
for the single-master solve; `right_derivatives` likewise (the unit monomials' higher
derivative blocks). Both are indexed by the same columns.

With `q` empty the multi-master entry point is the single-master solve verbatim (the
default is bit-identical).
"""
struct MasterSet{T}
    z::Vector{Int}
    q::Vector{Int}
    eigenvalues::Vector{T}
    right::Matrix{T}
    left::Matrix{T}
    right_derivatives::Union{Nothing, Array{T, 3}}
    left_derivatives::Union{Nothing, Array{T, 3}}
end

function MasterSet(
        eigenvalues::AbstractVector, right::AbstractMatrix, left::AbstractMatrix;
        z = 1:2, q = Int[], right_derivatives = nothing, left_derivatives = nothing)
    zc, qc = collect(Int, z), collect(Int, q)
    isempty(zc) &&
        throw(ArgumentError("MasterSet needs at least one master column in `z`."))
    columns = vcat(zc, qc)
    allunique(columns) || throw(ArgumentError(
        "MasterSet: the columns of `z` and `q` must be distinct; got z = $zc, q = $qc."))
    ncols = length(eigenvalues)
    all(c -> 1 <= c <= ncols, columns) || throw(ArgumentError(
        "MasterSet: every column must lie in 1:$ncols; got z = $zc, q = $qc."))
    size(right, 2) == ncols && size(left) == size(right) || throw(DimensionMismatch(
        "MasterSet: `right` and `left` must both have $ncols columns and equal sizes; got " *
        "$(size(right)) and $(size(left))."))
    T = promote_type(ComplexF64, eltype(eigenvalues), eltype(right), eltype(left))
    pick(D) = D === nothing ? nothing : Array{T, 3}(D[:, :, columns])
    return MasterSet{T}(
        zc, qc, Vector{T}(eigenvalues[columns]), Matrix{T}(right[:, columns]),
        Matrix{T}(left[:, columns]), pick(right_derivatives), pick(left_derivatives))
end

z_count(ms::MasterSet) = length(ms.z)
q_count(ms::MasterSet) = length(ms.q)
master_count(ms::MasterSet) = z_count(ms) + q_count(ms)
"""The chart's `q` rows, `nz+1:nz+nq`."""
q_rows(ms::MasterSet) = (z_count(ms) + 1):master_count(ms)

function Base.show(io::IO, ms::MasterSet)
    print(io, "MasterSet(z = ", ms.z, ", q = ", ms.q, ")")
end

"""
    weighted_multiindex_set(nvar, order; monomial_weights = nothing, max_weighted_degree = nothing)

The chart's monomials under a **weighted grading**: every `α` with `1 ≤ |α| ≤ order` and
`Σᵢ wᵢ αᵢ ≤ max_weighted_degree`, in MORFE's graded (grlex) storage order.

`monomial_weights` defaults to all ones and `max_weighted_degree` to `order + maximum(w) − 1`,
so the default is `all_multiindices_up_to(nvar, order; min_degree = 1)` itself (the same
object is returned). The rule, stated once, for weights that take only the two values `1` and
`w_max` (the case below): **the weighted cap never bites on a monomial with at most one coordinate of
the heaviest weight** (for such a monomial `Σ wᵢαᵢ ≤ |α| − 1 + w_max`). With three or more weight values
it can (weights `[1, 2, 3]`, order 3: `x₂² x₃` has weight 7 > 5 and is dropped);
and with the heaviest weight `w_max = order` it excludes every monomial with two of them. So
the weights `[1,…,1 (z), p,…,p (q), 1,…,1 (external)]` at `order = p` give exactly

    {z^γ : 1 ≤ |γ| ≤ p}  ∪  {z^γ q_j : |γ| ≤ p − 1}          (external coordinates count as z),

`q` to degree one and `z` to degree `p` — at `p = 5` with two `z` and two `q` coordinates, the
pure-`z` monomials to degree 5 and `z^γ q_j` with `|γ| ≤ 4`. No single linear weighted cap
gives that set (it is the total-degree cap intersected with a `q`-degree cap of one), which is
why the total degree is kept as the first clause. The set is downward closed and contains
every unit monomial, as MORFE's `validate_multiindex_set` requires.
"""
function weighted_multiindex_set(nvar::Integer, order::Integer;
        monomial_weights = nothing, max_weighted_degree = nothing)
    order >= 1 ||
        throw(ArgumentError("weighted_multiindex_set: order must be ≥ 1; got $order."))
    full = Multiindices.all_multiindices_up_to(Int(nvar), Int(order); min_degree = 1)
    monomial_weights === nothing && max_weighted_degree === nothing && return full
    weights = monomial_weights === nothing ? ones(Int, nvar) :
              collect(Int, monomial_weights)
    length(weights) == nvar || throw(DimensionMismatch(
        "monomial_weights has $(length(weights)) entries for $nvar variables."))
    all(>=(1), weights) || throw(ArgumentError(
        "monomial_weights must be positive integers; got $weights."))
    cap = max_weighted_degree === nothing ? Int(order) + maximum(weights) - 1 :
          Int(max_weighted_degree)
    cap >= maximum(weights) || throw(ArgumentError(
        "max_weighted_degree = $cap drops a unit monomial (largest weight $(maximum(weights)))."))
    return filter(α -> sum(weights .* α) <= cap, full)
end

"""
    master_set_multiindex_set(ms, order; n_external = 0, q_weight = order,
                              max_weighted_degree = nothing)

The weighted monomial set of a `MasterSet` chart over `(z…, q…, external…)`: weights `1` on
`z` and the external coordinates, `q_weight` on `q` ([`weighted_multiindex_set`](@ref)). The
default `q_weight = order` is that of a chart with kept slaves: `q` to degree one.
"""
function master_set_multiindex_set(ms::MasterSet, order::Integer; n_external::Integer = 0,
        q_weight::Integer = order, max_weighted_degree = nothing)
    weights = master_set_coordinate_weights(ms, order; n_external, q_weight)
    return weighted_multiindex_set(length(weights), order; monomial_weights = weights,
        max_weighted_degree)
end

"""
    master_set_coordinate_weights(ms, order; n_external = 0, q_weight = order) -> Vector{Int}

The weight of every reduced coordinate of a `MasterSet` chart, `(z…, q…, external…)`: `1` on
`z` and the external coordinates, `q_weight` on `q` — the grading `master_set_multiindex_set`
builds the monomial set from. The invariance cloud's graded sampler reads the same vector
(`coordinate_weights`): coordinate `j` drawn at `amplitude^weights[j]`, so `q`
sits at the scale the chart was truncated for (`|q| = O(a^p)` at the default `q_weight = p`).
"""
function master_set_coordinate_weights(
        ms::MasterSet, order::Integer; n_external::Integer = 0,
        q_weight::Integer = order)
    vcat(ones(Int, z_count(ms)), fill(Int(q_weight), q_count(ms)), ones(Int, n_external))
end

"""
    master_set_gauge(mset, ms, z_resonance_set; tolerance = 1e-10,
                     external_eigenvalues = nothing) -> ResonanceSet

The gauge of a `MasterSet` chart. At the empty word (and the
pure-drift words) it is written into the ordinary resonance flags (`inner_resonances[row,
monomial]`, the mechanism every solve already uses):

| rows | pure-`z` monomials (incl. external) | external units `e_σ` (noise seeds) | `q`-carrying monomials (`q`-degree ≥ 1) |
|:--|:--|:--|:--|
| `z` rows | the caller's `z_resonance_set`, copied | the caller's | all flagged when the caller's `z` rows are flagged everywhere (graph style), else by resonance `|⟨α,λ⟩ − λ_r| < tolerance` (normal-form style) |
| `q` rows | **unflagged** — the slaving stays in `W`, so `W(z, 0, J)` is the single-master chart | **flagged** (graph style: the kick goes to `R_q`) | **flagged** — `R_q = Λq + Σ_γ T_γ z^γ q (+ the q-degree ≥ 2 terms)` |

The default grading (`q_weight = p`) has `q`-degree ≤ 1 only. A grading with `q` at a lower weight (`q_weight = 1`: `q` at
full degree — the chain pages' every-pair chart) adds `q`-degree ≥ 2 monomials, which take the `q`-linear
column's rule; a `q`-degree ≤ 1 set is flagged exactly as before.

At every word carrying an input letter the solve borders on **every** master row, `z` and `q`, at
every monomial — graph style for the letters on the whole kept band, so the conjugate master
rows of a parametric letter are in `R` automatically — and that needs no table.

`z_resonance_set` is the resonance set the caller would hand the single-master solve, on the
`z`-only monomial set (`nz` master rows plus the external coordinates).
"""
function master_set_gauge(mset::Multiindices.MultiindexSet{NVAR}, ms::MasterSet,
        z_resonance_set; tolerance::Real = 1e-10, external_eigenvalues = nothing) where {NVAR}
    nz, ROM = z_count(ms), master_count(ms)
    n_external = NVAR - ROM
    n_external >= 0 || throw(DimensionMismatch(
        "The multiindex set has $NVAR variables for $ROM masters."))
    z_inner = z_resonance_set.inner_resonances
    size(z_inner, 1) == nz || throw(DimensionMismatch(
        "z_resonance_set has $(size(z_inner, 1)) master rows; the MasterSet has $nz z coordinates."))
    z_mset = z_resonance_set.multiindices
    length(first(z_mset.exponents)) == nz + n_external || throw(DimensionMismatch(
        "z_resonance_set is over $(length(first(z_mset.exponents))) variables; expected $(nz + n_external)."))
    graph_z = all(z_inner)
    λ_ext = external_eigenvalues === nothing ? zeros(ComplexF64, n_external) :
            collect(ComplexF64, external_eigenvalues)
    length(λ_ext) == n_external || throw(DimensionMismatch(
        "external_eigenvalues has $(length(λ_ext)) entries for $n_external external coordinates."))
    super = vcat(ComplexF64.(ms.eigenvalues), λ_ext)
    rset = Resonance.empty_resonance_set(mset, ROM)
    for (id, α) in enumerate(mset.exponents)
        q_degree = sum(α[r] for r in q_rows(ms); init = 0)
        if q_degree == 0
            zα = SVector{nz + n_external, Int}(ntuple(
                i -> i <= nz ? α[i] : α[ROM + i - nz], Val(nz + n_external)))
            zid = Multiindices.find_in_set(z_mset, zα)
            zid === nothing && throw(ArgumentError(
                "The pure-z monomial $(Tuple(α)) is not in z_resonance_set's multiindex set: " *
                "the weighted set and the z-only set disagree on the chart degree."))
            for r in 1:nz
                z_inner[r, zid] && Resonance.set_resonance!(rset, r, id, true)
            end
            # The noise seeds: the external unit monomials, flagged on the q rows (graph style).
            if sum(α) == 1 && any(!iszero, @view α[(ROM + 1):NVAR])
                for r in q_rows(ms)
                    Resonance.set_resonance!(rset, r, id, true)
                end
            end
        else
            # q-degree ≥ 2 (a grading with q below weight p; the chain's every-pair chart)
            # takes the q-linear row: the q rows flagged, the z rows by resonance
            for r in q_rows(ms)
                Resonance.set_resonance!(rset, r, id, true)
            end
            s = sum(α[i] * super[i] for i in 1:NVAR)
            for r in 1:nz
                (graph_z || abs(super[r] - s) < tolerance) &&
                    Resonance.set_resonance!(rset, r, id, true)
            end
        end
    end
    return rset
end

# The first-order pencil `(A, B)` of `stochastic_A!`/`stochastic_B!` as matrices on the
# column-major flattening of an `(n, ORD)` coefficient block. ORD = 1 keeps the model's own
# matrix types (sparse stays sparse); ORD > 1 assembles the companion blocks sparsely.
function _first_order_pencil(base::NthOrderModel{ORD}) where {ORD}
    terms = base.linear_terms
    if ORD == 1
        return -terms[1], terms[2]
    end
    n = size(terms[1], 1)
    blocks_A = [spzeros(ComplexF64, n, n) for _ in 1:ORD, _ in 1:ORD]
    blocks_B = [spzeros(ComplexF64, n, n) for _ in 1:ORD, _ in 1:ORD]
    for o in 1:(ORD - 1)
        blocks_A[o, o + 1] = sparse(ComplexF64(1) * I, n, n)
        blocks_B[o, o] = sparse(ComplexF64(1) * I, n, n)
    end
    for o in 1:ORD
        blocks_A[ORD, o] = -sparse(ComplexF64.(terms[o]))
    end
    blocks_B[ORD, ORD] = sparse(ComplexF64.(terms[end]))
    return hvcat(ntuple(_ -> ORD, ORD), permutedims(blocks_A)...),
    hvcat(ntuple(_ -> ORD, ORD), permutedims(blocks_B)...)
end

"""
    _solve_master_set_empty_word!(W, R, model, cache, ms) -> Int

Solve the `q`-carrying empty-word slots of a `MasterSet` chart — `z^γ q_j` (`|γ| ≥ 1`), and under a grading
with `q` below weight `p` every monomial of `q`-degree ≥ 2 as well — in storage order, with the deterministic homological operator bordered on the slot's resonance targets:

    [ A − s_α B    −B Y_S ] [ W_α     ]   [ −q_α ]
    [ X_Sᴴ B          0   ] [ R_{S,α} ] = [   0  ],

`q_α` the drift-channel right-hand side at the empty prefix with the unknown slot still zero
(so the `s_α W_α` transport and `A W_α` are absent from it and enter through the operator).
`s_α = ⟨α, diag R_(0)⟩` with the linear diagonal read back from `R` at `(0)` — MORFE's
convention for the external part. Returns the number of slots solved.

On a second-order model the bordered system is factorised on the dynamic stiffness
(`BorderedPencil.jl`, an exact elimination); any other order keeps the companion form.

Two restrictions, both guarded: no drift term of internal arity one (it would read the
unknown slot), and no off-diagonal linear external drift at a `q`-linear monomial carrying an
external coordinate (its transport would read a same-degree slot not yet solved).
"""
function _solve_master_set_empty_word!(
        W::StochasticParametrisation{ORD, NVAR, T},
        R::StochasticReducedDynamics{ROM},
        model::StochasticFullOrderModel,
        cache::StochasticSolveCache,
        ms::MasterSet
) where {ORD, NVAR, T, ROM}
    base = deterministic_model(model)
    any(term -> sum(term.multiindex) == 1 && term.multiplicity_external == 0,
        base.nonlinear_terms) && throw(ArgumentError(
        "A drift term of internal arity one would read the unknown q-linear slot; fold it into " *
        "the linear terms before a MasterSet solve."))
    word_set = W.poly.word_set
    mset = W.poly.multiindex_set
    drift_id = Int(Words.child_id(word_set, Words.EMPTY_WORD_ID, 0))
    empty_id = Int(Words.EMPTY_WORD_ID)
    target = _target_word(word_set, drift_id)
    decoded = cache.buffers.decoded_coupling_entries
    _decode_coupling_entries!(decoded, word_set,
        cache.plans.lower_order_coupling_shuffle_plan, target)
    Rc = R.poly.coefficients
    unit_id(i) = Multiindices.find_in_set(mset,
        SVector{NVAR, Int}(ntuple(j -> j == i ? 1 : 0, Val(NVAR))))::Int
    diagonal = [Rc[i, unit_id(i), drift_id] for i in 1:NVAR]
    external = (ROM + 1):NVAR
    offdiagonal_external = any(!iszero(Rc[i, unit_id(j), drift_id])
    for j in external for i in 1:NVAR if i != j)
    A, B = _first_order_pencil(base)
    n = size(W)
    dim = n * ORD
    Y = reshape(cache.border.master_state_modes, dim, ROM)
    X = reshape(cache.border.left_state_modes, dim, ROM)
    BY = B * Y
    XB = X' * B
    solved = 0
    for (id, α) in enumerate(mset.exponents)
        (sum(α) >= 2 && sum(α[r] for r in q_rows(ms)) >= 1) || continue
        offdiagonal_external && any(!iszero, @view α[external]) &&
            throw(ArgumentError(
                "The external drift has an off-diagonal linear part and the q-linear monomial " *
                "$(Tuple(α)) carries an external coordinate: its transport reads a same-degree " *
                "slot the storage order has not solved yet. Not supported by the MasterSet solve."))
        R_coefficient = _coefficient(R, id, drift_id)
        fill!(@view(R_coefficient[1:ROM]), zero(eltype(R_coefficient)))
        _assemble_stochastic_rhs_predecoded!(cache.buffers.rhs, model, W, R, id, target,
            decoded, cache; include_current_known_rows = true)
        s = sum(α[i] * diagonal[i] for i in 1:NVAR)
        S = cache.border.resonance_targets[id]
        pencil = _pencil_border(base, Y[:, S], X[:, S], -1)
        solution = if pencil === nothing
            lu([A - s * B -BY[:, S]; XB[S, :] zeros(T, length(S), length(S))]) \
            vcat(-vec(cache.buffers.rhs), zeros(T, length(S)))
        else
            vcat(_pencil_solve(
                pencil, _pencil_factor(pencil, s), s, -vec(cache.buffers.rhs),
                zeros(T, length(S)))...)
        end
        W_coefficient = _coefficient(W, id, empty_id)
        W_coefficient .= reshape(solution[1:dim], n, ORD)
        for (row, target_row) in enumerate(S)
            R_coefficient[target_row] = solution[dim + row]
        end
        any(!iszero, R_coefficient) &&
            (cache.activity.active_reduced_words[drift_id] = true)
        _update_coefficient_activity!(cache, W_coefficient, id, empty_id)
        solved += 1
    end
    return solved
end

# The deterministic containers of a MasterSet chart on the weighted set: the pure-z (and
# external) monomials from MORFE's z-only chart, the q units from the companion modes.
function _embed_master_set_seed(Wz::Parametrisation, Rz::ReducedDynamics, ms::MasterSet,
        mset::Multiindices.MultiindexSet{NVAR}, ORD::Int) where {NVAR}
    nz, ROM = z_count(ms), master_count(ms)
    n_external = NVAR - ROM
    z_mset = Wz.poly.multiindex_set
    n = size(Wz.poly.coefficients, 1)
    T = promote_type(eltype(Wz.poly.coefficients), eltype(Rz.poly.coefficients), eltype(ms.right))
    W, R = create_parametrisation_method_objects(mset, ORD, n, ROM, n_external, T)
    Wc, Rc = W.poly.coefficients, R.poly.coefficients
    for (id, α) in enumerate(mset.exponents)
        q_degree = sum(α[r] for r in q_rows(ms); init = 0)
        if q_degree == 0
            zα = SVector{nz + n_external, Int}(ntuple(
                i -> i <= nz ? α[i] : α[ROM + i - nz], Val(nz + n_external)))
            zid = Multiindices.find_in_set(z_mset, zα)
            zid === nothing && throw(ArgumentError(
                "The pure-z monomial $(Tuple(α)) is missing from the z-only chart's set."))
            @views Wc[:, :, id] .= Wz.poly.coefficients[:, :, zid]
            @views Rc[1:nz, id] .= Rz.poly.coefficients[1:nz, zid]
            @views Rc[(ROM + 1):NVAR, id] .= Rz.poly.coefficients[(nz + 1):(nz + n_external), zid]
        elseif sum(α) == 1
            j = findfirst(==(1), α) - nz
            λ = ms.eigenvalues[nz + j]
            @views Wc[:, 1, id] .= ms.right[:, nz + j]
            for o in 2:ORD
                if ms.right_derivatives === nothing
                    @views Wc[:, o, id] .= λ^(o - 1) .* ms.right[:, nz + j]
                else
                    @views Wc[:, o, id] .= ms.right_derivatives[:, o - 1, nz + j]
                end
            end
            Rc[nz + j, id] = λ
        end
    end
    return W, R
end

@doc raw"""
    solve_cohomological_problem(model, ms::MasterSet, z_mset, z_resonance_set;
        q_weight = p, max_weighted_degree = nothing, resonance_tolerance = 1e-10, max_word_degree | joint_order,
        word_degree_caps = nothing, letter_weights = nothing, word_rule = :all, conjugate_permutation = nothing,
        show_progress = false) -> (W, R)

The **multi-master** stochastic solve: masters `y = (z, q)` from `ms`, the chart over
the weighted set `master_set_multiindex_set(ms, p; n_external, q_weight)` (`p` the degree of
`z_mset`), the gauge [`master_set_gauge`](@ref). `z_mset` and `z_resonance_set` are exactly what
the caller would hand the single-master solve over the `z` columns; the deterministic seed is
that solve's (MORFE's chart over `z`), embedded, and the `q`-linear empty-word slots are solved
by `_solve_master_set_empty_word!` before the word traversal, which is the unchanged one. The gauge's resonance test
reads the external coordinates' own rates off that seed (zero for a frozen scale σ).

With `q` empty this *is* the single-master call (`solve_cohomological_problem(model, z_mset,
λ_z, Y_z, X_z, z_resonance_set; …)`), bit-identical by construction.

Truncation: `max_word_degree` (the rectangle) or `joint_order` (`|α| + degree(I) ≤ N` on the
**total** degree `|α|` of the weighted set's monomials — the weights select the monomials, the
joint cap stays unweighted, so the per-monomial caps stay monotone in the degree as the cache
requires). `conjugate_permutation` is refused with a non-empty `q` (the conjugate fill needs
phase-aligned modes on every master pair; not implemented).

# The letter words

Every slot `(γ, I)` whose word `I` carries an input letter borders on **every** master row, `z`
and `q`, at every monomial — so `X_keptᴴ B W_{γ,I} = 0` (to round-off) and the kept band's letter
content is in `R`. `W` keeps the deterministic empty-word slaving (S3: `W(z, 0)` is still the
single-master chart) and, at letter words, only the content outside the kept band. Under
`word_rule = :input` with `q` every transverse pair this is the projected Stratonovich SDE on
`(z, q)` (the kept-band theorem).

# Keyword arguments

Only the ten in the signature. The single-master solve's other keywords (`deterministic_solution`, `deep_r`, `word_set`, the
`memory_*` keywords, `truncation_report`, `external_eigenvalues`) are not accepted here and stop the call with a
`MethodError`: the deterministic seed is computed inside, and the truncation report follows `show_progress`.
"""
function solve_cohomological_problem(
        model::StochasticFullOrderModel,
        ms::MasterSet,
        z_mset::Multiindices.MultiindexSet,
        z_resonance_set;
        kwargs...
)
    return _solve_master_set(model, ms, z_mset, z_resonance_set, true; kwargs...)
end

"""
    _chart_gauge_solve(model, ms, z_mset, z_resonance_set; kwargs...) -> (W, R)

The **chart-gauge ablation** (the earlier `MasterSet` solve): the same solve
with the letter words bordered by the resonance set of [`master_set_gauge`](@ref) instead of on
every master row, so the kept band's letter content stays in `W`. Internal and test-only — its
one caller is the test suite's ablation; it is the gauge that fails (the
kept-band content it leaves in `W` has no drift equation under `:input`) and never a result.
"""
function _chart_gauge_solve(
        model::StochasticFullOrderModel, ms::MasterSet, z_mset, z_resonance_set;
        kwargs...)
    _solve_master_set(model, ms, z_mset, z_resonance_set, false; kwargs...)
end

function _solve_master_set(
        model::StochasticFullOrderModel,
        ms::MasterSet,
        z_mset::Multiindices.MultiindexSet{NZ},
        z_resonance_set,
        border_letters_on_masters::Bool;
        q_weight::Union{Nothing, Integer} = nothing,
        max_weighted_degree = nothing,
        resonance_tolerance::Real = 1e-10,
        max_word_degree::Union{Nothing, Int} = nothing,
        joint_order::Union{Nothing, Int} = nothing,
        word_degree_caps::Union{Nothing, AbstractVector{<:Integer}} = nothing,
        letter_weights::Union{Nothing, Vector{Int}} = nothing,
        word_rule::Symbol = :all,
        conjugate_permutation = nothing,
        show_progress::Bool = false
) where {NZ}
    # `external_eigenvalues` and `truncation_report` are not keywords: the externals' eigenvalues are read off the
    # deterministic seed below (audit row 10), the report follows `show_progress`; `show_progress` defaults to `false`
    truncation_report = show_progress
    nz, nq = z_count(ms), q_count(ms)
    z_cols = 1:nz
    left_derivatives_z = ms.left_derivatives === nothing ? nothing :
                         ms.left_derivatives[:, :, z_cols]
    right_derivatives_z = ms.right_derivatives === nothing ? nothing :
                          ms.right_derivatives[:, :, z_cols]
    if nq == 0
        return solve_cohomological_problem(
            model, z_mset, ms.eigenvalues, ms.right, ms.left,
            z_resonance_set; max_word_degree, joint_order, word_degree_caps, letter_weights,
            word_rule, master_modes_derivatives = right_derivatives_z,
            left_modes_derivatives = left_derivatives_z, conjugate_permutation, show_progress)
    end
    conjugate_permutation === nothing || throw(ArgumentError(
        "conjugate_permutation is not supported by the MasterSet solve with q ≠ ∅ (it needs " *
        "phase-aligned modes on every master pair); pass nothing."))
    n_external = NZ - nz
    n_external >= 0 || throw(DimensionMismatch(
        "z_mset has $NZ variables for $nz z coordinates."))
    degrees = [sum(α) for α in z_mset]
    order = maximum(degrees)
    z_mset == Multiindices.all_multiindices_up_to(NZ, order; min_degree = 1) || throw(
        ArgumentError("The MasterSet solve needs the z-only set to be the full total-degree set " *
                      "to its degree $order (the weighted set's pure-z block is built from it)."))
    mset = master_set_multiindex_set(ms, order; n_external,
        q_weight = q_weight === nothing ? order : Int(q_weight), max_weighted_degree)
    truncation = _resolve_truncation(mset, max_word_degree, joint_order, word_degree_caps)
    ROM = nz + nq
    resonance_set = master_set_gauge(mset, ms, z_resonance_set;
        tolerance = resonance_tolerance)
    _validate_stochastic_solve_inputs(
        model, mset, ms.eigenvalues, ms.left, ms.left_derivatives,
        resonance_set, truncation.max_word_degree)
    if truncation.joint !== nothing && truncation_report
        _report_joint_truncation(stdout, truncation.joint,
            letter_weights === nothing ? Words.default_letter_weights(load_count(model)) :
            letter_weights)
    end
    Wz, Rz = _deterministic_seed(
        model, z_mset, ms.eigenvalues[z_cols], ms.right[:, z_cols],
        ms.left[:, z_cols], z_resonance_set; master_modes_derivatives = right_derivatives_z,
        left_modes_derivatives = left_derivatives_z, show_progress)
    # the externals' own rates (audit row 10): R's external row i on its own coordinate e_{nz+i}; σ frozen gives 0 and
    # leaves the gauge above as it is
    λ_ext = ComplexF64[let e = Multiindices.find_in_set(z_mset,
                               SVector{NZ, Int}(ntuple(j -> j == nz + i ? 1 : 0, Val(NZ))))
                           e === nothing ? zero(ComplexF64) : ComplexF64(Rz.poly.coefficients[nz + i, e])
                       end for i in 1:n_external]
    any(!iszero, λ_ext) && (resonance_set = master_set_gauge(mset, ms, z_resonance_set;
        tolerance = resonance_tolerance, external_eigenvalues = λ_ext))
    deterministic_W, deterministic_R = _embed_master_set_seed(
        Wz, Rz, ms, mset, model_order(model))
    return _extend_deterministic_solution(model, deterministic_W, deterministic_R, ms.left,
        ms.left_derivatives, resonance_set; truncation.max_word_degree,
        word_degree_caps = truncation.word_degree_caps, letter_weights, word_rule,
        conjugate_permutation = nothing, show_progress, truncation_report,
        master_set = ms, border_letters_on_masters)
end
