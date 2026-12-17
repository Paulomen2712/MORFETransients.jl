# =============================================================================
# Stochastic solve cache: per-arity factorisations, per-term workspaces, buffers
# =============================================================================
#
# Everything a solve needs precomputed, and every `_build_*` that precomputes it -- as
# against `Solve.jl` and `SolveTraversal.jl`, which consume all of it and build none of
# it. The bundles and their builders stay in one file because the bundle field is where
# the builder's output shape is declared; splitting them would put the two halves of
# each decision in different places.
#
# Four bundles, split by lifetime and by who writes them, not by topic:
#
#   border    read-only: the mass factorisation, the lifted modes, the resonance blocks
#   plans     read-only: shuffle and factorisation plans, per-model letter tables
#   activity  written during a solve, to record what has been solved
#   buffers   written during a solve, as scratch
#
# `buffers` is exactly the set a second thread would need its own copy of. That is what
# the split is for, and it is why a bundle that looks thematically mixed is not.

struct StochasticNonlinearArityCache{MIF, SP}
    internal_arity::Int
    multiindex_factorisations::MIF
    shuffle_plan::SP
end

"""Contiguous per-monomial storage for stochastic multiindex factorisations."""
struct StochasticMultiindexFactorisationPlan{Q}
    starts::Vector{Int}
    lengths::Vector{Int}
    entries::Vector{NTuple{Q, Int}}
end

Base.length(plan::StochasticMultiindexFactorisationPlan) = length(plan.starts)

@inline function Base.getindex(
        plan::StochasticMultiindexFactorisationPlan,
        monomial_id::Integer
)
    id = Int(monomial_id)
    checkbounds(plan.starts, id)
    first_entry = @inbounds plan.starts[id]
    count = @inbounds plan.lengths[id]
    return @view plan.entries[first_entry:(first_entry + count - 1)]
end

"""
Per-term stochastic assembly resources.

`symmetry_groups` labels the argument slots `f!` may be permuted across: slots
sharing a label are interchangeable. A symmetric term uses `derivative_orders`;
a fully asymmetric one gets all-distinct labels, making every ordering its own
orbit.
"""
struct StochasticNonlinearTermCache{TM, DO, AC, WS, SG}
    term::TM
    derivative_orders::DO
    arity_cache::AC
    workspace::WS
    symmetry_groups::SG
end

"""
Operators for the bordered coefficient solve, all read-only after construction.

`master_state_modes` and `left_state_modes` are `(model dimension, ORD, ROM)`: the
right and left eigenmodes lifted to full state vectors. `resonance_targets[γ]` lists
the master rows that monomial `γ` borders on, and `resonance_factorisations[γ]` is the
`lu` of the corresponding sub-block, or `nothing` when the list is empty.

The solve borders **at every word**: the deterministic resonance set chooses *which*
monomials, so a monomial that is not resonant writes nothing to `R` at any word, and a
resonant one writes its master content into `R` at the word it was reached by — the
reduced dynamics of the manifold, not of the chart's first level (the `R` the deep-`R`
runtime and the signature evaluators read; the propagated evaluators read its level-1 part,
which no border rule changes).
"""
struct StochasticBorderOperators{T, MF, RF, KF}
    mass_factorisation::MF
    master_state_modes::Array{T, 3}
    left_state_modes::Array{T, 3}
    resonance_targets::Vector{Vector{Int}}
    resonance_factorisations::RF
    # The `MasterSet` solve's letter words: at
    # every word carrying an input letter (`kept_letter_words[word_id]`) the slot borders on EVERY
    # master row, whatever the monomial — the kept band's letter content goes to `R`, the chart
    # keeps only the tail there. Empty for a single-master solve (and for the test-only chart-gauge
    # ablation, `_chart_gauge_solve`); the three fields then never enter.
    kept_letter_words::Vector{Bool}
    kept_targets::Vector{Int}
    kept_factorisation::KF
end

# The words at which a `MasterSet` solve borders on every master row: those carrying at
# least one input letter. The empty word and the pure-drift words `(0), (0,0), …` are the
# deterministic chart's and keep the caller's resonance set.
function _letter_word_mask(word_set::Words.WordSet)
    Bool[any(!=(0), Words.letters(w)) for w in word_set.words]
end

"""
Combinatorial plans and per-model tables consumed by right-hand-side assembly.

Everything here is a pure function of the model, the multiindex set and the word set,
built once and never written during a solve. `noise_*` entries are indexed by Brownian
letter; the two `*_nonlinear_term_caches` are indexed by nonlinear term.
"""
struct StochasticAssemblyPlans{TSP, LCT, EU, DNTC, NNTC, NLO}
    lower_order_coupling_shuffle_plan::TSP
    lower_order_coupling_terms::LCT
    external_unit_vectors::EU
    drift_nonlinear_term_caches::DNTC
    noise_nonlinear_term_caches::NNTC
    noise_linear_orders::NLO
end

"""
Which coefficient slots are live, and which the truncation excludes.

The only bundle written during a solve besides the buffers, and the two are written
for different reasons: this one records what has been solved, the buffers hold scratch.
`active_coefficients` is `(ORD, monomial, word)`; the rest are indexed by word or by
monomial as named.
"""
struct StochasticActivityMask
    active_coefficients::Array{Bool, 3}
    # The same idea as `active_coefficients`, but per *word* rather than per slot.
    #
    # `false` is a guarantee that `R.coefficients[:, :, word]` is identically zero;
    # `true` only means it may not be. That asymmetry is what makes the flag safe to
    # maintain monotonically — writes set it, nothing clears it — so a slot zeroed
    # later leaves a conservative `true` behind rather than a wrong `false`.
    #
    # It pays off because `reduced_word_id` is *fixed* for the whole `coupling_terms`
    # loop in `_accumulate_decoded_coupling_entry!`. Without it, a structurally empty
    # `R` at that word is rediscovered by `iszero(reduced_value)` once per coupling
    # term; with it, one test skips the entire loop.
    #
    # Built by **scanning `R`** at cache construction and updated at the write sites.
    # The resonance set makes this sparse (a non-resonant monomial writes no `R`); the scan keeps it correct
    # for supplied reduced dynamics as well.
    active_reduced_words::Vector{Bool}
    # Per-monomial word truncation. Slot `(., γ, I)` is retained only while
    # `word_degrees[I] <= word_degree_caps[γ]`. The rule is *static* — it comes
    # from the caller, not from what a solve produced — so it is ANDed into
    # `active_coefficients` at every site that writes activity rather than read
    # again on the hot path: the kernels already skip inactive slots, and a
    # second array read per factorisation slot would be paid on every `f!`
    # candidate for a bound that cannot change during the solve.
    word_degree_caps::Vector{Int}
    # Aliases `word_set.degrees`. Held here so the truncation test is one load from
    # the mask it is ANDed into, rather than a hop through the polynomial to the set.
    # Read-only: the owner is the `WordSet`, which builds it once at construction.
    word_degrees::Vector{Int}
    # `[empty word, Word(0)]` — the slots seeded from the deterministic solution
    # and therefore skipped by the traversal. `_seeded_word_ids` is shared with
    # the seeding site so both sites always agree.
    #
    # A `Vector` rather than a tuple so a test can empty it and make the
    # stochastic machinery re-derive what it normally inherits. That comparison
    # is the only cross-check the two solvers have, and it was unwritable while
    # the ids were a `const` and a scalar field. Membership is tested once per
    # target word, in the middle loop, so the vector costs nothing measurable.
    seeded_word_ids::Vector{Int}
end

"""
Mutable per-solve scratch, and the only part of the cache a solve writes for its own
sake rather than to record a result.

That is the whole reason it is a bundle: it is exactly the set that would have to be
cloned per worker to run the traversal on more than one thread. Everything else in
`StochasticSolveCache` is read-only after construction and shareable as-is.
"""
struct StochasticSolveBuffers{T}
    rhs::Matrix{T}
    raw_transport::Matrix{T}
    # Scratch for the top derivative slice of `B * raw_transport`, owned by
    # `subtract_stochastic_B!`. Only the top slice needs separate storage so the
    # `mul!` accumulates from zero rather than from the right-hand side.
    transport_top::Vector{T}
    # Three force buffers with three distinct lifetimes. Keeping them separate
    # is what makes the ordering safe — do not merge them to save a vector.
    #
    # term_force        scratch inside `_accumulate_multilinear_factorisations!`,
    #                   valid only within one `f!` call.
    # linear_force      owned by `add_full_order_noise_coefficient!` for the
    #                   linear noise blocks.
    # accumulated_force owned by `_add_nonlinear_force!`.
    term_force::Vector{T}
    linear_force::Vector{T}
    accumulated_force::Vector{T}
    reduced_solution::Vector{T}
    # Decoded once per target word and replayed across every monomial. The
    # buffer is capacity-sized when the cache is built so refilling it in the
    # solve traversal remains allocation-free.
    decoded_coupling_entries::Vector{DecodedCouplingEntry}
end

"""
Everything the stochastic traversal needs, in four bundles by lifetime and by who
writes them.

| bundle | written during a solve? | indexed on |
|:-------|:------------------------|:-----------|
| `border` | no | master mode / monomial |
| `plans` | no | monomial, word, Brownian letter |
| `activity` | yes — records what has been solved | (ORD, monomial, word) |
| `buffers` | yes — scratch | one coefficient slot at a time |

The split is by *ownership*, not by topic: `buffers` is the set a second thread would
need its own copy of, and the other three can be shared unchanged.
"""
struct StochasticSolveCache{T, BO, AP}
    border::BO
    plans::AP
    activity::StochasticActivityMask
    buffers::StochasticSolveBuffers{T}
end

function _master_state_modes(
        W::StochasticParametrisation{ORD, NVAR, T},
        ROM::Int
) where {ORD, NVAR, T}
    Y = zeros(T, size(W), ORD, ROM)
    for component in 1:ROM
        exponent = SVector{NVAR, Int}(
            ntuple(i -> i == component ? 1 : 0, Val(NVAR)))
        monomial_id = Multiindices.find_in_set(W.poly.multiindex_set, exponent)::Int
        @views Y[:, :, component] .= _coefficient(W, monomial_id, Words.EMPTY_WORD_ID)
    end
    return Y
end

function _left_state_modes(
        base,
        left_eigenmodes,
        left_modes_derivatives,
        ::Type{T}
) where {T}
    ORD = model_order(base)
    model_size = model_dimension(base)
    ROM = size(left_eigenmodes, 2)
    X = zeros(T, model_size, ORD, ROM)

    @views X[:, ORD, :] .= left_eigenmodes
    if ORD > 1
        @views X[:, 1:(ORD - 1), :] .= left_modes_derivatives
    end
    return X
end

function _nonlinear_candidate_indices(mset::Multiindices.MultiindexSet)
    # Lower bound 1, matching `_lower_order_coupling_terms`: the zero multiindex is
    # rejected at validation, so on the sets the solver accepts this selects the same
    # indices as 0 did -- and on any other set it declines to select a phantom monomial.
    return [Multiindices.indices_in_box_with_bounded_degree(
                mset, target, 1, sum(target) + 1)
            for target in mset]
end

function _nonlinear_multiindex_factorisations(
        mset::Multiindices.MultiindexSet{N},
        arity::Val{Q},
        candidate_indices
) where {N, Q}
    monomial_count = length(mset)
    starts = Vector{Int}(undef, monomial_count)
    lengths = Vector{Int}(undef, monomial_count)
    entries = NTuple{Q, Int}[]
    scratch = Vector{Int}(undef, Q)
    for monomial_id in eachindex(mset.exponents)
        starts[monomial_id] = length(entries) + 1
        entry_count_before = length(entries)
        _append_asymmetric_factor_tuples!(
            entries,
            scratch,
            mset.exponents,
            SVector{N, Int}(mset[monomial_id]),
            candidate_indices[monomial_id],
            Q,
            zero(SVector{N, Int}),
            arity
        )
        lengths[monomial_id] = length(entries) - entry_count_before
    end
    return StochasticMultiindexFactorisationPlan{Q}(
        starts, lengths, entries)
end

function _append_asymmetric_factor_tuples!(
        entries::Vector{NTuple{Q, Int}},
        scratch::Vector{Int},
        exponents,
        target::SVector{N, Int},
        candidate_indices,
        remaining_slots::Int,
        current_sum::SVector{N, Int},
        q::Val{Q}
) where {N, Q}
    if iszero(remaining_slots)
        current_sum == target && push!(
            entries, ntuple(slot -> scratch[slot], q))
        return nothing
    end
    slot = Q - remaining_slots + 1
    @inbounds for factor_id in candidate_indices
        new_sum = current_sum + exponents[factor_id]
        any(new_sum .> target) && continue
        scratch[slot] = factor_id
        _append_asymmetric_factor_tuples!(
            entries,
            scratch,
            exponents,
            target,
            candidate_indices,
            remaining_slots - 1,
            new_sum,
            q
        )
    end
    return nothing
end

function _nonlinear_arities(model::StochasticFullOrderModel)
    arities = Int[]
    for term in deterministic_model(model).nonlinear_terms
        push!(arities, sum(term.multiindex))
    end
    for noise in model.diffusions
        for term in noise.nonlinear_terms
            push!(arities, sum(term.multiindex))
        end
    end
    sort!(unique!(arities))
    return arities
end

"""
    _solver_shuffle_plan(word_set, Val(Q)) -> ShufflePlan

The solver's shuffle plans: pruned of every factorisation with a time-leading factor (Theorem A,
`Words.build_shuffle_plan(…; prune_time_leading = true)`). The pruned
multiplicities are small, so the plan is built with `Int` counters and rebuilt with the
conservative width (`shuffle_counter_type`, `BigInt` for long words) only if a count overflows.
"""
function _solver_shuffle_plan(word_set::Words.WordSet, ::Val{Q}) where {Q}
    return _cached_solver_artifact(:shuffle, _word_set_key(word_set), Q, Words._THEOREM_A[]) do
        _solver_shuffle_plan_build(word_set, Val(Q))
    end
end

function _solver_shuffle_plan_build(word_set::Words.WordSet, ::Val{Q}) where {Q}
    Words._THEOREM_A[] || return Words.build_shuffle_plan(word_set, Val(Q);
        MT = Words.shuffle_counter_type(word_set, Val(Q)))
    try
        return Words.build_shuffle_plan(word_set, Val(Q); MT = Int, prune_time_leading = true)
    catch err
        err isa OverflowError || rethrow()
        return Words.build_shuffle_plan(word_set, Val(Q);
            MT = Words.shuffle_counter_type(word_set, Val(Q)), prune_time_leading = true)
    end
end

"""
    _build_nonlinear_arity_cache(
        mset, word_set, internal_arity, candidate_indices; shuffle_plan=nothing)

Build the per-arity factorisation plans. `shuffle_plan` supplies an already-built
plan of this arity instead of building a second one; shuffle plans are read-only
after construction, so sharing one is safe.
"""
function _build_nonlinear_arity_cache(
        mset::Multiindices.MultiindexSet,
        word_set::Words.WordSet,
        internal_arity::Int,
        candidate_indices;
        shuffle_plan = nothing
)
    arity = Val(internal_arity)
    plan = shuffle_plan === nothing ? _solver_shuffle_plan(word_set, arity) : shuffle_plan
    factorisations = _cached_solver_artifact(
        :factorisations, _multiindex_set_key(mset), internal_arity,
        candidate_indices) do
        _nonlinear_multiindex_factorisations(mset, arity, candidate_indices)
    end
    return StochasticNonlinearArityCache(internal_arity, factorisations, plan)
end

# -----------------------------------------------------------------------------
# The arity caches on disk (opt-in)
# -----------------------------------------------------------------------------

"""
    MORFETRANSIENTS_ARITY_CACHE

Opt-in persistence of the solver's combinatorial plans — the shuffle plans of the word set and the
multiindex factorisations of the monomial set, built by `_build_stochastic_solve_cache` for every
solve. With the environment variable
`MORFETRANSIENTS_ARITY_CACHE` set to `"1"` (the directory `~/.cache/morfetransients/`) or to a
directory, each plan is looked up by a key of what determines it — the word set's words, letter
weights and noise count, or the monomial set's exponents and the candidate indices; the arity; the
Theorem-A pruning flag — first in this process, then on disk, and built and written only when
absent. A plan read back is the plan built (`==`, serialised with `Serialization`), so the solve is
bitwise the same. Unset (the default), nothing is read or written. The files carry the Julia and
plan-format versions in their directory; clear the directory after changing a plan builder.
"""
const ARITY_CACHE_ENV = "MORFETRANSIENTS_ARITY_CACHE"
const _ARITY_CACHE_FORMAT = 1
# in-process memo: the hash of the key → (the full key, the plan); a hit compares the full key (code review #27), as the disk
# cache does, so a hash collision reads as a miss
const _ARITY_MEMO = Dict{Tuple{Symbol, UInt64}, Tuple{Any, Any}}()
const _ARITY_MEMO_LOCK = ReentrantLock()

function _arity_cache_dir()
    v = get(ENV, ARITY_CACHE_ENV, "")
    (isempty(v) || v == "0") && return nothing
    root = v == "1" ? joinpath(homedir(), ".cache", "morfetransients") : v
    return joinpath(root, "plans_v$(_ARITY_CACHE_FORMAT)_julia$(VERSION.major).$(VERSION.minor)")
end
function _word_set_key(word_set::Words.WordSet)
    ([collect(Int, w.letters) for w in word_set.words],
        copy(word_set.letter_weights), word_set.noise_count)
end
function _multiindex_set_key(mset::Multiindices.MultiindexSet)
    [collect(Int, e) for e in mset.exponents]
end

function _cached_solver_artifact(build, kind::Symbol, parts...)
    dir = _arity_cache_dir()
    dir === nothing && return build()
    full = (kind, parts...)
    key = (kind, hash(full))
    hit = lock(() -> get(_ARITY_MEMO, key, nothing), _ARITY_MEMO_LOCK)
    hit === nothing || hit[1] != full || return hit[2]
    file = joinpath(dir, string(kind, "_", string(key[2]; base = 16), ".jls"))
    value = nothing
    if isfile(file)
        stored = try
            Serialization.deserialize(file)
        catch err
            err isa InterruptException && rethrow()
            @warn "MORFETransients: could not read the arity cache file; the plan is built again" file err   # audit row 11
            nothing
        end
        # the full key is stored beside the value: a hash collision reads as a miss
        stored isa Tuple && length(stored) == 2 && stored[1] == (kind, parts...) &&
            (value = stored[2])
    end
    if value === nothing
        value = build()
        try
            mkpath(dir)
            tmp = string(file, ".tmp", getpid())
            Serialization.serialize(tmp, ((kind, parts...), value))
            mv(tmp, file; force = true)
        catch err
            @warn "MORFETransients: could not write the arity cache" file err
        end
    end
    lock(() -> (_ARITY_MEMO[key] = (full, value)), _ARITY_MEMO_LOCK)
    return value
end

function _active_linear_orders(noise)
    orders = Int[]
    for (derivative_order, matrix) in enumerate(noise.linear_terms)
        _has_nonzero(matrix) && push!(orders, derivative_order)
    end
    return orders
end

function _find_nonlinear_arity_cache(arity_caches, internal_arity::Int)
    for arity_cache in arity_caches
        arity_cache.internal_arity == internal_arity && return arity_cache
    end
    error("Missing stochastic nonlinear cache for arity $internal_arity.")
end

# A term not built with `fully_asymmetric = true` is evaluated once per unordered
# choice of its same-order slots (and of its external slots), times the orbit's size. That is right only if `f!` is symmetric
# in those slots; a term such as a₁b₂ built with the default gave a wrong chart with no error. Probe it once, here: evaluate
# `f!` on fixed pseudo-random arguments and with each adjacent pair of same-group slots swapped.
_probe_value(::Type{T}, k::Int, s::Int) where {T} =
    T <: Complex ? T(sin(1.37k + 0.71s + 0.3), cos(2.11k + 0.29s + 0.1)) : T(sin(1.37k + 0.71s + 0.3))
function _probe_term_symmetry(term::MultilinearMap, derivative_orders, n::Int, n_external::Int, ::Type{T}) where {T}
    symmetry_type(term) isa FullyAsymmetric && return nothing
    q = length(derivative_orders)
    e = term.multiplicity_external
    pairs = [(i, i + 1) for i in 1:(q - 1) if derivative_orders[i] == derivative_orders[i + 1]]
    e >= 2 && append!(pairs, [(q + i, q + i + 1) for i in 1:(e - 1)])
    isempty(pairs) && return nothing
    (n > 0 && (e == 0 || n_external > 0)) || return nothing
    args = Any[[_probe_value(T, k, s) for k in 1:n] for s in 1:q]
    append!(args, [SVector{n_external, T}(ntuple(k -> _probe_value(T, k, q + s), n_external)) for s in 1:e])
    f0 = zeros(T, n)
    term.f!(f0, args...)
    for (i, j) in pairs
        swapped = copy(args)
        swapped[i], swapped[j] = args[j], args[i]
        f1 = zeros(T, n)
        term.f!(f1, swapped...)
        d = norm(f1 .- f0)
        d <= 1.0e-12 * max(norm(f0), norm(f1)) || throw(ArgumentError(
            "the nonlinear term $(term) is not symmetric in its slots $i and $j (" *
            (j <= q ? "both of derivative order $(derivative_orders[i] - 1)" : "both external") *
            "): swapping them changes f! by $(d) on $(max(norm(f0), norm(f1))). The solver evaluates a term that is not " *
            "declared fully asymmetric once per unordered choice of those slots; build it with `fully_asymmetric = true`."))
    end
    return nothing
end
_probe_term_symmetry(term, derivative_orders, n, n_external, ::Type) = nothing

function _build_nonlinear_term_cache(
        term::AbstractMultilinearMap,
        arity_caches,
        ::Type{T};
        probe_size::Union{Nothing, Tuple{Int, Int}} = nothing
) where {T}
    derivative_orders = _derivative_orders(term)
    probe_size === nothing || _probe_term_symmetry(term, derivative_orders, probe_size..., T)
    # Rejected here, once, at build: `_joint_orbit_multiplicity` takes factorials
    # of the slot-group sizes, and this is the largest arity whose factorial still
    # fits in `Int64`. Caught here it names the term; caught in the multiplicity it
    # would be an `OverflowError` from the middle of the hot path.
    length(derivative_orders) <= 20 || throw(ArgumentError(
        "Nonlinear term of arity $(length(derivative_orders)) exceeds 20, " *
        "the largest arity whose orbit factorials fit in Int64."))
    arity_cache = _find_nonlinear_arity_cache(
        arity_caches, length(derivative_orders))
    symmetry_groups = symmetry_type(term) isa FullyAsymmetric ?
                      ntuple(identity, length(derivative_orders)) : derivative_orders
    return StochasticNonlinearTermCache(
        term,
        derivative_orders,
        arity_cache,
        _build_stochastic_term_workspace(term, T),
        symmetry_groups
    )
end

function _build_nonlinear_term_caches(
        terms::Tuple,
        arity_caches,
        ::Type{T};
        probe_size::Union{Nothing, Tuple{Int, Int}} = nothing
) where {T}
    return map(terms) do term
        _build_nonlinear_term_cache(term, arity_caches, T; probe_size)
    end
end

function _build_resonance_factorisations(
        master_border::Matrix,
        resonance_targets::Vector{Vector{Int}}
)
    return map(resonance_targets) do targets
        isempty(targets) ?
        nothing :
        lu(master_border[targets, targets])
    end
end

_word_set_max_degree(word_set::Words.WordSet) = length(word_set.degree_offsets) - 2

"""
    _monomial_word_degree_caps(mset, default_cap, caps) -> Vector{Int}

One stochastic word-degree cap per monomial: `caps === nothing` is the uniform cap
(`default_cap` at every monomial — the rectangle `max_word_degree`), a `Vector{Int}` is
taken as given after validation (one entry per monomial, `0 ≤ cap ≤ default_cap`,
non-increasing in the monomial degree — the joint rule `joint_order − |γ|` of
[`joint_truncation`](@ref) is one). `_slot_is_retained` reads the vector; the cost benchmark
reports what it buys as `Nw * M / N_pair`.
"""
function _monomial_word_degree_caps(
        mset::Multiindices.MultiindexSet,
        default_cap::Int,
        caps
)
    monomial_degrees = Int[sum(exponent) for exponent in mset]
    caps === nothing && return fill(default_cap, length(monomial_degrees))
    caps isa AbstractVector{<:Integer} || throw(ArgumentError(
        "word_degree_caps must be nothing or a vector with one cap per monomial " *
        "(the dictionary of anchors was retired); got $(typeof(caps))."))
    resolved = Vector{Int}(caps)
    length(resolved) == length(monomial_degrees) || throw(ArgumentError(
        "word_degree_caps has $(length(resolved)) entries for $(length(monomial_degrees)) monomials."))
    for (index, cap) in enumerate(resolved)
        0 <= cap <= default_cap || throw(ArgumentError(
            "word_degree_caps[$index] = $cap is outside 0:$default_cap (max_word_degree)."))
    end
    for index in 2:length(resolved)
        (monomial_degrees[index] > monomial_degrees[index - 1] &&
         resolved[index] > resolved[index - 1]) &&
            throw(ArgumentError(
                "word_degree_caps must be non-increasing in the monomial degree; monomial $index " *
                "(degree $(monomial_degrees[index])) is capped at $(resolved[index]) after a cap of " *
                "$(resolved[index - 1]) at degree $(monomial_degrees[index - 1])."))
    end
    return resolved
end

"""
    _slot_is_retained(cache, monomial_id, word_id) -> Bool

Whether the per-monomial word truncation keeps `(monomial_id, word_id)`.
Excluded slots are never solved and must be left exactly zero: the coupling
kernel reads `R` without consulting the activity mask.
"""
@inline function _slot_is_retained(
        cache::StochasticSolveCache,
        monomial_id::Int,
        word_id::Int
)
    activity = cache.activity
    return @inbounds activity.word_degrees[word_id] <=
                     activity.word_degree_caps[monomial_id]
end

function _initialise_coefficient_activity(
        W::StochasticParametrisation,
        word_degree_caps = nothing
)
    coefficients = W.poly.coefficients
    word_degrees = W.poly.word_set.degrees
    active_coefficients = Array{Bool}(undef, size(coefficients)[2:4])
    for word_id in axes(coefficients, 4)
        # ANDed in here too, so a cache built over a `W` that already carries
        # values cannot report an excluded slot as active.
        retained = word_degree_caps === nothing
        for monomial_id in axes(coefficients, 3)
            word_degree_caps === nothing ||
                (retained = word_degrees[word_id] <= word_degree_caps[monomial_id])
            for derivative_order in axes(coefficients, 2)
                active_coefficients[
                    derivative_order,
                    monomial_id,
                    word_id
                ] = retained &&
                    !is_zero_coefficient(@view coefficients[
                    :, derivative_order, monomial_id, word_id])
            end
        end
    end
    return active_coefficients
end

"""
    _initialise_reduced_word_activity(R) -> Vector{Bool}

Which words `R` carries a nonzero coefficient at, measured by scanning `R` rather
than predicted, so a cache built over an `R` that already holds values — a seed,
a restart, prescribed external rows — starts correct.
"""
function _initialise_reduced_word_activity(R::StochasticReducedDynamics)
    coefficients = R.poly.coefficients
    return [any(!iszero, @view coefficients[:, :, word_id])
            for word_id in axes(coefficients, 3)]
end

function _build_stochastic_solve_cache(
        model::StochasticFullOrderModel,
        W::StochasticParametrisation{ORD, NVAR, T},
        R::StochasticReducedDynamics{ROM, NVAR, T},
        left_eigenmodes,
        left_modes_derivatives,
        resonance_set;
        word_degree_caps = nothing,
        max_word_degree::Int = _word_set_max_degree(W.poly.word_set),
        resolved_word_degree_caps::Union{Nothing, Vector{Int}} = nothing,
        border_letters_on_masters::Bool = false
) where {ORD, NVAR, T, ROM}
    base = deterministic_model(model)
    mass_factorisation = lu(T.(_stochastic_mass_matrix(base)))

    seeded_word_ids = _seeded_word_ids(W.poly.word_set)

    lower_order_coupling_shuffle_plan = _solver_shuffle_plan(W.poly.word_set, Val(2))
    lower_order_coupling_terms = _lower_order_coupling_term_table(W.poly.multiindex_set)
    decoded_coupling_entries = DecodedCouplingEntry[]
    maximum_coupling_entries = maximum(
        lower_order_coupling_shuffle_plan.lengths; init = 0)
    sizehint!(decoded_coupling_entries, maximum_coupling_entries)
    external_system_size = W.external_system_size
    external_unit_vectors = [SVector{external_system_size, Int}(
                                 ntuple(k -> k == component ? 1 : 0, Val(external_system_size)))
                             for component in 1:external_system_size]

    nonlinear_arities = _nonlinear_arities(model)
    candidate_indices = isempty(nonlinear_arities) ?
                        nothing : _nonlinear_candidate_indices(W.poly.multiindex_set)
    nonlinear_arity_caches = Tuple(
        _build_nonlinear_arity_cache(
            W.poly.multiindex_set,
            W.poly.word_set,
            internal_arity,
            candidate_indices;
            # The binary transport plan above is the same read-only plan this
            # cache needs, so share it.
            shuffle_plan = internal_arity == 2 ?
                           lower_order_coupling_shuffle_plan : nothing
        )
    for internal_arity in nonlinear_arities
    )
    probe_size = (size(W.poly.coefficients, 1), Int(external_system_size))
    drift_nonlinear_term_caches = _build_nonlinear_term_caches(
        base.nonlinear_terms, nonlinear_arity_caches, T; probe_size)
    noise_nonlinear_term_caches = map(model.diffusions) do noise
        _build_nonlinear_term_caches(
            noise.nonlinear_terms, nonlinear_arity_caches, T; probe_size)
    end
    noise_linear_orders = map(_active_linear_orders, model.diffusions)
    # The driver resolves the caps above its early return -- it has to, so that a
    # malformed anchor is rejected even when the word set turns out to hold nothing but the
    # seeds -- and passes the vector down. Resolving is a walk over the multiindex set and
    # was being done twice per solve, the first time purely for its exception.
    #
    # `nothing` still resolves here, because this builder is also a direct entry point for
    # tests and benchmarks and they do not go through the driver.
    monomial_word_degree_caps = resolved_word_degree_caps === nothing ?
                                _monomial_word_degree_caps(
        W.poly.multiindex_set, max_word_degree, word_degree_caps) :
                                resolved_word_degree_caps
    active_coefficients = _initialise_coefficient_activity(
        W, monomial_word_degree_caps)

    Y = _master_state_modes(W, ROM)
    BY = similar(Y)
    for component in 1:ROM
        stochastic_B!(
            @view(BY[:, :, component]), @view(Y[:, :, component]), base)
    end
    X = _left_state_modes(
        base, left_eigenmodes, left_modes_derivatives, T)
    master_border = Matrix{T}(undef, ROM, ROM)
    for target in 1:ROM
        for source in 1:ROM
            master_border[target, source] = dot(
                @view(X[:, :, target]), @view(BY[:, :, source]))
        end
    end
    resonance_targets = [findall(@view resonance_set.inner_resonances[:, monomial_id])
                         for monomial_id in eachindex(W.poly.multiindex_set.exponents)]
    resonance_factorisations = _build_resonance_factorisations(master_border, resonance_targets)
    # The `MasterSet` solve's letter words: one target set, every master row, and one
    # factorisation of the whole master border — the word slots' operator is `B` (Lemma B), so
    # the bordered block does not depend on the monomial.
    kept_letter_words = border_letters_on_masters ? _letter_word_mask(W.poly.word_set) :
                        Bool[]
    kept_targets = border_letters_on_masters ? collect(1:ROM) : Int[]
    kept_factorisation = border_letters_on_masters ? lu(master_border) : nothing

    coefficient_size = (size(W), ORD)
    border = StochasticBorderOperators(
        mass_factorisation,
        Y,
        X,
        resonance_targets,
        resonance_factorisations,
        kept_letter_words,
        kept_targets,
        kept_factorisation
    )
    plans = StochasticAssemblyPlans(
        lower_order_coupling_shuffle_plan,
        lower_order_coupling_terms,
        external_unit_vectors,
        drift_nonlinear_term_caches,
        noise_nonlinear_term_caches,
        noise_linear_orders
    )
    activity = StochasticActivityMask(
        active_coefficients,
        _initialise_reduced_word_activity(R),
        monomial_word_degree_caps,
        W.poly.word_set.degrees,
        seeded_word_ids
    )
    buffers = StochasticSolveBuffers(
        zeros(T, coefficient_size), # rhs
        zeros(T, coefficient_size), # raw_transport
        zeros(T, size(W)), # transport_top
        zeros(T, size(W)), # term_force
        zeros(T, size(W)), # linear_force
        zeros(T, size(W)), # accumulated_force
        zeros(T, ROM),     # reduced_solution
        decoded_coupling_entries
    )
    return StochasticSolveCache{T, typeof(border), typeof(plans)}(
        border, plans, activity, buffers)
end
