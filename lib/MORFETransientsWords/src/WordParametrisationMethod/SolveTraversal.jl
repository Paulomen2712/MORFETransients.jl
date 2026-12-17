# =============================================================================
# The traversal over every coefficient slot
# =============================================================================
#
# Which slots to solve and in what order, as against `Solve.jl`'s what solving one
# means. Words are visited in increasing stochastic degree -- every proper prefix has
# strictly lower degree, which is what makes the word recurrence triangular -- with the
# monomial loop inside.
#
# Not every slot is handed to the solver. Four outcomes per slot, decided here:
#
#   truncated  excluded by the per-monomial word-degree cap, retired to exactly zero
#   zero       a time-leading word (Theorem A, `Words.is_time_leading`), written as zero
#   conjugate  filled from an already-solved partner across the multiindex axis
#   solved     handed to `Solve.jl`
#
# The conjugate fill lives in this file for that reason: choosing it over a solve is
# something the traversal does, not a step inside solving a slot.

function _conjugate_monomial_map(
        mset::Multiindices.MultiindexSet{NVAR},
        conjugate_permutation,
        ROM::Int
) where {NVAR}
    conjugate_permutation === nothing && return nothing
    length(conjugate_permutation) == NVAR || throw(DimensionMismatch(
        "conjugate_permutation must have length $NVAR."))
    permutation = SVector{NVAR, Int}(conjugate_permutation)
    all(i -> 1 <= permutation[i] <= NVAR &&
             permutation[permutation[i]] == i, 1:NVAR) || throw(ArgumentError(
        "conjugate_permutation must be an involution."))
    sort(collect(permutation[1:ROM])) == collect(1:ROM) || throw(ArgumentError(
        "conjugate_permutation must preserve the master block."))
    monomial_map = _build_monomial_map(
        mset,
        permutation,
        Multiindices.build_exponent_index_map(mset)
    )
    return permutation, monomial_map
end

function _fill_stochastic_conjugate!(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics{ROM},
        destination_monomial_id::Int,
        source_monomial_id::Int,
        target_word_id::Int,
        permutation,
        cache::StochasticSolveCache
) where {ROM}
    # The traversal below tests retention for this slot immediately before dispatching, so
    # on that path this guard is dead. It is **kept** because this function is also a
    # direct entry point: `test_cohomological_problem.jl`'s "truncated slots cannot be
    # reactivated" drives it on a truncated slot and asserts the clear, which is a real
    # property of the conjugate fill and not of the traversal. Removing the guard would
    # have meant rewriting that assertion to go the long way round for five lines.
    if !_slot_is_retained(
        cache, destination_monomial_id, target_word_id)
        _clear_truncated_coefficient!(
            W, R, destination_monomial_id, target_word_id, cache)
        return nothing
    end
    W_destination = _coefficient(W, destination_monomial_id, target_word_id)
    W_destination .= conj.(_coefficient(W, source_monomial_id, target_word_id))
    destination = _coefficient(
        R, destination_monomial_id, target_word_id)
    source = _coefficient(R, source_monomial_id, target_word_id)
    # Master rows only, and that is the rule rather than an oversight about the
    # external block.
    #
    # **Prescribed external rows of `R` are inputs to preserve at every word where
    # they are prescribed: never conjugated, never cleared.** They are not
    # coefficients the solve produced -- they are the model's own external
    # dynamics, written by `create_parametrisation_method_objects` before the
    # cache exists -- and a conjugate fill is a statement about a *solution* under
    # the conjugate symmetry of the master block, which an input does not
    # participate in. `Q` is what the caller wrote; conjugating it here would
    # silently model a different external SDE on half the monomial axis.
    #
    # Two prescriptions reach these
    # rows now: the deterministic drift at `Word(0)`, which is in
    # `seeded_word_ids` and so never reaches this function at all; and the
    # external SDE's diffusion `R[ROM+j, e_sigma, (ell)] = Q[j, ell]` at the
    # one-letter noise words, which are *not* seeded words -- `W` and the master
    # rows still have to be solved there -- and therefore do reach it. The loop
    # bound below is what preserves them.
    #
    # `_clear_truncated_coefficient!` carries the same rule for the same reason,
    # and the two are the only writers of `R` besides the solve and the seeding.
    for component in 1:ROM
        destination[component] = conj(source[permutation[component]])
    end
    # The conjugate fill is the other writer of `R`, so it maintains the per-word
    # activity flag too.
    if any(!iszero, destination)
        cache.activity.active_reduced_words[target_word_id] = true
    end
    _update_coefficient_activity!(
        cache,
        W_destination,
        destination_monomial_id,
        target_word_id
    )
    return nothing
end

@inline function _stochastic_target_word_count(
        word_set::Words.WordSet,
        max_word_degree::Int
)
    highest_degree = min(
        max_word_degree, _word_set_max_degree(word_set))
    highest_degree < 1 && return 0
    count = word_set.degree_offsets[highest_degree + 2] -
            word_set.degree_offsets[2]
    # Exclude the one-letter drift word, which is seeded rather than solved. Its degree is
    # the drift letter's own weight, read from the grading — hard-coding 2 is right only
    # under the default `[2, 1, …]` and silently over-counts by one on any page that
    # weighs the drift letter differently.
    drift_degree = first(word_set.letter_weights)
    highest_degree >= drift_degree && (count -= 1)
    return count
end

"""
    solve_stochastic_coefficients!(W, R, model, cache; max_word_degree,
                                   conjugate_permutation = nothing,
                                   show_progress = true,
                                   truncation_report = show_progress) -> (W, R)

The traversal: every target word of the set in degree order, every monomial at each, the
bordered solve at each slot. **After the traversal the truncation boundary is reported**
— the retained words `P` whose child `P·ℓ` is outside the set, per channel including
drift — because the invariance equation of channel `ℓ` at `P` is the equation for `P·ℓ`
and is never formed when that word is absent. An `:input` solve therefore states, in its
own log, which equations it does not satisfy (`Words.truncation_boundary_report`). The
report goes to `stdout` when `truncation_report` is true (default: with the progress bar);
a page that owns its log calls `truncation_boundary_report(word_set(W); io)` itself.
"""
function solve_stochastic_coefficients!(
        W::StochasticParametrisation,
        R::StochasticReducedDynamics{ROM},
        model::StochasticFullOrderModel,
        cache::StochasticSolveCache;
        max_word_degree::Int,
        conjugate_permutation = nothing,
        show_progress::Bool = true,
        truncation_report::Bool = show_progress,
        memory_plan = nothing
) where {ROM}
    word_set = W.poly.word_set
    mset = W.poly.multiindex_set
    conjugacy = _conjugate_monomial_map(
        mset, conjugate_permutation, ROM)
    # Hoisted out of the monomial loop: `conjugacy` is a `Union{Nothing, Tuple}`, so
    # destructuring it inside the loop costs type stability on every iteration.
    permutation = conjugacy === nothing ? nothing : conjugacy[1]
    monomial_map = conjugacy === nothing ? nothing : conjugacy[2]
    n_target_words = _stochastic_target_word_count(word_set, max_word_degree)
    n_total = Base.Checked.checked_mul(n_target_words, length(mset))
    n_done = 0
    progress = _make_progress(n_total, show_progress, 1)

    # Every proper prefix has strictly lower stochastic degree, so degree
    # traversal respects the triangular word recurrence.
    for word_degree in 1:max_word_degree
        for target_word_id in Words.word_ids_at_degree(
            word_set, word_degree)
            target_word_id in cache.activity.seeded_word_ids && continue
            # Theorem A (`Words.is_time_leading`): a time-leading word the set keeps for its
            # closure is zero at every monomial — written, not solved.
            if Words._THEOREM_A[] && Words.is_time_leading(word_set.words[target_word_id])
                for monomial_id in eachindex(mset.exponents)
                    _clear_truncated_coefficient!(
                        W, R, monomial_id, Int(target_word_id), cache)
                    n_done += 1
                    _progress_tick!(progress, n_done, word_degree)
                end
                continue
            end
            # Depends only on the target word, so it is hoisted above the
            # monomial loop.
            target = _target_word(word_set, Int(target_word_id))
            _decode_coupling_entries!(
                cache.buffers.decoded_coupling_entries,
                word_set,
                cache.plans.lower_order_coupling_shuffle_plan,
                target
            )
            for monomial_id in eachindex(mset.exponents)
                partner = monomial_map === nothing ? 0 :
                          monomial_map[monomial_id]
                if !_slot_is_retained(cache, monomial_id, target.id)
                    _clear_truncated_coefficient!(
                        W, R, monomial_id, target.id, cache)
                elseif 0 < partner < monomial_id && _slot_is_retained(cache, partner, target.id)
                    # fill from the partner only when the partner's slot was solved; with
                    # unequal caps the partner may be truncated (zero), and the kept slot is then solved below
                    _fill_stochastic_conjugate!(
                        W, R, monomial_id, partner,
                        target.id, permutation, cache)
                else
                    _solve_stochastic_coefficient_predecoded!(
                        W, R, model, monomial_id,
                        target, cache.buffers.decoded_coupling_entries, cache;
                        memory_plan)
                end
                n_done += 1
                _progress_tick!(
                    progress, n_done, word_degree)
            end
        end
    end
    _progress_done!(progress, n_done)
    if truncation_report
        Words.truncation_boundary_report(word_set; io = stdout, max_word_degree)
        tower_decay_report(W; io = stdout)
    end
    return W, R
end

"""
    tower_decay_report(W; io = stdout, top = 6, trend_ratio = 2) -> Vector

The tower-decay diagnostic: for the largest
`top` monomials `γ` (by `‖W_{γ,(ℓ)}‖`) and each noise letter `ℓ`, the ratios

    r_k = ‖W_{γ,(ℓ 0^{k+1})}‖ / ((k + 1) ‖W_{γ,(ℓ 0^k)}‖)

along the retained drift tail. On a window `h` the term `W_{γ,(ℓ0^k)} J_{ℓ0^k}` is of order
`‖W_{γ,(ℓ0^k)}‖ h^{k+1}/(k+1)!` for a letter of bounded variation (about `h^{k+1/2}` for a Brownian
letter); either way each further time letter multiplies it by about `h/(k+1)`, so consecutive terms
shrink by `r_k · h`: the tower decays on the window iff `h < h_max = 1 / max_k r_k`. A ratio that
**plateaus** at `≈ |λ_r − s_γ|` for some slave `r` marks a slave that fails the decay condition of
Section 4.6 of the thesis (eq. (4.25)): a resonance the tower cannot resolve. One
verdict line per `(γ, ℓ)`: `h_max`, and whether the ratios fall (decay) or plateau. Printed by
every solve that prints its truncation report; it reads the chart it has just solved and
introduces no keyword of the solve. `trend_ratio = 2`: the factor between the last and the first ratio that reads
`falling` (below `1/trend_ratio`) or `growing` (above `trend_ratio`).
"""
function tower_decay_report(W::StochasticParametrisation; io::IO = stdout, top::Integer = 6,
        trend_ratio::Real = 2)
    set = word_set(W)
    C = coefficients(W)
    exponents = W.poly.multiindex_set.exponents
    rows = NamedTuple[]
    for letter in 1:set.noise_count
        first_id = Int(Words.child_id(set, Words.EMPTY_WORD_ID, letter))
        first_id == 0 && continue
        level_norms = [norm(@view C[:, :, m, first_id]) for m in eachindex(exponents)]
        order = sortperm(level_norms; rev = true)
        for m in order[1:min(top, length(order))]
            level_norms[m] > 0 || continue
            norms = Float64[level_norms[m]]
            id = first_id
            while true
                id = Int(Words.child_id(set, id, 0))
                id == 0 && break
                push!(norms, norm(@view C[:, :, m, id]))
            end
            ratios = [norms[k + 1] / (k * norms[k])
                      for k in 1:(length(norms) - 1) if norms[k] > 0]
            push!(rows, (; letter, monomial = exponents[m], norms, ratios))
        end
    end
    println(io, "tower decay — ‖W_{γ,(ℓ0^{k+1})}‖ / ((k+1)‖W_{γ,(ℓ0^k)}‖) along the retained drift tail")
    println(io,
        "  (consecutive tower terms shrink by r_k·h on a window h: decaying for h < h_max = 1/max r_k;",
        " a plateau at |λ_r − s_γ| is a slave resonance the tower cannot resolve — review §4.4)")
    isempty(rows) && println(io, "  no noise word retained: nothing to report")
    for r in rows
        if isempty(r.ratios)
            println(
                io, "  ℓ = ", r.letter, "  γ = ", Tuple(r.monomial), "  ‖W_{γ,(ℓ)}‖ = ",
                round(r.norms[1]; sigdigits = 4), "  — no drift child retained (word rule or cap): no tower to read")
            continue
        end
        h_max = 1 / maximum(r.ratios)
        trend = length(r.ratios) >= 2 ?
                (r.ratios[end] < (1 / trend_ratio) * r.ratios[1] ? "falling" :
                 r.ratios[end] > trend_ratio * r.ratios[1] ? "growing" : "plateau") : "one rung"
        println(io, "  ℓ = ", r.letter, "  γ = ", Tuple(r.monomial), "  norms ",
            join((string(round(n; sigdigits = 3)) for n in r.norms), " → "),
            "  r_k ", join((string(round(x; sigdigits = 3)) for x in r.ratios), ", "),
            "  h_max = ", round(h_max; sigdigits = 3), "  (", trend, ")")
    end
    return rows
end
