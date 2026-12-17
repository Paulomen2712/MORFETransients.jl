module WordFactorisationTests

using Test
import MORFE
import MORFETransients
import MORFETransientsWords
using MORFETransientsWords.Words

include(joinpath(@__DIR__, "..", "TestPreamble.jl"))

const ShufflePlan = WD.ShufflePlan
const WordFactorisationEntry = WD.WordFactorisationEntry
const build_shuffle_plan = WD.build_shuffle_plan
const entries_for = WD.entries_for

"""All permutations of `1:n`, as tuples. Small `n` only; no external dependency."""
function slot_permutations(n::Int)
    Iterators.filter(
        allunique, Iterators.product(ntuple(_ -> 1:n, n)...))
end

# ---------------------------------------------------------------------------
# Small, deliberately independent forward-shuffle oracle
# ---------------------------------------------------------------------------

function oracle_forward_shuffle_counts(
        factors::NTuple{Q, Word}
) where {Q}
    output_length = sum(length, factors; init = 0)
    output = Vector{MORFETransientsWords.Words.Letter}(undef, output_length)
    positions = ones(Int, Q)
    counts = Dict{Word, BigInt}()

    function visit(output_position::Int)
        if output_position > output_length
            word = Word(Tuple(output))
            counts[word] = get(counts, word, big(0)) + 1
            return nothing
        end

        for slot in 1:Q
            factor_position = positions[slot]
            factor_position > length(factors[slot]) && continue
            @inbounds output[output_position] = factors[slot][factor_position]
            positions[slot] = factor_position + 1
            visit(output_position + 1)
            positions[slot] = factor_position
        end
        return nothing
    end

    visit(1)
    return counts
end

function oracle_inverse_factorisations(
        set::WordSet,
        target::Word,
        slot_candidate_indices::NTuple{Q, AbstractVector{Int}};
        MT::Type{<:Integer} = Int
) where {Q}
    IDT = eltype(set.prefix_ids)
    Entry = WordFactorisationEntry{Q, MT}
    entries = Entry[]
    factor_ids = Vector{Int}(undef, Q)
    candidates = ntuple(Val(Q)) do slot
        sort!(unique!(collect(slot_candidate_indices[slot])))
    end

    function choose_factor(slot::Int)
        if slot > Q
            if Q == 0
                isempty(target) &&
                    push!(entries, Entry((), one(MT)))
                return nothing
            end
            factors = ntuple(i -> set[factor_ids[i]], Val(Q))
            sum(length, factors; init = 0) == length(target) ||
                return nothing
            count = get(
                oracle_forward_shuffle_counts(factors),
                target,
                big(0)
            )
            iszero(count) && return nothing
            factor_indices = ntuple(i -> IDT(factor_ids[i]), Val(Q))
            push!(entries, Entry(factor_indices, MT(count)))
            return nothing
        end

        for factor_id in candidates[slot]
            1 <= factor_id <= length(set) || throw(ArgumentError(
                "candidate word id $factor_id is out of bounds"))
            factor_ids[slot] = factor_id
            choose_factor(slot + 1)
        end
        return nothing
    end

    choose_factor(1)
    sort!(entries; by = entry -> entry.factor_indices)
    return entries
end

function oracle_inverse_factorisations(
        set::WordSet,
        target::Word,
        q::Int,
        candidate_indices::AbstractVector{Int} = 1:length(set);
        MT::Type{<:Integer} = Int
)
    slots = ntuple(_ -> candidate_indices, Val(q))
    return oracle_inverse_factorisations(
        set,
        target,
        slots;
        MT = MT
    )
end

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

function entry_map(entries)
    Dict(
        Tuple(Int(word_id) for word_id in entry.factor_indices) =>
            entry.multiplier
    for entry in entries
    )
end

function factor_keys(entries)
    [Tuple(Int(word_id) for word_id in entry.factor_indices)
     for entry in entries]
end

function assert_plan_layout(plan::ShufflePlan, set::WordSet)
    @test length(plan.starts) == length(set)
    @test length(plan.lengths) == length(set)
    occupied = falses(length(plan.entries))

    # One assertion over every target: its range starts in bounds, has its count of
    # entries, sorted, and is disjoint from the ranges before it. The failing targets are listed.
    bad_targets = Int[]
    for target_word_id in eachindex(set)
        first_entry = plan.starts[target_word_id]
        count = plan.lengths[target_word_id]
        target_entries = collect(entries_for(plan, target_word_id))
        ok = 1 <= first_entry <= length(plan.entries) + 1 && count >= 0 &&
             length(target_entries) == count &&
             factor_keys(target_entries) == sort(factor_keys(target_entries))
        if ok && count > 0
            last_entry = first_entry + count - 1
            ok = last_entry <= length(plan.entries) &&
                 all(!, @view occupied[first_entry:last_entry])
            ok && (occupied[first_entry:last_entry] .= true)
        end
        ok || push!(bad_targets, target_word_id)
    end
    @test isempty(bad_targets)
    @test all(occupied)
end

@testset "Inverse word shuffle factorisation" begin
    @testset "Direct counted factorisations" begin
        set = words_up_to_degree(2, 2; include_dt = false)
        IDT = eltype(set.prefix_ids)
        iempty = MORFETransientsWords.Words.EMPTY_WORD_ID
        i1 = find_in_set(set, Word(1))::Int
        i2 = find_in_set(set, Word(2))::Int
        i11 = find_in_set(set, Word(1, 1))::Int
        i12 = find_in_set(set, Word(1, 2))::Int
        candidates = collect(eachindex(set))

        zero_empty = shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            0,
            Int[];
            MT = Int16
        )
        @test entry_map(zero_empty) == Dict(() => Int16(1))
        @test isempty(shuffle_factorisations_asymmetric(
            set,
            Word(1),
            0,
            candidates;
            MT = Int
        ))
        @test_throws ArgumentError shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            -1,
            candidates
        )

        one_factor = shuffle_factorisations_asymmetric(
            set,
            Word(1, 2),
            1,
            [i12];
            MT = UInt16
        )
        @test entry_map(one_factor) == Dict((i12,) => UInt16(1))
        @test only(one_factor).factor_indices isa NTuple{1, IDT}

        repeated = shuffle_factorisations_asymmetric(
            set,
            Word(1, 1),
            2,
            [i1];
            MT = Int
        )
        @test entry_map(repeated) == Dict((i1, i1) => 2)
        @test only(repeated).factor_indices isa NTuple{2, IDT}

        ordered = shuffle_factorisations_asymmetric(
            set,
            Word(1, 2),
            2,
            [i2, i1, i1];
            MT = Int
        )
        @test entry_map(ordered) ==
              Dict((i1, i2) => 1, (i2, i1) => 1)
        @test factor_keys(ordered) == sort(factor_keys(ordered))

        with_empty = shuffle_factorisations_asymmetric(
            set,
            Word(1),
            2,
            [iempty, i1];
            MT = Int
        )
        @test entry_map(with_empty) ==
              Dict((iempty, i1) => 1, (i1, iempty) => 1)
        @test entry_map(shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            2,
            [iempty];
            MT = Int
        )) == Dict((iempty, iempty) => 1)
        @test isempty(shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            2,
            [i1];
            MT = Int
        ))
        @test isempty(shuffle_factorisations_asymmetric(
            set,
            Word(1, 2),
            2,
            [i1];
            MT = Int
        ))

        @test haskey(
            entry_map(shuffle_factorisations_asymmetric(
                set,
                Word(1, 1),
                2,
                candidates;
                MT = Int
            )),
            (i11, iempty))

        factors_only = WordSet(
            Word[empty_word(), Word(1), Word(2)])
        f1 = find_in_set(factors_only, Word(1))::Int
        f2 = find_in_set(factors_only, Word(2))::Int
        external_target = shuffle_factorisations_asymmetric(
            factors_only,
            Word(1, 2),
            2,
            [f1, f2];
            MT = Int
        )
        @test entry_map(external_target) ==
              Dict((f1, f2) => 1, (f2, f1) => 1)

        @test_throws ArgumentError shuffle_factorisations_asymmetric(
            set,
            Word(1),
            1,
            [0]
        )
        @test_throws ArgumentError shuffle_factorisations_asymmetric(
            set,
            Word(1),
            1,
            [length(set) + 1]
        )
    end

    @testset "Per-slot terminal and reachable masks" begin
        set = words_up_to_degree(2, 3; include_dt = false)
        iempty = MORFETransientsWords.Words.EMPTY_WORD_ID
        i1 = find_in_set(set, Word(1))::Int
        i2 = find_in_set(set, Word(2))::Int
        i12 = find_in_set(set, Word(1, 2))::Int

        # Reaching i12 requires retaining its non-terminal prefix i1.
        entries = shuffle_factorisations_asymmetric(
            set,
            Word(1, 2, 2),
            ([i12], [i2]);
            MT = BigInt
        )
        @test entry_map(entries) == Dict((i12, i2) => big(2))

        reversed = shuffle_factorisations_asymmetric(
            set,
            Word(1, 2, 2),
            ([i2], [i12]);
            MT = Int
        )
        @test entry_map(reversed) == Dict((i2, i12) => 2)

        @test isempty(shuffle_factorisations_asymmetric(
            set,
            Word(1),
            ([i12], [iempty]);
            MT = Int
        ))
        @test isempty(shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            ([iempty], [i1]);
            MT = Int
        ))
        @test entry_map(shuffle_factorisations_asymmetric(
            set,
            empty_word(),
            ();
            MT = Int
        )) == Dict(() => 1)
        @test isempty(shuffle_factorisations_asymmetric(
            set,
            Word(1),
            ();
            MT = Int
        ))

        shared = collect(eachindex(set))
        @test shuffle_factorisations_asymmetric(
            set,
            Word(1, 2),
            3,
            shared;
            MT = Int
        ) == shuffle_factorisations_asymmetric(
            set,
            Word(1, 2),
            (shared, shared, shared);
            MT = Int
        )
    end

    @testset "advance! preserves its parent frontier" begin
        set = words_up_to_degree(2, 2; include_dt = false)
        IDT = eltype(set.prefix_ids)
        iempty = MORFETransientsWords.Words.EMPTY_WORD_ID
        i1 = IDT(find_in_set(set, Word(1))::Int)
        root = (iempty, iempty)
        parent = Dict{NTuple{2, IDT}, Int}(root => 1)
        destination = Dict{NTuple{2, IDT}, Int}()
        snapshot = copy(parent)
        letter = only(Word(1).letters)

        WD.advance!(destination, parent, letter, set)
        @test parent == snapshot
        @test destination == Dict(
            (i1, iempty) => 1,
            (iempty, i1) => 1
        )
        # `advance!` carries no `destination === parent` check: it would run
        # once per edge of the target prefix tree, and both callers pass
        # distinct workspaces by construction. The property callers actually
        # depend on is the one asserted above — the parent is left unchanged —
        # and that is checked directly rather than through a guard on the one
        # way of breaking it.
    end

    @testset "Prefix-reusing plans match the forward oracle" begin
        set = words_up_to_degree(2, 2; include_dt = false)
        candidates = collect(eachindex(set))
        IDT = eltype(set.prefix_ids)

        for q in 0:3
            plan = build_shuffle_plan(set, Val(q); MT = BigInt)
            @test plan isa ShufflePlan{q, BigInt}
            assert_plan_layout(plan, set)

            # every target against the forward oracle and the independent enumeration: one assertion each (collapsed)
            off_oracle = Int[]
            off_independent = Int[]
            for target_word_id in eachindex(set)
                planned = collect(entries_for(plan, target_word_id))
                reference = oracle_inverse_factorisations(
                    set, set[target_word_id], q, candidates; MT = BigInt)
                planned == reference || push!(off_oracle, target_word_id)
                independent = shuffle_factorisations_asymmetric(
                    set, set[target_word_id], q, candidates; MT = BigInt)
                planned == independent || push!(off_independent, target_word_id)
            end
            @test isempty(off_oracle)
            @test isempty(off_independent)
        end

        plan0 = build_shuffle_plan(set, Val(0); MT = UInt32)
        iempty = MORFETransientsWords.Words.EMPTY_WORD_ID
        @test entry_map(entries_for(plan0, iempty)) ==
              Dict(() => UInt32(1))
        @test all(
            target_word_id == iempty ||
                isempty(entries_for(plan0, target_word_id))
        for target_word_id in eachindex(set)
        )

        plan = build_shuffle_plan(set, Val(2); MT = UInt32)
        rebuilt = build_shuffle_plan(set, Val(2); MT = UInt32)
        @test plan.starts == rebuilt.starts
        @test plan.lengths == rebuilt.lengths
        @test plan.entries == rebuilt.entries
        @test_throws AssertionError entries_for(plan, 0)
        @test_throws AssertionError entries_for(plan, length(set) + 1)

        # `entries_for` must accept the compact ID type its own plan stores, not
        # just `Int` — an `::Int` annotation here rejects exactly that.
        @test first(first(plan.entries).factor_indices) isa IDT
        @test all(entries_for(plan, IDT(target_word_id)) ==
                  entries_for(plan, target_word_id) for target_word_id in eachindex(set))
    end

    @testset "Finite-time letters and mathematical counts" begin
        # the caps' set itself: `(0, 1)` is time-leading and the solver's builder drops it
        finite_time = MORFETransientsWords.Words._build_graded_word_set(1, 3, 3; theorem_a = false)
        iempty = MORFETransientsWords.Words.EMPTY_WORD_ID
        i0 = find_in_set(finite_time, Word(0))::Int
        i1 = find_in_set(finite_time, Word(1))::Int
        i01 = find_in_set(finite_time, Word(0, 1))::Int
        entries = shuffle_factorisations_asymmetric(
            finite_time,
            Word(0, 1),
            2,
            collect(eachindex(finite_time));
            MT = Int
        )
        @test entry_map(entries) == Dict(
            (iempty, i01) => 1,
            (i01, iempty) => 1,
            (i0, i1) => 1,
            (i1, i0) => 1
        )

        repeated = words_up_to_degree(1, 4; include_dt = false)
        target = Word(1, 1, 1, 1)
        target_id = find_in_set(repeated, target)::Int
        plan = build_shuffle_plan(repeated, Val(2); MT = BigInt)
        total = sum(
            (entry.multiplier for entry in entries_for(plan, target_id));
            init = big(0)
        )
        @test total == big(2)^length(target)

        for entry in entries_for(plan, target_id)
            factors = ntuple(
                slot -> repeated[Int(entry.factor_indices[slot])],
                Val(2)
            )
            @test get(
                oracle_forward_shuffle_counts(factors),
                target,
                big(0)
            ) == entry.multiplier
        end
    end

    @testset "Checked multiplicity overflow and BigInt" begin
        set = words_up_to_degree(1, 10; include_dt = false)
        target = Word(ntuple(_ -> 1, 10))
        target_id = find_in_set(set, target)::Int
        half_id = find_in_set(
            set,
            Word(ntuple(_ -> 1, 5))
        )::Int
        candidates = collect(eachindex(set))

        @test_throws OverflowError shuffle_factorisations_asymmetric(
            set,
            target,
            2,
            candidates;
            MT = Int8
        )
        @test_throws OverflowError build_shuffle_plan(
            set,
            Val(2);
            MT = Int8
        )

        entries = shuffle_factorisations_asymmetric(
            set,
            target,
            2,
            candidates;
            MT = BigInt
        )
        @test entry_map(entries)[(half_id, half_id)] ==
              big(binomial(10, 5))

        plan = build_shuffle_plan(set, Val(2); MT = BigInt)
        @test sum(
            (entry.multiplier for entry in entries_for(plan, target_id));
            init = big(0)
        ) == big(2)^10
    end

    # The stochastic joint-symmetry path (Assembly._joint_orbit_multiplicity) evaluates
    # one representative per orbit of the diagonal slot permutation and scales it by the
    # orbit size. That is only valid if the plan's entry list is closed under permuting
    # factor slots AND every member of an orbit carries the same multiplier.
    @testset "Shuffle plan entries are closed under slot permutation" begin
        for noise_count in 1:2, max_degree in 2:3, arity in 2:3
            set = words_up_to_degree(
                noise_count, max_degree; include_dt = true)
            plan = build_shuffle_plan(set, Val(arity); MT = Int)
            # One assertion per (noise count, degree, arity): no
            # duplicate tuple, and every slot permutation of an entry is an entry with the same multiplier.
            failures = Tuple{Int, Any}[]
            for target_id in eachindex(set)
                entries = entries_for(plan, target_id)
                isempty(entries) && continue
                lookup = Dict(
                    entry.factor_indices => entry.multiplier
                for entry in entries)
                length(lookup) == length(entries) ||
                    push!(failures, (target_id, :duplicate))
                for entry in entries, permutation in slot_permutations(arity)

                    permuted = ntuple(
                        slot -> entry.factor_indices[permutation[slot]],
                        arity)
                    get(lookup, permuted, nothing) == entry.multiplier ||
                        push!(failures, (target_id, permuted))
                end
            end
            @test isempty(failures)
        end
    end
end

end # module WordFactorisationTests
