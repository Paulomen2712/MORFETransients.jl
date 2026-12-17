# Finite-window signature API.
#
# The three entry points replace loops that three example files had each
# re-implemented against `SignaturePlan` and `WordSet` internals. The contract
# is therefore not "close to" those loops but **identical to** them, so every
# comparison here uses `==` and not `isapprox`: a tolerance passes a
# reordered summation, which is exactly the defect a
# reimplementation introduces.
#
# The reference loops below are verbatim copies of the example code as it stood
# when this API was added. They are the oracle; if one is edited to match a
# changed implementation, the test has stopped testing anything.

using MORFE
using MORFETransients
using MORFETransientsWords
using MORFETransientsWords.Words: words_up_to_degree, EMPTY_WORD_ID
# Not exported: imported here so the file does not depend on another file having loaded them.
using MORFETransientsWords: iterated_stratonovich_integrals!, straight_segment_signature!,
                            window_signatures!

# examples/…/transients_validation/demo_transients_validation.jl `signature_history`
function _reference_signature_history(increments, wordset, plan)
    signatures = zeros(Float64, length(wordset), size(increments, 2) + 1)
    signatures[EMPTY_WORD_ID, 1] = 1.0
    current = zeros(Float64, length(wordset))
    next = similar(current)
    local_signature = similar(current)
    current[EMPTY_WORD_ID] = 1.0
    next[EMPTY_WORD_ID] = 1.0
    local_signature[EMPTY_WORD_ID] = 1.0
    for step in axes(increments, 2)
        @inbounds for word_id in 2:length(wordset)
            prefix_id = wordset.prefix_ids[word_id]
            letter = wordset.last_letters[word_id]
            local_signature[word_id] = local_signature[prefix_id] *
                                       increments[Int(letter) + 1, step] /
                                       plan.levels[word_id]
        end
        @inbounds for word_id in 2:length(wordset)
            value = 0.0
            first_split = plan.split_offsets[word_id]
            last_split = plan.split_offsets[word_id + 1] - 1
            for split_id in first_split:last_split
                value += current[plan.split_prefix_ids[split_id]] *
                         local_signature[plan.split_suffix_ids[split_id]]
            end
            next[word_id] = value
        end
        current, next = next, current
        signatures[:, step + 1] .= current
    end
    return signatures
end

# examples/…/restarted_expansion/demo_restarted_expansion.jl `one_step_signatures`
function _reference_one_step_signatures(increments, wordset, plan)
    signatures = zeros(Float64, length(wordset), size(increments, 2))
    signatures[EMPTY_WORD_ID, :] .= 1.0
    for step in axes(increments, 2)
        @inbounds for word_id in 2:length(wordset)
            prefix_id = wordset.prefix_ids[word_id]
            letter = wordset.last_letters[word_id]
            signatures[word_id, step] = signatures[prefix_id, step] *
                                        increments[Int(letter) + 1, step] /
                                        plan.levels[word_id]
        end
    end
    return signatures
end

function _window_fixture(noise_count, max_degree, n_steps, seed)
    wordset = words_up_to_degree(noise_count, max_degree)
    plan = SignaturePlan(wordset)
    rng = MersenneTwister(seed)
    increments = randn(rng, Float64, noise_count + 1, n_steps) .* 0.05
    increments[1, :] .= 0.01                       # the dt row is not random
    return wordset, plan, increments
end

@testset "Window signatures" begin
    # Degree 5 gives 20 words and degree 10 gives 232, the two configurations
    # `results/restarting_benchmark.md` reports. Multi-channel cases are here
    # because the letter-indexed increment lookup is where a channel-count bug
    # would land.
    cases = [(1, 5, 40, 1), (1, 10, 25, 2), (2, 4, 30, 3), (3, 3, 17, 4)]

    @testset "noise=$noise degree=$degree" for (noise, degree, n_steps, seed) in cases
        wordset, plan, increments = _window_fixture(noise, degree, n_steps, seed)
        n_words = length(wordset)

        global_history = zeros(Float64, n_words, n_steps + 1)
        window_signatures!(
            global_history, increments, plan; restart_steps = n_steps)

        @testset "the global window reproduces the example's history exactly" begin
            @test global_history ==
                  _reference_signature_history(increments, wordset, plan)
        end

        @testset "its last column is the complete-path oracle" begin
            # `iterated_stratonovich_integrals!` is an independently written
            # implementation of the same object, so this is the check that would
            # survive both loops being wrong in the same way.
            oracle = zeros(Float64, n_words)
            iterated_stratonovich_integrals!(
                oracle,
                (buffer, step) -> (buffer .= @view(increments[:, step]); nothing),
                n_steps,
                plan,
                ChenCache(Float64, plan)
            )
            @test global_history[:, end] == oracle
        end

        @testset "every-step restart never concatenates" begin
            one_step = zeros(Float64, n_words, n_steps + 1)
            window_signatures!(one_step, increments, plan; restart_steps = 1)
            # Column 1 is the empty path, so the example's `n`-column output
            # aligns with columns 2:end here.
            @test one_step[:, 2:end] ==
                  _reference_one_step_signatures(increments, wordset, plan)
            @test one_step[EMPTY_WORD_ID, :] == ones(Float64, n_steps + 1)
        end

        @testset "an intermediate restart period is a third case" begin
            # Without this the two limits could both pass on an implementation
            # that ignores `restart_steps` entirely.
            middle = zeros(Float64, n_words, n_steps + 1)
            window_signatures!(middle, increments, plan; restart_steps = 5)
            @test middle != global_history
            @test middle[:, 2:end] !=
                  _reference_one_step_signatures(increments, wordset, plan)
            # A restart makes the following column a bare straight segment
            # again, whatever came before it.
            segment = Vector{Float64}(undef, n_words)
            straight_segment_signature!(
                segment, @view(increments[:, 6]), plan)
            @test middle[:, 7] == segment
        end

        @testset "a supplied cache changes no number" begin
            cached = zeros(Float64, n_words, n_steps + 1)
            window_signatures!(cached, increments, plan;
                restart_steps = n_steps, cache = ChenCache(Float64, plan))
            @test cached == global_history
        end

        @testset "the two building blocks match their example originals" begin
            segment = Vector{Float64}(undef, n_words)
            straight_segment_signature!(segment, @view(increments[:, 3]), plan)
            # Straight-segment signature by its closed form: the level-1 entries
            # are the increments themselves.
            for word_id in 2:n_words
                if plan.levels[word_id] == 1
                    letter = wordset.last_letters[word_id]
                    @test segment[word_id] == increments[Int(letter) + 1, 3]
                end
            end
            @test segment[EMPTY_WORD_ID] == 1.0

            # Chen over a one-step window is the straight segment itself.
            left = zeros(Float64, n_words)
            left[EMPTY_WORD_ID] = 1.0
            joined = Vector{Float64}(undef, n_words)
            chen_concatenate!(joined, left, segment, plan)
            @test joined == segment
        end
    end

    @testset "signatures do not see the grading" begin
        # Chen's identity divides by the number of letters, never by what those
        # letters cost. Two sets holding the same words under different gradings
        # store them in different orders and tabulate different degrees, but the
        # signature attached to a given word is the same number in both. If this
        # ever fails, a grading has leaked out of truncation and into the algebra.
        wiener = words_up_to_degree(2, 4)
        regraded = MORFETransientsWords.Words.WordSet(
            copy(wiener.words);
            noise_count = 2,
            letter_weights = [2, 1, 2]
        )
        @test Set(regraded.words) == Set(wiener.words)
        @test regraded.words != wiener.words          # the order really differs
        @test regraded.degrees != wiener.degrees

        rng = MersenneTwister(11)
        increments = randn(rng, Float64, 3, 20) .* 0.05
        increments[1, :] .= 0.01

        wiener_plan = SignaturePlan(wiener)
        regraded_plan = SignaturePlan(regraded)
        @test regraded_plan.levels[[MORFETransientsWords.Words.find_in_set(regraded, w)::Int
                                    for w in wiener.words]] == wiener_plan.levels

        wiener_signatures = zeros(Float64, length(wiener))
        regraded_signatures = zeros(Float64, length(regraded))
        for (set, plan, out) in (
            (wiener, wiener_plan, wiener_signatures),
            (regraded, regraded_plan, regraded_signatures)
        )
            iterated_stratonovich_integrals!(
                out,
                (buffer, step) -> (buffer .= @view(increments[:, step]); nothing),
                size(increments, 2),
                plan,
                ChenCache(Float64, plan)
            )
        end

        for (wiener_id, w) in enumerate(wiener.words)
            regraded_id = MORFETransientsWords.Words.find_in_set(regraded, w)::Int
            @test regraded_signatures[regraded_id] ==
                  wiener_signatures[wiener_id]
        end
    end

    @testset "argument contracts" begin
        wordset, plan, increments = _window_fixture(1, 4, 8, 5)
        n_words = length(wordset)
        history = zeros(Float64, n_words, size(increments, 2) + 1)

        @test_throws DimensionMismatch window_signatures!(
            zeros(Float64, n_words + 1, size(increments, 2) + 1),
            increments, plan; restart_steps = 2)
        @test_throws DimensionMismatch window_signatures!(
            zeros(Float64, n_words, size(increments, 2)),
            increments, plan; restart_steps = 2)
        @test_throws ArgumentError window_signatures!(
            history, increments, plan; restart_steps = 0)
        @test_throws DimensionMismatch window_signatures!(
            history, increments[1:1, :], plan; restart_steps = 2)

        segment = Vector{Float64}(undef, n_words)
        @test_throws DimensionMismatch straight_segment_signature!(
            Vector{Float64}(undef, n_words - 1),
            @view(increments[:, 1]), plan)
        straight_segment_signature!(segment, @view(increments[:, 1]), plan)

        # Aliasing produces plausible wrong numbers rather than an error unless
        # it is checked, which is why it is checked.
        other = copy(segment)
        @test_throws ArgumentError chen_concatenate!(segment, segment, other, plan)
        @test_throws ArgumentError chen_concatenate!(other, segment, other, plan)
    end

    @testset "the allocating form agrees with the in-place one" begin
        wordset, plan, increments = _window_fixture(2, 4, 12, 6)
        in_place = zeros(Float64, length(wordset), size(increments, 2) + 1)
        window_signatures!(in_place, increments, plan; restart_steps = 3)
        @test window_signatures(increments, plan; restart_steps = 3) == in_place
    end
end
