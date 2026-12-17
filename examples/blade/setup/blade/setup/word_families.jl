# setup/word_families.jl — the two word families the blade's stored artifacts are sliced to.
#
# The blade's charts on disk (results/solve/…) were solved under earlier FEM word
# rules, since retired from the solver (the tail rule `TailRule` with
# `word_rule = :input` replaced them). The stages that read those artifacts slice them with
# `restrict_words(W, R, family)` — a control that deletes words, bit-identical to a solve on the
# family because both families are closed under subsequences (WP-14).

"""The noise-only family: `()`, `(0)`, and per channel `ℓ^k` (the record's `:fem`)."""
function noise_only_family(w)
    letters = Int.(MORFETransients.Words.letters(w))
    isempty(letters) && return true
    letters == [0] && return true
    first(letters) == 0 && return false
    return all(==(first(letters)), letters)
end

"""The drift-tail family: `()`, `(0)`, and per channel `ℓ^k` and `ℓ^k·0` (the record's `:fem_drift`)."""
function drift_tail_family(w)
    letters = Int.(MORFETransients.Words.letters(w))
    channel = 0
    for (position, letter) in enumerate(letters)
        if letter == 0
            position == length(letters) || return false
        else
            channel == 0 && (channel = letter)
            channel == letter || return false
        end
    end
    return true
end
