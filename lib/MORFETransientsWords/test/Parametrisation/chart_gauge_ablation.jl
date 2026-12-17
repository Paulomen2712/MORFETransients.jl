# The chart-gauge ablation of the `MasterSet` solve (the earlier form of the solve): the
# letter words bordered by the empty word's gauge table instead of on every kept row, so the
# kept band's letter content stays in `W` — where, under `word_rule = :input`, it has no drift
# equation. It is the gauge that fails and never a result; this file is its only door, an
# internal function of the solver (`_chart_gauge_solve`) and not a keyword.
#
# Included by the tests that measure the `MasterSet` solve against it: test_kept_letters.jl,
# test_masters_chart.jl (G2's "over every word" statement) and test_masters_wired.jl.

function chart_gauge_ablation(model, ms, z_mset, z_resonance_set; kwargs...)
    MORFETransientsWords.WordParametrisationMethod._chart_gauge_solve(model, ms, z_mset,
        z_resonance_set; kwargs...)
end
