# declared_histories.jl (beam over the electrode): the histories of the declared fit (one pair, one master, cap 240) that
# the figures of an earlier draft's Section 8.2 (not in the thesis) draw, from the ten stored fits of each model (no fit here): the
# pulse pair at 0.2 of the gap (Figure electrode_beam_pulse_pair, top panel) and the spectrum of record noise_s15 (Figure
# electrode_beam_identification_spectrum). For each record: every draw's stored model and its m = 0 model run free on the record
# (F.test_error, F.simulate); the draw drawn is the median of the stored errors
# (fixtures/pc_results_2026-12-01/B/results_tr_20261201_1838/classes.csv); its histories are laid out as the figure files. Shared
# code: examples/common/DeclaredHistories.jl.
#
#   main(; out = joinpath(@__DIR__, "out", "declared"))   writes hist_electro_*.csv/.jls, spec_electro_declared.csv,
#       electro_pair_declared.csv, declared_draws.csv, declared_errors_from_histories.csv, declared_layout_gates.csv
#
# From Git Bash: julia --project="$EX" declared_histories.jl
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "DeclaredHistories.jl"))
const FX = thesis_data("electrode_beam", "fixtures")
const EARLIER = joinpath(FX, "docs", "thesis_draft_2026-11-25_day", "figures", "story_e_id")
const TAG = "examples/electrode_beam/declared_histories.jl"

function main(; out = joinpath(@__DIR__, "out", "declared"))
    out = mkpath(out)
    erec = electro_records()
    ld(d, m) = (
        s = deserialize(joinpath(FX, "pc_results_2026-12-01", "B", "fits",
            "electro_tr", "fit_p1_m$(m)_d$(d)_cap240.jls"));
        (s.model, s.weights))
    ce = joinpath(
        FX, "pc_results_2026-12-01", "B", "results_tr_20261201_1838", "classes.csv")
    cases = [declared_case("electro_" * rn, erec, rn, 1, ld, 1:10,
                 ce; cap = 240, p = 1, out, tag = TAG)
             for rn in ("noise_s15", "pulsepair_0.2g0")]
    ERR = write_declared_draws(out, cases; tag = TAG)
    H(n) = deserialize(joinpath(out, "hist_$n.jls"))
    G = []
    spectrum_file(
        H("electro_noise_s15"), ERR, joinpath(EARLIER, "spec_electro_lines_n_2811s.csv"),
        "spec_electro_declared.csv",
        "example electro (beam over an electrode), one pair, one master, cap 240 (pc_results_2026-12-01/B/fits/electro_tr)"; out, gates = G, tag = TAG)
    electrode_pair_file(H("electro_pulsepair_0.2g0"), ERR,
        joinpath(EARLIER, "med_electro_pair_a_2811s.csv"); out, gates = G, tag = TAG)
    write_layout_gates(out, G)
    foreach(println, G)
    say("declared histories done: ", out)
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
