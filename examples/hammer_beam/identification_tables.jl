# identification_tables.jl (hammer_beam): the tables of the declared-structure fits of identify.jl (classes, backbone, fit log, pairs by share,
# per-draw medians, the verdict of a rule over the draws, the table per record) from a folder of fit files of the earlier setting;
# the figure scripts hammer_beam_error_by_masters and hammer_beam_backbone read them (classes.csv, backbone.csv). The thesis's Figures
# 8.3 and 8.4 come from the thirty-draw setting of Chapter 8, not from these tables. No fit here. Shared code: examples/common/IdentificationTables.jl.
#
#   main(; fits = joinpath(@__DIR__, "out", "fits_tr"), out = joinpath(@__DIR__, "out", "tables"))
#   hits: the stored tap records (fixtures/pc_results_2026-12-01/A/hits_r3) scored and counted, as in the stored tables
#   logs: a folder of fit_*.log whose "TASK tr_beam_p7_m<m>_d<d>_cap240 ERROR" lines count a draw that failed before its fit (draw 7)
#   main(; fits = "stored")   the stored fits (fixtures/pc_results_2026-12-01/A/fits/beam_tr), out = out/tables_stored
#
# From Git Bash: julia --project="$EX" identification_tables.jl [fits=stored]
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentificationTables.jl"))

function main(; fits = joinpath(@__DIR__, "out", "fits_tr"),
        out = nothing,
        hits = thesis_data(
            "hammer_beam", "fixtures", "pc_results_2026-12-01", "A", "hits_r3"),
        logs = "")
    if fits == "stored"
        fits = thesis_data(
            "hammer_beam", "fixtures", "pc_results_2026-12-01", "A", "fits", "beam_tr")
        out === nothing && (out = joinpath(@__DIR__, "out", "tables_stored"))
    end
    out === nothing && (out = joinpath(@__DIR__, "out", "tables"))
    say(code_line())
    fit_tables("beam", fits, out; hits, logs)
end

abspath(PROGRAM_FILE) == @__FILE__() && main(;
    Dict(Symbol(k) => String(v) for (k, v) in (split(a, "="; limit = 2) for a in ARGS))...)
