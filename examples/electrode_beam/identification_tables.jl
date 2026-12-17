# identification_tables.jl (electrode_beam): the tables of the declared-structure fits of identify.jl (classes, backbone, fit log, pairs by share,
# per-draw medians, the verdict of Chapter 8's rule, the table per record) from a folder of fit files; Figures electrode_beam_pulse_pair (bottom panel: classes.csv) and electrode_beam_identification_spectrum (backbone.csv)
# read them. No fit here. Shared code: examples/common/IdentificationTables.jl.
#
#   main(; fits = joinpath(@__DIR__, "out", "fits_tr"), out = joinpath(@__DIR__, "out", "tables"))
#   main(; fits = "stored")   the stored fits (fixtures/pc_results_2026-12-01/B/fits/electro_tr), out = out/tables_stored
#
# From Git Bash: julia --project="$EX" identification_tables.jl [fits=stored]
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentificationTables.jl"))

function main(; fits = joinpath(@__DIR__, "out", "fits_tr"), out = nothing)
    if fits == "stored"
        fits = thesis_data("electrode_beam", "fixtures",
            "pc_results_2026-12-01", "B", "fits", "electro_tr")
        out === nothing && (out = joinpath(@__DIR__, "out", "tables_stored"))
    end
    out === nothing && (out = joinpath(@__DIR__, "out", "tables"))
    say(code_line())
    fit_tables("electro", fits, out)
end

abspath(PROGRAM_FILE) == @__FILE__() && main(;
    Dict(Symbol(k) => String(v) for (k, v) in (split(a, "="; limit = 2) for a in ARGS))...)
