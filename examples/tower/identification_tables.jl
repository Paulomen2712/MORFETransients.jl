# identification_tables.jl (tower): the tables of the fits of identify.jl (classes, backbone, fit log, pairs by share, per-draw medians, the
# verdict, the table per record), as the beam has them. No fit here. Shared code: examples/common/IdentificationTables.jl. The number of
# draws is the span of the chosen draw numbers (ten here) and the rule is nine tenths of them (9 of 10; 27 of 30 for thirty draws).
#
#   main(; fits = joinpath(@__DIR__, "out", "fits"), draws = 11:20, out = joinpath(@__DIR__, "out", "tables_d<first>to<last>"))
#
# From Git Bash: julia --project="$EX" identification_tables.jl draws=11:20
include(joinpath(@__DIR__, "identification_records.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentificationTables.jl"))

function main(; fits = joinpath(@__DIR__, "out", "fits"), draws = 11:20,
        out = joinpath(@__DIR__, "out", "tables_d$(first(draws))to$(last(draws))"))
    say(code_line())
    # a temporary folder with copies of the chosen draws' files: the shared code reads a whole folder
    # (copies, not symbolic links, which Windows makes only in Developer Mode or as administrator)
    mktempdir() do chosen
        for f in readdir(fits)
            m = match(r"^fit_p\d+_m\d+_d(\d+)_cap\d+\.jls$", f)
            m !== nothing && parse(Int, m[1]) in draws &&
                cp(abspath(joinpath(fits, f)), joinpath(chosen, f))
        end
        fit_tables("tower", chosen, out)
    end
end

function parse_draws(v)
    occursin(":", v) ? (:)(parse.(Int, split(v, ":"))...) : parse.(Int, split(v, ","))
end
abspath(PROGRAM_FILE) == @__FILE__() && main(;
    Dict(Symbol(k) => (k == "draws" ? parse_draws(v) : String(v))
for (k, v) in (split(a, "="; limit = 2) for a in ARGS))...)
