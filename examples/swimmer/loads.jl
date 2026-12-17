# loads.jl (swimmer): the records of Example 7.1 (Records of the swimmer, Section 7.3), read from fixtures/ (the swimmer driven by its
# random stroke; data only). Draw d's folder export_swimmer[_d<d>] holds the training, validation and test records with their split;
# the fresh test set is read beside them.
#   swimmer_records(d) -> Vector of records (common/RecordFiles.jl's format);  fresh_records() -> the fresh test set
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "..", "common", "RecordFiles.jl"))
const INV = thesis_data("swimmer", "fixtures", "investigations")
const EXD = joinpath(INV, "identification_examples_2026-11-13", "data")

swimmer_records(d) = read_export(joinpath(EXD, "export_swimmer" * (d == 1 ? "" : "_d$d")))
fresh_records() = read_export(joinpath(INV, "night_2026-11-25", "ident", "fresh_swimmer"))
