# loads.jl (beam over the electrode): the records of an example not in the thesis (Section 8.2 of an earlier draft), read from
# fixtures/ (the beam over an electrode about its bias, driven by the voltage; data only), every record with its split (train, val,
# test) and class in the folder's manifest (day_2026-11-20/ident/electro/records).
#   electro_records() -> Vector of records (common/RecordFiles.jl's format)
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "..", "common", "RecordFiles.jl"))
const INV = thesis_data("electrode_beam", "fixtures", "investigations")

function electro_records()
    read_manifest_yA(joinpath(INV, "day_2026-11-20", "ident", "electro", "records"))
end

# The seed of the 1 % sensor noise of the identification records written by acquisition_noise.jl (Julia's draws, MersenneTwister;
# the original drew numpy's default_rng(2001)). The Julia fits draw their own noise (IdentifyDeclaredMasters.jl).
const ELECTRO_NOISE_SEED = 2001
