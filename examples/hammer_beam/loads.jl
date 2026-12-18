# loads.jl (beam under the hammer): the records of Section 8.1 (Beam under hammer impacts), read from fixtures/ (made by the mesh
# acquisition of the clamped-clamped beam under hammer taps; data only). Training and validation: the R1_train_* and R1_val_* records
# of the acquisition (ident_fastssm_2026-11-15); tests: the test_mesh_* records (night_2026-11-14), single taps and tap pairs.
#   beam_records() -> Vector of records (common/RecordFiles.jl's format)
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "..", "common", "RecordFiles.jl"))
const INV = thesis_data("hammer_beam", "fixtures", "investigations")

function beam_records()
    BD = joinpath(INV, "ident_fastssm_2026-11-15", "data", "beam_mesh_acq")
    R = []
    for f in sort(readdir(BD))
        startswith(f, "R1_train_") && push!(R, read_yA(joinpath(BD, f), "train", "train"))
        startswith(f, "R1_val_") && push!(R, read_yA(joinpath(BD, f), "val", "val"))
    end
    MD = joinpath(INV, "night_2026-11-14", "ident_beam", "data", "mesh_acq")
    for f in sort(readdir(MD))
        startswith(f, "test_mesh_") && endswith(f, ".csv") &&
            push!(R, read_yA(joinpath(MD, f), "test", f[11:(end - 4)]))
    end
    return R
end

# The hit lists of the identification pool (which point, when, how hard: hit_lists.jl) are drawn by Julia's
# Random.Xoshiro at seed hit_seed(draw) (the original Python script drew them with numpy's default_rng at the same integers).
# The pool's fourteen full-mesh records are draw 1.
const HIT_GENERATOR = "Random.Xoshiro"
hit_seed(draw) = 20261114 + 101 * (draw - 1)
# The acquisition's 1 % sensor noise (acquisition.jl): Julia's Random.Xoshiro, one stream per record, at
# beam_mesh_acq.py's seed rule 1000003 draw + crc32("H2" + name) mod 2^32 (zlib's crc32: crc32_zlib in acquisition.jl).
acq_noise_seed(short, draw) = (1000003 * draw + Int(crc32_zlib("H2" * short))) % 2^32
