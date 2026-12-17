# identification_records.jl (tower): the records of the tower's identification (Section 8.2), read from fixtures/ (made by the
# full model of the tower on the coarse mesh, the ball as added mass, under base motion; data only). One load (the
# horizontal ground acceleration, as its increments), one reading (the tip drift), 400 readings per master period, six periods.
#   the pool       ten random base motions (bw_tr01..06, bw_va01, bw_va02, bw_te03, bw_te04): each draw trains on six and keeps four for
#                  validation. The last two were first test records and now belong to the pool
#   always train   the motions GM15 and GM16 of the data set at 1.5 and 3 times
#   tests          random motion at 1, 0.5 and 0.2 of the trained level, the window with a harmonic load, the shock, two windows of
#                  GM14, two pulses, the GM10 shape; GM15 and GM16 at size 1 (not independent: they train at 1.5 and 3 times)
#
#   tower_records() -> (; records, strong, aside), the arguments of fit_context (common/IdentifyDeclaredMasters.jl)
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "..", "common", "RecordFiles.jl"))
using Serialization
const INV = thesis_data("tower", "fixtures", "investigations")

# a full-model record (.jls) as the fit reads it: the tip drift at the readings, the load's increments summed over each reading step
function full_model_record(file, split, cls)
    g = deserialize(file)
    i = findfirst(==("x_tip"), g.read_rows)
    c = g.R[i, :]
    n = length(c)
    st = g.stride
    g.finite || error("$file: not finite")
    U = [sum(g.inc[2, ((k - 1) * st + 1):(k * st)]) for k in 1:(n - 1)]
    return (; name = g.name, split, cls, t = collect(0:(n - 1)) .* g.dtr,
        Y = reshape(copy(c), 1, :), C = reshape(c, 1, :),
        path = vcat(fill(g.dtr, 1, n - 1), reshape(U, 1, :)), start = 0)
end

function tower_records()
    R = read_manifest_yA(joinpath(INV, "ident_fastssm_2026-11-15", "data", "tower_rec"))
    R = [r.name in ("bw_te03", "bw_te04") ? merge(r, (; split = "val", cls = "val")) : r
         for r in R]
    D28 = joinpath(INV, "day_2026-11-28", "ID", "data")
    D27 = joinpath(INV, "day_2026-11-27", "ID_pm", "data")
    strong = [full_model_record(joinpath(D28, n * ".jls"), "train", "train")
              for n in ("gm15_6T1_x1.5", "gm15_6T1_x3.0", "gm16_6T1_x1.5", "gm16_6T1_x3.0")]
    push!(R, full_model_record(joinpath(D28, "gm10_6T1_x1.0.jls"), "test", "GM10 shape"))
    aside = [full_model_record(joinpath(D27, n * ".jls"), "test", "parent event x1 (not independent)")
             for n in ("gm15_6T1", "gm16_6T1")]
    h = R[1].t[2]
    for r in vcat(R, strong, aside)
        isapprox(r.t[2], h; rtol = 1e-10) ||
            error("$(r.name): step $(r.t[2]) differs from $h")
    end
    return (; records = R, strong, aside)
end
