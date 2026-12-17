# export_mesh_tower.jl: the tower's surface, its modes 1 and 3 (masters) and ten kept slaves, and the reduced model's runs that the
# tower page lets the visitor choose: five ground motions and several sizes, all with the one stored build of the walkthrough.
#   julia --project=examples website/tools/export_mesh_tower.jl      (MORFETRANSIENTS: the package; RECORDS: the stored full-model runs)
module TowerExport
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
using MORFETransients, Statistics, Serialization
using MORFETransients.OnlineIntegration: integrate_product
include(joinpath(REPO, "examples", "tower", "model.jl")); include(joinpath(REPO, "examples", "common", "ModelVariants.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
S = ball_setup(; nev = 24); T1 = S.T1
surface = outer_surface(S.dh); at(v) = at_vertices(surface, v, d -> get(S.m.free_to_local, d, 0))
zeta(w) = S.α / (2w) + S.β * w / 2
MASTERS = [1, 3]; KEPT = [6, 9, 12, 14, 18, 19, 23, 8, 15, 24]
modes = [(; number = j, role = j in MASTERS ? "master" : "kept slave", frequency = 1000S.ωs[j] / 2π, damping = zeta(S.ωs[j]), kind = string(S.kinds[j]),
             shape = at(S.Φ[:, j] ./ maximum(abs, S.Φ[:, j]))) for j in vcat(MASTERS, KEPT)]
Xf = S.m.Xd[:, S.free]
write_mesh("tower", surface; unit = "mm", modes, loads = [(; name = "horizontal ground motion", at = [0.0, 0.0, 0.0], direction = [1.0, 0.0, 0.0]),
        (; name = "vertical ground motion", at = [0.0, 0.0, 0.0], direction = [0.0, 0.0, 1.0])],
    sensors = [(; name = "tip drift", at = Xf[:, S.tip]), (; name = "ball drift", at = Xf[:, S.ball])], period = T1)

pc = deserialize(joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls")); projected = load_projected(pc)
cf = S.m.comp[S.free]; heights = sort(unique(round.(Xf[3, :]; digits = 6)))          # the build's further sensors: the axis, one per height
println("sensors of the build: ", size(pc.obs), "; heights of the axis: ", length(heights))
read_table(file) = (L = filter(l -> !startswith(l, "#"), readlines(file)); (split(L[1], ","), reduce(hcat, [[something(tryparse(Float64, x), NaN) for x in split(l, ",")] for l in L[2:end]])))
h = T1 / 400; n = 2400
piecewise(t, a, dt) = (k = floor(Int, t / dt + 1e-9); k + 2 > length(a) ? 0.0 : a[k + 1] + (a[k + 2] - a[k + 1]) * clamp(t / dt - k, 0, 1))
_, record = read_table(thesis_data("tower", "hector_mine", "record_B.csv")); dt = record[1, 2]
quake = [piecewise((j - 1) * h / 2, record[i, :], dt) for j in 1:(2n + 1), i in 2:3]
RECORDS = get(ENV, "RECORDS", ""); D28 = joinpath(INV, "day_2026-11-28", "ID", "data"); D27 = joinpath(INV, "day_2026-11-27", "ID_pm", "data")
# the other motions, horizontal, from the stored identification records: increments of the acceleration over the record's own steps
function increments(file)
    g = deserialize(file); dt0 = g.inc[1, 1]; a = g.inc[2, :] ./ g.inc[1, :]             # the mean acceleration of every step
    println(basename(file), ": step ", dt0, " ms = T1/", T1 / dt0, ", ", length(a), " steps, largest ", maximum(abs, a), " mm/ms²")
    return t -> (k = floor(Int, t / dt0 + 1e-9); k < 0 || k >= length(a) ? 0.0 : a[k + 1])
end
function manifest_motion(name)
    L = [parse.(Float64, split(l, ",")) for l in readlines(joinpath(INV, "ident_fastssm_2026-11-15", "data", "tower_rec", name * ".csv"))[2:end]]
    dt0 = L[1][2]; a = [l[3] / dt0 for l in L]
    println(name, ": step ", dt0, " ms = T1/", T1 / dt0, ", ", length(a), " steps, largest ", maximum(abs, a), " mm/ms²")
    return t -> (k = floor(Int, t / dt0 + 1e-9); k < 0 || k >= length(a) ? 0.0 : a[k + 1])
end
runs = Any[]
for s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
    push!(runs, ("hector_mine", "both motions", s, s .* quake)); push!(runs, ("hector_mine", "horizontal only", s, s .* hcat(quake[:, 1], zero(quake[:, 2]))))
end
push!(runs, ("hector_mine", "vertical only", 1.0, hcat(zero(quake[:, 1]), quake[:, 2])))
half = (0:2n) .* (h / 2)
for (name, f) in (("gm10", increments(joinpath(D28, "gm10_6T1_x1.0.jls"))), ("gm14", manifest_motion("gm14_6T1")),
    ("gm15", increments(joinpath(D27, "gm15_6T1.jls"))), ("gm16", increments(joinpath(D27, "gm16_6T1.jls"))))
    for s in (0.5, 1.0, 1.5)
        push!(runs, (name, "horizontal only", s, s .* hcat(f.(half), zeros(2n + 1))))
    end
end
folder = joinpath(RECORDS, "pc_results_2026-12-09", "B", "fom")
for (name, part, s, X) in runs
    y = integrate_product(pc, h, X).obs; yp = integrate_product(projected, h, X).obs
    head = ["time (ms)", "horizontal", "vertical", "tip reduced", "shear reduced", "tip projected", "shear projected"]
    columns = Any[(0:n) .* h, X[1:2:end, 1], X[1:2:end, 2], y[1, :], y[3, :], yp[1, :], yp[3, :]]
    size_name = s == 1 ? "1" : string(s)
    full = joinpath(folder, "s$(size_name)_$(Dict("both motions" => "HV", "horizontal only" => "H", "vertical only" => "V")[part])_npt400", "obs.csv")
    if name == "hector_mine" && isfile(full)
        hd, F = read_table(full); size(F, 2) == n + 1 || (println("length of ", full, ": ", size(F, 2)))
        for (c, i) in (("tip_drift_mm", 1), ("base_shear_N", 3))
            v = F[findfirst(==(c), hd), :]; push!(head, (i == 1 ? "tip" : "shear") * " full"); push!(columns, v)
            @printf("%s, %s, size %g, %s: reduced %.4g, projected %.4g\n", name, part, s, c, norm(y[i, :] .- v) / norm(v), norm(yp[i, :] .- v) / norm(v))
        end
    else
        @printf("%s, %s, size %g: no stored full run; largest tip drift %.4g mm, projected %.4g\n", name, part, s, maximum(abs, y[1, :]), maximum(abs, yp[1, :]))
    end
    write_columns("tower/runs", "$(name)_$(replace(part, " " => "_"))_$(size_name).csv", "$name, $part, size $s; tip drift (mm), base shear (N), accelerations (mm/ms²)", head, columns)
    if name == "hector_mine" && part == "both motions" && s == 1           # the whole axis, for the playback
        write_columns("tower", "axis_motion.csv", "horizontal displacement (mm) of the axis at the heights of the first line, every fourth step; the reduced model's own sensors",
            vcat("time (ms)", [@sprintf("%.6g", z) for z in heights]), Any[(0:4:n) .* h, [y[4 + k, 1:4:end] for k in eachindex(heights)]...])
    end
    flush(stdout)
end
end # module
