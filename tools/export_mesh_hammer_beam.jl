# export_mesh_hammer_beam.jl: the hammer beam's surface and its first mode shapes, from the mesh the records were made on (BEAM_MESH),
# with the material and the clamp of the records; then the identified model on every stored test record.
#   julia --project=examples website/tools/export_mesh_hammer_beam.jl      (MORFETRANSIENTS: the package; BEAM_MESH: the .msh file; BEAM_FIT: the walkthrough's fit)
module BeamExport
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
using Arpack, MORFE, MORFEFerrite, Serialization
using MORFEFerrite.StructuralSVK: mechanical_model, SVKMaterial, RayleighDamping
BLAS.set_num_threads(1); α = 2 * 0.01 * 0.5374122
beam = mechanical_model(ENV["BEAM_MESH"]; material = SVKMaterial(E = 160.0e3, ν = 0.22, ρ = 2.32e-3), damping = RayleighDamping(α = α, β = 0.0), dirichlet = "Dirichlet", fe_order = 2, quad_order = 3)
free = beam.info.dof_to_free; surface = outer_surface(beam.info.dof_handler); at(v) = at_vertices(surface, v, d -> get(free, d, 0))
λ, V = eigs((beam.K + beam.K') / 2, beam.M; nev = 16, sigma = 0.0, which = :LM, tol = 1e-11, maxiter = 5000, v0 = collect(range(1.0, 2.0; length = size(beam.K, 1))))
o = sortperm(real.(λ)); ω = sqrt.(real.(λ[o])); Φ = real.(V[:, o])
@printf("first period %.10g ms; stored with the records: 11.691560055963539\n", 2π / ω[1])
abs(2π / ω[1] - 11.691560055963539) < 1e-6 || error("this is not the mesh of the records")
X = reduce(hcat, surface.nodes); lo = minimum(X; dims = 2); hi = maximum(X; dims = 2); L = hi[1] - lo[1]
share(j) = (s = reshape(at(Φ[:, j]), 3, :); [sum(abs2, s[c, :]) for c in 1:3] ./ sum(abs2, s))        # along, up (the hammer's direction), sideways
for j in 1:16; @printf("mode %d: %.5g times the first, shares of x, y, z %s\n", j, ω[j] / ω[1], string(round.(share(j); digits = 3))); end
up = [j for j in 1:16 if share(j)[2] > 0.9][1:min(7, end)]
modes = [(; number = j, role = "bending mode", frequency = 1000ω[j] / 2π, damping = α / (2ω[j]), kind = "in the plane of the hammers", shape = at(Φ[:, j] ./ maximum(abs, Φ[:, j]))) for j in up]
mid = (lo[3] + hi[3]) / 2
write_mesh("hammer_beam", surface; unit = "mm", modes, loads = [(; name = "hammer $k", at = [lo[1] + f * L, hi[2], mid], direction = [0.0, -1.0, 0.0]) for (k, f) in enumerate((0.31, 0.49, 0.69))],
    sensors = [(; name = "sensor $k", at = [lo[1] + f * L, lo[2], mid]) for (k, f) in enumerate((0.25, 0.5, 0.7))], period = 2π / ω[1], box = [lo[1], hi[1], lo[2], hi[2], lo[3], hi[3]])

include(joinpath(REPO, "examples", "hammer_beam", "identify.jl"))
fit = deserialize(ENV["BEAM_FIT"]); println("fields of the fit: ", propertynames(fit), "; of the model: ", propertynames(fit.model))
for r in beam_records()
    y = simulate(fit.model, r.path); h = r.t[2]; m = size(r.Y, 1); nl = size(r.path, 1) - 1
    e = norm(y .- r.C) / norm(r.C); @printf("%s (%s): error %.4g\n", r.name, r.split, e)
    write_columns("hammer_beam/runs", r.name * ".csv", "$(r.split) record $(r.name); time (ms), forces (N), velocities (m/s): measured (no added noise), identified model",
        vcat("time (ms)", ["force $j" for j in 1:nl], ["measured $i" for i in 1:m], ["identified $i" for i in 1:m]),
        Any[r.t, [[r.path[j + 1, :] ./ h; 0.0] for j in 1:nl]..., [r.C[i, :] for i in 1:m]..., [y[i, :] for i in 1:m]...])
end
end # module

module TowerIdentified
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
include(joinpath(REPO, "examples", "tower", "identify.jl"))
fit = deserialize(ENV["TOWER_FIT"]); R = tower_records()
for r in vcat(R.records, R.strong, R.aside)
    y = simulate(fit.model, r.path); h = r.t[2]; @printf("%s (%s): error %.4g\n", r.name, r.split, norm(y .- r.C) / norm(r.C))
    write_columns("tower_identification/runs", r.name * ".csv", "$(r.split) record $(r.name), $(r.cls); time (ms), ground acceleration (mm/ms²), tip drift (mm): measured (no added noise), identified model",
        ["time (ms)", "acceleration", "measured", "identified"], Any[r.t, [r.path[2, :] ./ h; 0.0], r.C[1, :], y[1, :]])
end
end # module
