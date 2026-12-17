# export_car_levels.jl: the runs the car's page lets the visitor choose among: the walkthrough's fifty roads at three road levels, one build.
#   julia --project=examples website/tools/export_car_levels.jl      (MORFETRANSIENTS: the package)
module Car
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
using MORFETransients; using MORFETransients.OnlineIntegration: integrate_product
const E = joinpath(REPO, "examples", "car"); include(joinpath(REPO, "examples", "common", "Walkthrough.jl")); include(joinpath(E, "model.jl")); include(joinpath(E, "loads.jl")); include(joinpath(E, "full_model.jl"))
module Levels; include(joinpath(get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", ".."))), "examples", "car", "levels_spectra.jl")); end
include(joinpath(REPO, "examples", "common", "ModelVariants.jl"))
ops = car_operators(); body, wheel = car_pairs(ops); pc = parametrise(ops, body, [wheel]; master_order = 7, joint_order = 5, max_load_letters = 3); projected = load_projected(pc)
steps = 2^16; h = T / steps; generator = Levels.numpy_rng(Levels.seed_of(5.0)); phases = [Levels.numpy_uniform(generator, 0.0, 2π, 3819) for _ in 1:50]
window = round(Int, 30 / h):4:round(Int, 32.5 / h)
for level in (2.5, 5.0, 8.0)
    head = ["time (s)"]; columns = Any[collect(window) .* h]; errors = String[]
    for (k, p) in enumerate(phases)
        r, rdot = road(p, level, steps); X = road_load(r, rdot); F = car(r, rdot, steps); y = integrate_product(pc, h, X).obs; yp = integrate_product(projected, h, X).obs
        e = [norm(v[i, :] .- F[i, :]) / norm(F[i, :]) for i in (2, 1) for v in (y, yp)]; push!(errors, join((@sprintf("%.5g", x) for x in e), " "))
        k % 10 == 1 && (@printf("level %g road %d: wheel reduced %.4g projected %.4g, body %.4g %.4g\n", level, k, e...); flush(stdout))
        append!(head, ["road $k", "full $k", "reduced $k", "projected $k"]); append!(columns, Any[r[1:2:end][window .+ 1], F[2, window .+ 1], y[2, window .+ 1], yp[2, window .+ 1]])
    end
    write_columns("car/runs", "level_$(level).csv", "road level $level; elevation and wheel displacement (m) in a window; errors over the 60 s, per road: wheel reduced, wheel projected, body reduced, body projected: " * join(errors, "; "), head, columns)
end
end # module
