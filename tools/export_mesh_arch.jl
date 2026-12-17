# export_mesh_arch.jl: the arch's surface, its modes 3, 4, 8 (masters) and six kept slaves, and the reduced model at eight pulse sizes.
#   julia --project=examples website/tools/export_mesh_arch.jl       (MORFETRANSIENTS: the package; RECORDS: the stored full-model runs)
module ArchExport
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
include(joinpath(REPO, "examples", "arch", "reduced_model.jl"))
BLAS.set_num_threads(1); A = arch_model(); info = A.model.info
surface = outer_surface(info.dof_handler); at(v) = at_vertices(surface, v, d -> get(info.dof_to_free, d, 0))
α = A.S["alpha"][1]; ω3, ω4 = A.omega[3], A.omega[4]; bR = 2α / (ω4^2 - ω3^2); aR = α - bR * ω3^2     # the damping of `build`
MASTERS = [3, 4, 8]; KEPT = [12, 15, 21, 25, 29, 30]
modes = [(; number = j, role = j in MASTERS ? "master" : "kept slave", frequency = 1000A.omega[j] / 2π, damping = aR / (2A.omega[j]) + bR * A.omega[j] / 2, kind = "",
             shape = at(A.Phi[:, j] ./ maximum(abs, A.Phi[:, j]))) for j in vcat(MASTERS, KEPT)]
direction = [sum(A.b[i] for (d, i) in pairs(info.dof_to_free) if mod1(d, 3) == c; init = 0.0) for c in 1:3]; println("sum of the load pattern: ", direction)
pattern = at(A.b); println("largest entries of the load on the surface: ", sort(abs.(pattern); rev = true)[1:6])
loaded = findfirst(i -> abs(pattern[i]) > 0.99maximum(abs, pattern), eachindex(pattern)); println("a loaded vertex: ", surface.nodes[(loaded - 1) ÷ 3 + 1])
# the crown: the centre of the loaded line of vertices; the sensor's node lies on the same cross-section, between vertices
weight = [abs(pattern[3i - 1]) for i in eachindex(surface.nodes)]; crown = sum(weight .* surface.nodes) ./ sum(weight); println("centre of the load: ", crown)
write_mesh("arch", surface; unit = "mm", modes, loads = [(; name = "force at the crown", at = crown, direction = direction ./ norm(direction))],
    sensors = [(; name = "crown displacement", at = crown)], period = T1)

pc, _ = build(A; masters = MASTERS, joint = 3); projected = load_projected(pc); h = T1 / 400; n = 4000; RECORDS = get(ENV, "RECORDS", "")
stored(l) = l == 0.8 ? joinpath(FIXTURES, "investigations", "night_2026-11-22", "runs", "f3_arch", "fom_rayleigh_L0.8.csv") :
            l == 0.4 ? joinpath(RECORDS, "investigations/night_2026-11-22/runs/f3_arch/fom_rayleigh_L0.4.csv") :
            l == 0.2 ? joinpath(RECORDS, "investigations/pm_2026-11-22/runs/b2_arch_rayleigh/fom_rayleigh_L0.2.csv") : ""
for l in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    X = [impact((j - 1) * h / 2, l) for j in 1:(2n + 1)]; y = integrate_product(pc, h, X).obs[1, :]; yp = integrate_product(projected, h, X).obs[1, :]
    head = ["time (ms)", "force factor", "crown reduced", "crown projected"]; columns = Any[(0:n) .* h, X[1:2:end], y, yp]
    if isfile(stored(l))
        F = [parse(Float64, split(r, ",")[2]) for r in filter(r -> !startswith(r, "#"), readlines(stored(l)))[2:end]]; length(F) == n + 1 || error("rows $(length(F))")
        push!(head, "crown full"); push!(columns, F); @printf("pulse %g h: reduced %.4g, projected %.4g\n", l, window_error(y, F), window_error(yp, F))
    else
        @printf("pulse %g h: no stored full run; largest crown displacement %.4g mm\n", l, maximum(abs, y))
    end
    write_columns("arch/runs", "pulse_$(l).csv", "pulse of $l thicknesses; crown displacement (mm)", head, columns); flush(stdout)
end
end # module
