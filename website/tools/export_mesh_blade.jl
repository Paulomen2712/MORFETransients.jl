# export_mesh_blade.jl: the blade's surface, its modes 1, 3, 2 (masters) and six kept slaves, and the reduced model under pulses of
# eight sizes, shorter pulses and random pressures, all with the stored build of the walkthrough.
#   julia --project=examples website/tools/export_mesh_blade.jl      (MORFETRANSIENTS: the package; RECORDS: the stored full-model runs)
module BladeExport
const REPO = get(ENV, "MORFETRANSIENTS", normpath(joinpath(@__DIR__, "..", "..")))
include(joinpath(@__DIR__, "export_mesh_common.jl"))
isdefined(Main, :FigureMetrics) || @eval Main module FigureMetrics end   # as examples/blade/model.jl: the set-up then skips its logging file
include(joinpath(REPO, "examples", "blade", "joint_orders.jl")); include(joinpath(REPO, "examples", "blade", "loads.jl"))
using Serialization
BLAS.set_num_threads(1); C = blade_chart_case(; nev = 28); case = C.B.case; T1 = BLADE_T1
surface = outer_surface(case.dh); at(v) = at_vertices(surface, v, d -> get(case.free_to_local, d, 0))
MASTERS = [1, 3, 2]; KEPT = [j for j in BLADE_KERNEL if !(j in MASTERS)]
modes = [(; number = j, role = j in MASTERS ? "master" : "kept slave", frequency = C.ω[j] / 2π, damping = BLADE_ALPHA / (2C.ω[j]), kind = "",
             shape = at(C.Φ[:, j] ./ maximum(abs, C.Φ[:, j]))) for j in vcat(MASTERS, KEPT)]
# the pressure: one arrow at points of the loaded face, along the mean force
B = C.B; force = zeros(3); back = Dict(i => d for (d, i) in case.free_to_local)
for i in 1:C.n; force[mod1(back[i], 3)] += C.g[i]; end
g = at(C.g); middle = [sum(surface.nodes[i][c] for i in eachindex(surface.nodes)) / length(surface.nodes) for c in 1:3]
points = [surface.nodes[argmin([abs(x[B.span_axis] - (B.lo[B.span_axis] + f * B.L)) + (norm(g[(3i - 2):(3i)]) > 0 ? 0.0 : 1e9) +
                                0.3norm([x[c] - middle[c] for c in 1:3 if c != B.span_axis]) for (i, x) in enumerate(surface.nodes)])] for f in (0.25, 0.5, 0.75, 0.95)]
println("span axis ", B.span_axis, ", clamp at ", B.x_root, ", force per unit pressure ", force)
write_mesh("blade", surface; unit = "m", modes, loads = [(; name = "pressure", at = p, direction = force ./ norm(force)) for p in points],
    sensors = [(; name = "tip displacement", at = B.coords[B.sensors[4].node])], period = T1, loaded = [[f[1], f[2]] for f in B.facets])

pc = deserialize(joinpath(ENV["MORFE_DATA"], "pm_2026-11-22", "runs", "mc_master_curves", "blade_m1-3-2_60a2b4e.jls")); projected = load_projected(pc)
ROM = joinpath(get(ENV, "RECORDS", ""), "investigations/afternoon_2026-11-13/blade_rom/data"); P0 = 7447.8
runs = Any[("one_period", s, pulse_pressure(s * P0, 1.0, T1), 400, s == 1 ? "pulse_P0_7447p8_npt400" : s == 0.5 ? "pulse_P0_3723p9_npt400" : "") for s in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)]
append!(runs, Any[("quarter_period", 0.5, pulse_pressure(7456.74, 0.25, T1), 400, "pulse_P0_7456p74_tp0p25_npt400"), ("quarter_period", 1.0, pulse_pressure(14913.488661612775, 0.25, T1), 400, "pulse_P0_14913p5_tp0p25_npt400"),
    ("sixteenth_period", 1.0, pulse_pressure(59582.4, 0.0625, T1), 800, "pulse_P0_59582p4_tp0p0625_npt800")])
for (k, f) in enumerate(("sines.csv", "sines_p2.csv", "sines_p3.csv"))
    file = joinpath(ROM, "noise", f); isfile(file) || continue
    push!(runs, ("random_$k", 1.0, sines_pressure(file, T1), 400, k == 1 ? "noise_sines_npt400" : "noise_sines_p$(k)_npt400"))
end
for (name, s, p, npt, tag) in runs
    file = isempty(tag) ? "" : joinpath(ROM, "pulse", tag, "obs.csv"); tag == "pulse_P0_7447p8_npt400" && (file = joinpath(PDIR, tag, "obs.csv"))
    h = T1 / npt; full = nothing; n = 16npt
    if isfile(file)
        L = readlines(file); hd = split(L[1], ","); k = findfirst(==("tip_disp_m"), hd); full = [parse(Float64, split(l, ",")[k]) for l in L[2:end]]; n = length(full) - 1
    end
    X = [p((j - 1) * h / 2) for j in 1:(2n + 1)]; y = integrate_product(pc, h, X).obs[1, :]; yp = integrate_product(projected, h, X).obs[1, :]
    head = ["time (s)", "pressure (Pa)", "tip reduced", "tip projected"]; columns = Any[(0:n) .* h, X[1:2:end], 1000y, 1000yp]
    if full !== nothing
        push!(head, "tip full"); push!(columns, 1000full); @printf("%s, size %g: reduced %.4g, projected %.4g\n", name, s, relL2(y, full), relL2(yp, full))
    else
        @printf("%s, size %g: no stored full run; largest tip displacement %.4g mm\n", name, s, 1000maximum(abs, y))
    end
    write_columns("blade/runs", "$(name)_$(s).csv", "$name, size $s; tip displacement (mm)", head, columns); flush(stdout)
end
end # module
