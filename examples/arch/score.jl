# score.jl (arch): the error of Section 6.5 (Shallow arch under short pulses) (Figure C.8 of an earlier draft is not in the thesis):
# the relative L2 norm of the crown displacement over 0.5 to 10 master periods (from the impact on), on the T1/400 grid of 4001 points
# (the first one, t = 0, zero).
#
#   window_error(y, ref)            the error of a history y against a reference ref, both on that grid
#   reference_on_grid(file)         a full-model crown history (CSV: time, crown; any step that divides T1/400) on that grid
#   main(; histories, references, levels = ("0.2", "0.4"), joints = 1:3)
#        scores the words histories (out/ of reduced_model.jl or stored ones, columns t, full400, words, projected) against the
#        T1/800 and T1/1600 references; the reference's own error is one third of their difference (Section 2.2: the coarser
#        and the finer solution carry about 4/3 and 1/3 of their difference). Returns the rows; prints them.
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using Printf, LinearAlgebra
if !isdefined(@__MODULE__, :T1)
    const T1 = 2π / 1.7802152227
end
if !isdefined(@__MODULE__, :FIXTURES)
    const FIXTURES = thesis_data("arch", "fixtures")
end
const H400 = T1 / 400;
const T400 = collect(0:4000) .* H400;
const WINDOW = (T400 ./ T1) .>= 0.5

window_error(y, ref) = norm(y[WINDOW] .- ref[WINDOW]) / norm(ref[WINDOW])

function csv_rows(f)
    [parse.(Float64, split(l, ","))
     for l in readlines(f) if !startswith(l, "#") && !startswith(l, "t") && !isempty(l)]
end
function on_grid(t, y)
    out = zeros(4001)
    for k in 2:4001
        i1 = clamp(searchsortedfirst(t, T400[k]), 2, length(t))
        i = abs(t[i1] - T400[k]) < abs(t[i1 - 1] - T400[k]) ? i1 : i1 - 1
        abs(t[i] - T400[k]) < 1e-3 * H400 || error("grid mismatch")
        out[k] = y[i]
    end
    out
end
reference_on_grid(file) = (A = csv_rows(file); on_grid(first.(A), last.(A)))

# the stored Rayleigh-damped full model at T1/400 over 10 T1, all 4001 rows (column 2: crown, mm)
function stored_rayleigh_full(level)
    F = level == 0.2 ?
        joinpath(FIXTURES, "investigations", "pm_2026-11-22", "runs",
        "b2_arch_rayleigh", "fom_rayleigh_L0.2.csv") :
        joinpath(FIXTURES, "investigations", "night_2026-11-22",
        "runs", "f3_arch", "fom_rayleigh_L$(level).csv")
    return [parse(Float64, split(l, ",")[2])
            for l in filter(l -> !startswith(l, "#"), readlines(F))[2:end]]
end

function main(; histories, references, levels = ("0.2", "0.4"), joints = 1:3)
    ref(lev, n) = reference_on_grid(joinpath(
        references, "arch_fom_rayleigh_L$(replace(lev, "." => "p"))_npt$(n)_10T1.csv"))
    res = []
    for lev in levels
        R8 = ref(lev, 800)
        R16 = ref(lev, 1600)
        own = window_error(R8, R16) / 3
        for q in joints
            A = csv_rows(joinpath(histories, "arch_joint_m3-4-8_q$(q)_L$(lev)_crown.csv"))
            length(A) == 4001 || error("rows")
            yw = [a[3] for a in A]
            yp = [a[4] for a in A]
            r = (; level = lev, q, error_1600 = window_error(yw, R16),
                projected_1600 = window_error(yp, R16), own_error = own,
                error_800 = window_error(yw, R8), projected_800 = window_error(yp, R8))
            @printf("%s h q %d: words %.4e (T1/800 %.4e), load projected %.4e (T1/800 %.4e), reference's own error %.3e\n",
                lev, q, r.error_1600, r.error_800, r.projected_1600, r.projected_800, own)
            push!(res, r)
        end
    end
    return res
end
