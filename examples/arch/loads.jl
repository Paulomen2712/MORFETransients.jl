# loads.jl (arch): the crown impact of Section 6.5 (Shallow arch under short pulses) and the stored records it is checked against.
# The impact: a half-sine pressure pulse of duration 0.1 T1 that starts at 0.5 T1, on the load pattern b of model.jl; its peak is
# P02 level / 0.2, where level is the impact's size in thicknesses h (0.2, 0.4, 0.8 h) and P02 the stored peak of the 0.2 h impact.
# The stored records (crown displacement, mm, from rest, mass damping) were made by the probe at T1/400 over 10 T1; the twins at
# T1/800 exist for 0.4 and 0.8 h. All are read from fixtures/.
const P02 = 2433.4362603961063

function impact(t, level)
    (s = (t - 0.5T1) / (0.1T1); 0 <= s <= 1 ? (P02 * level / 0.2) * sin(π * s) : 0.0)
end

# any other level would read the 0.8 h record, so it is refused
level_name(level) = level == 0.2 ? "0.2" : level == 0.4 ? "0.4" : level == 0.8 ? "0.8" :
                    throw(ArgumentError("no stored arch record at level $level h: the stored levels are 0.2, 0.4 and 0.8 h"))
readbin(f) = collect(reinterpret(Float64, read(f)))

# The stored crown record at the size level (mass damping), sampled on the T1/400 grid for its first period: (; values, source).
function stored_record(level)
    D = joinpath(FIXTURES, "investigations", "small_jobs_2026-11-15",
        "data", "arch_records", "L" * level_name(level))
    t = readbin(joinpath(D, "t.bin"))
    c = readbin(joinpath(D, "crown.bin"))
    ir = [argmin(abs.(t .- k * T1 / 400)) for k in 1:400]
    say(@sprintf("stored record %s: %d values, t[1] = %.6g (T1/400 = %.6g), length %.4g T1",
        D, length(t), t[1], T1 / 400, t[end] / T1))
    return (; values = c[ir], source = D)
end

# The stored Rayleigh-damped record of the size level: (; values, source); of its files only the 0.8 h one is in the data bundle.
function stored_rayleigh_record(level)
    LS = level_name(level)
    F = level == 0.2 ?
        joinpath(FIXTURES, "investigations", "pm_2026-11-22", "runs",
        "b2_arch_rayleigh", "fom_rayleigh_L0.2.csv") :
        joinpath(FIXTURES, "investigations", "night_2026-11-22",
        "runs", "f3_arch", "fom_rayleigh_L$(LS).csv")
    rr = [parse.(Float64, split(l, ","))
          for l in filter(l -> !startswith(l, "#"), readlines(F))[2:end]]
    say(@sprintf("stored record %s: %d rows, row 2 t/T1 = %.6g (expect 1/400 = %.6g), length %.4g T1",
        F, length(rr), rr[2][1], 1 / 400, rr[end][1]))
    return (; values = [r[2] for r in rr[2:401]], source = F)
end

# The stored twin at T1/800 (first period, on the T1/400 grid), or nothing where none was stored.
function stored_twin(level)
    F = joinpath(FIXTURES, "investigations", "night_2026-11-19", "data", "arch",
        "twin_L$(replace(level_name(level), "." => "p"))_npt800_10T1.csv")
    isfile(F) || return nothing
    tw = [parse.(Float64, split(l, ","))
          for l in filter(l -> !startswith(l, "#"), readlines(F))[2:end]]
    return (; values = [r[2] for r in tw[1:400]], t1 = tw[1][1], source = F)
end
