# loads.jl (blade): the pressure histories on the blade's loaded face (Section 6.4 (Turbine blade under pressure loads)). The face's
# pattern g (−∫Nᵀn dΓ per Pa) is blade_common.jl's; a history p(t) in Pa multiplies it.
#
#   pulse_pressure(p0, tp, T1)   the smooth pulse (p0/2)(1 − cos 2πt/(tp T1)) for 0 ≤ t ≤ tp T1, zero after
#   sines_pressure(file, T1)     a sum of sines (file: omega, amp, phase per line, one header line), ramped in over the first
#                                period by r(t) = (1 − cos πt/T1)/2

function pulse_pressure(p0, tp, T1)
    t -> (0 <= t <= tp * T1) ? 0.5 * p0 * (1 - cos(2π * t / (tp * T1))) : 0.0
end

function sines_pressure(file, T1)
    rows = [parse.(Float64, split(l, ",")) for l in readlines(file)[2:end]]
    w = [r[1] for r in rows]
    a = [r[2] for r in rows]
    ph = [r[3] for r in rows]
    return t -> (t < T1 ? 0.5 * (1 - cos(π * t / T1)) : 1.0) *
                sum(a[i] * cos(w[i] * t + ph[i]) for i in eachindex(w))
end
