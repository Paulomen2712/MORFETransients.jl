# loads.jl (tower): the ground motion of Section 6.3 (Television tower under an earthquake). The horizontal letter: a recorded ground
# acceleration (a .jls with the fields acc and dtn; the thesis's record gm14_6T1 by default), linear between readings and zero after
# the record. The vertical letter: the recorded table motion GM10 (200 readings over 2 periods of the tower it was recorded for,
# mapped period for period onto the record's clock T1REF = 100 dtn), peak 1, times vh and the horizontal peak.
#   record_acceleration(file) -> (acc(t), tend, max|acc|, HACC, HDT)
#   vertical_letter(HACC, HDT, peak) -> av(t)
const GM14 = joinpath(
    INV, "feedback_2026-11-05", "fernsehturm", "data", "rec", "gm14_6T1.jls")
function record_acceleration(file)
    r = deserialize(file)
    acc, dt = r.acc, r.dtn
    tend = (length(acc) - 1) * dt
    g(t) = t >= tend ? 0.0 :
           (k = clamp(floor(Int, t / dt + 1e-9), 0, length(acc) - 2);
        s = clamp(t - k * dt, 0.0, dt); acc[k + 1] + (acc[k + 2] - acc[k + 1]) * s / dt)
    return g, tend, maximum(abs, acc), acc, dt
end
function vertical_letter(HACC, HDT, pv)
    GM10 = deserialize(joinpath(
        INV, "day_2026-11-03", "d1", "tower_rung", "data", "tower_nl", "GM10.jls"))
    G10 = vec(GM10.ch["ground_acc"])
    G10TAU = collect((0:(length(G10) - 1)) ./ 100)
    interp(ta, a, t) = (k = searchsortedlast(ta, t);
        k < 1 ? a[1] :
        k >= length(ta) ? a[end] :
        a[k] + (a[k + 1] - a[k]) * (t - ta[k]) / (ta[k + 1] - ta[k]))
    NH = length(HACC)
    tg = (0:(NH - 1)) .* HDT
    T1REF = 100HDT
    VS = [τ <= G10TAU[end] ? interp(G10TAU, G10, τ) : 0.0 for τ in tg ./ T1REF]
    VS ./= maximum(abs, VS)
    pwl(a, dt, t) = t < 0 || t >= (length(a) - 1) * dt ? 0.0 :
                    (k = min(floor(Int, t / dt + 1e-12), length(a) - 2);
        s = t - k * dt; a[k + 1] + (a[k + 2] - a[k + 1]) * s / dt)
    return t -> pv * pwl(VS, HDT, t)
end
