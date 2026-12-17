# loads.jl (axial beam): one record of an example not in the thesis (Section 7.5 of an earlier draft). The axial pulsation P(t) = P0
# sin(Omega t) (compression positive), P0 = pf P_cr, Omega = om omega_1; the lateral impact a half sine of width tw T1 starting at ti T1,
# sized so that mode 1's impulse response at the readout peaks at amp times the thickness (linear, mode 1).
#
#   axial_record(pf, om, amp, ti; tw = 0.125, len = 10.0) -> (; lat, axl, name, P0, Omega, impulse, peak, pf, om, amp, ti, tw, len)
#   RECORDS: the five records of the figures (1: P 0.25 P_cr, 1.5 omega_1, impact 5 % of the thickness at 0.25 T1; 2 to 5 change
#            one setting each: axial level 0.4 P_cr; frequency 1.2 omega_1; impact at 1.0 T1; impact 10 %)
function axial_record(pf, om, amp, ti; tw = 0.125, len = 10.0)
    P0 = pf * PCR
    Ω = om * OMEGA1
    imp = amp * THICK_Y * OMEGA1 / Φ[ROW, 1]^2
    A = imp * π / (2 * tw * T1)
    lat(t) = (s = t - ti * T1; 0 <= s <= tw * T1 ? A * sin(π * s / (tw * T1)) : 0.0)
    axl(t) = P0 * sin(Ω * t)
    name = @sprintf("rec_P%.3g_O%.3g_A%.3g_ti%.3g_tw%.3g_L%.3g", pf, om, amp, ti, tw, len)
    return (;
        lat, axl, name, P0, Omega = Ω, impulse = imp, peak = A, pf, om, amp, ti, tw, len)
end
const RECORDS = [
    (1, 0.25, 1.5, 0.05, 0.25), (2, 0.4, 1.5, 0.05, 0.25), (3, 0.25, 1.2, 0.05, 0.25),
    (4, 0.25, 1.5, 0.05, 1.0), (5, 0.25, 1.5, 0.10, 0.25)]

# the stored full-model run of a record (fixtures/fom/<name>_npt<npt>/obs.csv, written by full_model.jl): the readout column
function stored_full(name, npt; latonly = false)
    f = joinpath(FIXTURES, "fom", name * (latonly ? "_lat" : "") * "_npt$npt", "obs.csv")
    isfile(f) || return nothing
    return [parse(Float64, split(l, ",")[3])
            for l in filter(l -> !startswith(l, "#"), readlines(f))[2:end]]
end
