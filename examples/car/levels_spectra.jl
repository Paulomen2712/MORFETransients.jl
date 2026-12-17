# levels_spectra.jl (car): the data of the figures rw_car_levels (not in the thesis) and rw_car_psd (an earlier drawing of Figure 6.2,
# fig:E-car-psd), Section 6.2 (Car suspension on a rough road): the quarter car's rows
# (lin, eq13, eq15, mixed1, words3: the hand-built chart, kinds 1 to 3 of the kernel) against the full car on 50
# roads per level, each level with its own numpy seed 20261109 + round(100 level); the relative rms errors per road and the mean
# periodogram of the wheel travel. Port of qc_part1.py with its kernel qc_kern.c; the kernel is
# the one of letters_chart.jl with kind 1 added; the roads come from examples/common/NumpyRandom.jl.
#
#   main(; levels = LEVELS_P1, roads = 50, psd_levels = [1.5, 10.0], nstep = 2^16, dec = 4, out = joinpath(@__DIR__, "out", "levels_spectra"))
#     writes records_eps<level>.csv (per road: rel_xu, rel_xs, rel_tyre, rel_body_acc, diverged_step; the five rows) and
#     psd_eps<level>.csv (omega, the mean periodogram per rad/s of full, lin, eq13, eq15, mixed1, words3, omega <= 100).
#
# From Git Bash: julia --project="$EX" levels_spectra.jl
using FFTW
include(joinpath(@__DIR__, "letters_chart.jl"))
include(joinpath(@__DIR__, "..", "common", "NumpyRandom.jl"));
using .NumpyRandom

const LEVELS_P1 = [0.5, 1.0, 1.5, 2.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0]
const ROWS_P1 = [("lin", 1, 0), ("eq13", 2, 0), ("eq15", 3, 0),
    ("mixed1", 3, 1 | 2 | 4), ("words3", 3, 31)]
seed_of(eps) = 20261109 + round(Int, 100 * eps)     # qc_engine.seed_of (Python's round: halves to even; no level here is a half)

# kind 1, the linearised car (rhs_real with lin = 1)
@inline function rhs_lin(K, S, h, hd)
    xs, xu, vs, vu = S
    r = xs - xu
    rd = vs - vu
    a1 = 0.0
    a2 = 0.0
    G = K.ku*h + K.cu*hd
    return (vs, vu, (-K.ks*r - K.cs*rd - a1*r*r*r)/K.ms,
        (K.ks*r + K.cs*rd + a1*r*r*r - K.ku*xu - K.cu*vu - a2*xu*xu*xu + G)/K.mu)
end

# qc_run, all kinds 0 to 3, no jumps: (nd + 1) x 4 of (x_s, x_u, v_s, v_u) every dec steps (NaN after a divergence), rc
function run_row(K, kind, fl, H, Hd, nstep, dt, dec)
    nd = nstep ÷ dec
    Y = zeros(nd + 1, 4)
    Sr = (0.0, 0.0, 0.0, 0.0)
    Sc = (0.0im, 0.0im, 0.0im)
    ns = kind == 2 ? 1 : 3
    for n in 0:(nstep - 1)
        i = 2n + 1
        if kind <= 1
            f = kind == 0 ? rhs_real : rhs_lin
            k1 = f(K, Sr, H[i], Hd[i])
            k2 = f(K, Sr .+ 0.5*dt .* k1, H[i + 1], Hd[i + 1])
            k3 = f(K, Sr .+ 0.5*dt .* k2, H[i + 1], Hd[i + 1])
            k4 = f(K, Sr .+ dt .* k3, H[i + 2], Hd[i + 2])
            Sr = Sr .+ dt/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
            X = Sr
        else
            c1 = rhs_chart(K, kind, fl, Sc, H[i], Hd[i])
            T1 = stage(Sc, 0.5*dt, c1, ns)
            c2 = rhs_chart(K, kind, fl, T1, H[i + 1], Hd[i + 1])
            T2 = stage(Sc, 0.5*dt, c2, ns)
            c3 = rhs_chart(K, kind, fl, T2, H[i + 1], Hd[i + 1])
            T3 = stage(Sc, dt, c3, ns)
            c4 = rhs_chart(K, kind, fl, T3, H[i + 2], Hd[i + 2])
            Sc = rk4_update(Sc, dt, c1, c2, c3, c4, ns)
            X = recon(K, kind, Sc)
        end
        if !(abs(X[1]) < 1e3 && abs(X[2]) < 1e3 && abs(X[3]) < 1e5 && abs(X[4]) < 1e5)
            Y[(cld(n + 1, dec) + 1):end, :] .= NaN
            return Y, 1 + n
        end
        (n + 1) % dec == 0 && (Y[(n + 1) ÷ dec + 1, :] .= X)
    end
    return Y, 0
end

function tyre_load(K, xu, vu, h, hd)
    K.ku .* (xu .- h) .+ K.cu .* (vu .- hd) .+ K.k2 .* (xu .- h) .^ 3.0
end   # numpy: ** 3 is power(x, 3)
function body_acc(K, xs, xu, vs, vu)
    (r = xs .- xu; (-K.ks .* r .- K.cs .* (vs .- vu) .- K.k1 .* r .^ 3.0) ./ K.ms)
end
function periodogram(y, dtd)                        # qc_engine.periodogram for one record: numpy's hanning, rfft, per rad/s
    n = length(y)
    win = [0.5 + 0.5 * cos(π * (1 - n + 2k) / (n - 1)) for k in 0:(n - 1)]
    F = rfft(win .* (y .- mean(y)))
    S = 2 .* abs.(F) .^ 2 .* dtd ./ sum(win .^ 2) ./ (2π)
    return [2π * (k * (1.0 / (n * dtd))) for k in 0:(length(F) - 1)], S   # numpy: 2 pi rfftfreq(n, dtd)
end

function main(; levels = LEVELS_P1, roads = 50, psd_levels = [1.5, 10.0], nstep = 2^16,
        dec = 4, out = joinpath(@__DIR__, "out", "levels_spectra"))
    K = Chart(load_chart())
    dt = T / nstep
    nd = nstep ÷ dec
    dtd = T / nd
    mkpath(out)
    for eps in levels
        t0 = time()
        g = numpy_rng(seed_of(eps))
        TH = [numpy_uniform(g, 0.0, 2π, 3819) for r in 1:roads]
        rec = String[]
        Yf = Vector{Matrix{Float64}}(undef, roads)
        hdec = Vector{Vector{Float64}}(undef, roads)
        hddec = similar(hdec)
        PS = Dict{String, Vector{Float64}}()
        om = Float64[]
        for r in 1:roads
            H, Hd = f32road(TH[r], eps, nstep)
            Yf[r], _ = run_row(K, 0, 0, H, Hd, nstep, dt, dec)
            hdec[r] = H[1:(2dec):(2nstep + 1)]
            hddec[r] = Hd[1:(2dec):(2nstep + 1)]   # letters_on_dec: t = 0, dec dt, ..., T (wrap)
        end
        function acc(nm, y)
            o, S = periodogram(y, dtd)
            om = o
            PS[nm] = get(PS, nm, zeros(length(S))) .+ S ./ roads
        end
        if eps in psd_levels
            for r in 1:roads
                acc("full", Yf[r][:, 2])
            end
        end
        for (nm, kind, fl) in ROWS_P1
            for r in 1:roads
                H, Hd = f32road(TH[r], eps, nstep)
                Y, rc = run_row(K, kind, fl, H, Hd, nstep, dt, dec)
                F = Yf[r]
                ft = tyre_load(K, Y[:, 2], Y[:, 4], hdec[r], hddec[r])
                ftf = tyre_load(K, F[:, 2], F[:, 4], hdec[r], hddec[r])
                ab = body_acc(K, Y[:, 1], Y[:, 2], Y[:, 3], Y[:, 4])
                abf = body_acc(K, F[:, 1], F[:, 2], F[:, 3], F[:, 4])
                push!(rec,
                    @sprintf("%s,%s,%d,%.6e,%.6e,%.6e,%.6e,%d",
                        fmtg(eps), nm, r - 1, relrms(Y[:, 2], F[:, 2]),
                        relrms(Y[:, 1], F[:, 1]),
                        relrms(ft, ftf), relrms(ab, abf), rc))
                eps in psd_levels && acc(nm, replace(Y[:, 2], NaN => 0.0))
            end
        end
        open(joinpath(out, "records_eps$(fmtg(eps)).csv"), "w") do io
            println(io, "# port of qc_part1.py (PORTS.md, port 5): seed ",
                seed_of(eps), ", nstep ", nstep, ", roads ", roads)
            println(io, "eps,row,road,rel_xu,rel_xs,rel_tyre,rel_body_acc,diverged_step")
            foreach(l -> println(io, l), rec)
        end
        if eps in psd_levels
            nms = ["full"; first.(ROWS_P1)]
            mb = findall(<=(100), om)
            open(joinpath(out, "psd_eps$(fmtg(eps)).csv"), "w") do io
                println(io, "# mean periodogram of the wheel travel over ", roads,
                    " roads, per rad/s (qc_engine.periodogram), omega <= 100")
                println(io, "omega_rad_s,", join(nms, ","))
                for i in mb
                    println(io, repr(om[i]), ",", join([repr(PS[n][i]) for n in nms], ","))
                end
            end
        end
        @printf("eps %s (seed %d): %.0f s\n", fmtg(eps), seed_of(eps), time() - t0)
    end
    println("wrote ", out)
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:roads, :nstep, :dec) ? parse(Int, v) :
                s in (:levels, :psd_levels) ? parse.(Float64, split(v, ",")) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
