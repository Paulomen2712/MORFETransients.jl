# letters_chart.jl (car): the data of the figure car_letters (Figure 6.3, fig:E-car-letters; Section 6.2 (Car suspension on a rough
# road)): the quarter car's hand-built chart (body pair master, hop pair slave, graph style, order 3; the one build, stored as
# fixtures/chart/chart_coefficients.npz) with the road's letters, by number of letters, against the full car, on the 50 stored roads
# at 16 levels; and the full car's own step floor (2^16 against 2^17 RK4 steps). Port of i1_car.py with its kernel qcl_kern.c:
# the kernel's kinds 0, 2 and 3 are written here line for line (same formulas, same order of operations, same RK4 stages).
#
#   kind 2  the chart with the road projected on the master (eq. 13 of the car's reference), state z
#   kind 3  the chart rows (z, c1, c2) with the switches FA 1, FB 2, FC 4, FD 8, FE 16, NOH3 64 (the kernel's header comment)
#   rows of the figure: load projected (2, 0); words, one letter (3, 1|4|64); two letters (3, 1|2|4|8|64); three letters (3, 31)
#
#   main(; set = "i1", roads = 50, levels = LEVELS1, nstep = 2^16, dec = 4, out = joinpath(@__DIR__, "out", "letters_chart"))
#     writes i1_errors.csv (every road), i1_medians.csv, i1_floor.csv, i1_slopes.csv in i1_car.py's format; set = "r4a":
#     r4a_errors.csv, r4a_medians.csv, r4a_slopes.csv (the rows 31 and 31|128 of qcr_kern.c); set = "i3":
#     i3_errors.csv, i3_medians.csv, i3_slopes.csv (the four rows at master order 3, 5, 7, qco_kern.c's tables).
#
# From Git Bash: julia --project="$EX" letters_chart.jl
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using Printf, SHA, Statistics
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
# (the full car is the kernel's kind 0 below, not full_model.jl's car: see rhs_real)

const LEVELS1 = [0.0625, 0.125, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0,
    5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0]
const ROWS1 = [("load projected", 2, 0), ("words, one letter", 3, 1 | 4 | 64),
    ("words, two letters", 3, 1 | 2 | 4 | 8 | 64),
    ("words, three letters", 3, 31)]
const ORDER = ["par", "lam", "Phi", "Psi", "lb", "lh", "phib",
    "phih", "psib", "psih", "Wj", "Rj", "Sj"]

# ---- the chart: numpy's .npz (a zip of .npy files, stored without compression), read with the standard library
function read_npz(f)
    b = read(f)
    out = Dict{String, Tuple{String, Vector{UInt8}}}()
    i = 1
    while i + 30 <= length(b) && reinterpret(UInt32, b[i:(i + 3)])[1] == 0x04034b50
        method = reinterpret(UInt16, b[(i + 8):(i + 9)])[1]
        method == 0 || error("compressed entry in $f")
        csize = Int(reinterpret(UInt32, b[(i + 18):(i + 21)])[1])
        nl = Int(reinterpret(UInt16, b[(i + 26):(i + 27)])[1])
        xl = Int(reinterpret(UInt16, b[(i + 28):(i + 29)])[1])
        name = String(b[(i + 30):(i + 29 + nl)])
        if csize == 0xffffffff                # ZIP64: the sizes are in the extra field (id 1: uncompressed, then compressed size)
            x = b[(i + 30 + nl):(i + 29 + nl + xl)]
            j = 1
            while j + 3 <= length(x)
                id = reinterpret(UInt16, x[j:(j + 1)])[1]
                sz = Int(reinterpret(UInt16, x[(j + 2):(j + 3)])[1])
                id == 1 &&
                    (csize = Int(reinterpret(UInt64, x[(j + 12):(j + 19)])[1]); break)
                j += 4 + sz
            end
        end
        d = b[(i + 30 + nl + xl):(i + 29 + nl + xl + csize)]
        i += 30 + nl + xl + csize
        d[1:6] == UInt8[0x93, 'N', 'U', 'M', 'P', 'Y'] || error("not npy: $name")
        hl = Int(reinterpret(UInt16, d[9:10])[1])
        hdr = String(d[11:(10 + hl)])
        occursin("'fortran_order': False", hdr) || error("fortran order: $name")
        descr = match(r"'descr': '([^']+)'", hdr)[1]
        out[replace(name, ".npy" => "")] = (descr, d[(11 + hl):end])
    end
    return out
end

function load_chart(f = thesis_data("car", "fixtures", "chart", "chart_coefficients.npz"))
    z = read_npz(f)
    ctx = SHA.SHA256_CTX()
    for k in ORDER                        # qc_chart.chart_hash: sha256 over name and little-endian bytes, in ORDER
        SHA.update!(ctx, Vector{UInt8}(k))
        SHA.update!(ctx, z[k][2])
    end
    hx = bytes2hex(SHA.digest!(ctx))
    stored = split(read(joinpath(dirname(f), "chart_hash.txt"), String))[1]
    hx == stored || error("chart hash $hx differs from the one build $stored")
    C(k) = (z[k][1] == "<c16" || error("$k not complex");
        collect(reinterpret(ComplexF64, z[k][2])))
    par = collect(reinterpret(Float64, z["par"][2]))
    return (; par, lb = C("lb")[1], lh = C("lh")[1], phib = C("phib"),
        phih = C("phih"), psib = C("psib"), psih = C("psih"),
        Wj = C("Wj"), Rj = C("Rj"), hash = hx)
end

# ---- the kernel (qcl_kern.c), kinds 2 and 3
struct Chart
    ms::Float64
    mu::Float64
    cs::Float64
    cu::Float64
    ks::Float64
    ku::Float64
    k1::Float64
    k2::Float64
    lb::ComplexF64
    lh::ComplexF64
    phib::NTuple{4, ComplexF64}
    phih::NTuple{4, ComplexF64}
    psib::NTuple{4, ComplexF64}
    psih::NTuple{4, ComplexF64}
    Wj::NTuple{4, ComplexF64}
    Rj::NTuple{4, ComplexF64}
    TN::Int
    Ta::Vector{Int}
    Tb::Vector{Int}
    Tw::Vector{ComplexF64}
    TR::Vector{ComplexF64}   # qco_kern.c's table (TN = 0: none)
end
function Chart(c)
    Chart(c.par..., c.lb, c.lh, Tuple(c.phib), Tuple(c.phih),
        Tuple(c.psib), Tuple(c.psih), Tuple(c.Wj), Tuple(c.Rj),
        0, Int[], Int[], ComplexF64[], ComplexF64[])
end
# qco_set_table: W(z) = sum w_k z^a_k zbar^b_k and R(z) = lb z + sum R_k z^a_k zbar^b_k from car_chart_p<p>.npz (exps, w, R)
function with_table(K::Chart, p)
    z = read_npz(thesis_data("car", "fixtures", "chart", "car_chart_p$p.npz"))
    z["exps"][1] == "<i8" || error("exps not int64")
    ex = reshape(collect(reinterpret(Int64, z["exps"][2])), 2, :)   # C order (n, 2)
    w = collect(reinterpret(ComplexF64, z["w"][2]))
    R = collect(reinterpret(ComplexF64, z["R"][2]))
    return Chart((getfield(K, f) for f in fieldnames(Chart)[1:16])...,
        size(ex, 2), ex[1, :], ex[2, :], w, R)
end
@inline pw(x, n) = (r = complex(1.0, 0.0); for _ in 1:n
        r *= x
    end; r)

@inline function Wf(K, z)
    b = conj(z)
    K.TN == 0 && return K.Wj[1]*z*z*z + K.Wj[2]*z*z*b + K.Wj[3]*z*b*b + K.Wj[4]*b*b*b
    s = 0.0im
    for k in 1:K.TN
        s += K.Tw[k]*pw(z, K.Ta[k])*pw(b, K.Tb[k])
    end
    return s
end
@inline function Rf(K, z)
    b = conj(z)
    K.TN == 0 &&
        return K.lb*z + K.Rj[1]*z*z*z + K.Rj[2]*z*z*b + K.Rj[3]*z*b*b + K.Rj[4]*b*b*b
    s = K.lb*z
    for k in 1:K.TN
        s += K.TR[k]*pw(z, K.Ta[k])*pw(b, K.Tb[k])
    end
    return s
end
@inline function DWf(K, z, dz)
    b = conj(z)
    if K.TN == 0
        Wz = 3.0*K.Wj[1]*z*z + 2.0*K.Wj[2]*z*b + K.Wj[3]*b*b
        Wb = K.Wj[2]*z*z + 2.0*K.Wj[3]*z*b + 3.0*K.Wj[4]*b*b
        return Wz*dz + Wb*conj(dz)
    end
    Wz = 0.0im
    Wb = 0.0im
    for k in 1:K.TN
        K.Ta[k] > 0 && (Wz += K.Ta[k]*K.Tw[k]*pw(z, K.Ta[k] - 1)*pw(b, K.Tb[k]))
        K.Tb[k] > 0 && (Wb += K.Tb[k]*K.Tw[k]*pw(z, K.Ta[k])*pw(b, K.Tb[k] - 1))
    end
    return Wz*dz + Wb*conj(dz)
end
@inline gfull(K, xu, h, hd) = K.ku*h + K.cu*hd + 3*K.k2*xu*xu*h - 3*K.k2*xu*h*h + K.k2*h*h*h
@inline g0(K, h, hd) = K.ku*h + K.cu*hd + K.k2*h*h*h
@inline x0f(K, z) = (w = Wf(K, z); ntuple(i -> 2*real(K.phib[i]*z + K.phih[i]*w), 4))
@inline dxf(K, c) = ntuple(i -> 2*real(K.phih[i]*c), 4)
@inline function DN(K, X, d)
    r = X[1] - X[2]
    dr = d[1] - d[2]
    return (-3*K.k1*r*r*dr/K.ms, (3*K.k1*r*r*dr - 3*K.k2*X[2]*X[2]*d[2])/K.mu)
end
@inline function D2N(K, X, d)
    r = X[1] - X[2]
    dr = d[1] - d[2]
    return (-3*K.k1*r*dr*dr/K.ms, (3*K.k1*r*dr*dr - 3*K.k2*X[2]*d[2]*d[2])/K.mu)
end
@inline Pm(K, c3, c4) = K.psib[3]*c3 + K.psib[4]*c4
@inline Ps(K, c3, c4) = K.psih[3]*c3 + K.psih[4]*c4

@inline function rhs_chart(K, kind, fl, S, h, hd)
    z = S[1]
    X = x0f(K, z)
    dzm = K.psib[4]*gfull(K, X[2], h, hd)/K.mu
    kind == 2 && return (Rf(K, z) + dzm, 0.0im, 0.0im)
    c1 = S[2]
    c2 = S[3]
    d1 = dxf(K, c1)
    G1 = (fl & 64) != 0 ? K.ku*h + K.cu*hd : g0(K, h, hd)
    (fl & 1) != 0 && (G1 += 3*K.k2*X[2]*X[2]*h)
    (fl & 2) != 0 && (G1 += -3*K.k2*X[2]*h*h)
    dz1 = dzm
    dc1 = K.lh*c1 + K.psih[4]*G1/K.mu
    if (fl & 4) != 0
        a3, a4 = DN(K, X, d1)
        dz1 += Pm(K, a3, a4)
        dc1 += Ps(K, a3, a4)
        dc1 -= DWf(K, z, dz1)
    end
    dz2 = 0.0im
    dc2 = 0.0im
    if (fl & 24) != 0
        d2 = dxf(K, c2)
        G2 = 0.0
        dc2 = K.lh*c2
        if (fl & 4) != 0
            b3, b4 = DN(K, X, d2)
            dz2 += Pm(K, b3, b4)
            dc2 += Ps(K, b3, b4)
        end
        if (fl & 8) != 0
            q3, q4 = D2N(K, X, d1)
            dz2 += Pm(K, q3, q4)
            dc2 += Ps(K, q3, q4)
            G2 += 6*K.k2*X[2]*h*d1[2]
        end
        (fl & 16) != 0 && (G2 += -3*K.k2*h*h*d1[2])
        if (fl & 128) != 0                  # qcr_kern.c: the slave's own cubic and the road's 3 k2 d_u^2 h
            dr = d1[1] - d1[2]
            c3 = -K.k1*dr*dr*dr/K.ms
            c4 = (K.k1*dr*dr*dr - K.k2*d1[2]*d1[2]*d1[2])/K.mu
            if (fl & 512) == 0
                dz2 += Pm(K, c3, c4)
                dc2 += Ps(K, c3, c4)
            end
            (fl & 256) == 0 && (G2 += 3*K.k2*d1[2]*d1[2]*h)
        end
        dz2 += K.psib[4]*G2/K.mu
        dc2 += K.psih[4]*G2/K.mu
        (fl & 4) != 0 && (dc2 -= DWf(K, z, dz2))
    end
    return (Rf(K, z) + dz1 + dz2, dc1, dc2)
end

@inline function recon(K, kind, S)
    X = x0f(K, S[1])
    kind == 2 && return X
    d = dxf(K, S[2] + S[3])
    return ntuple(i -> X[i] + d[i], 4)
end

# kind 0, the full car, as the kernel writes it (rhs_real; full_model.jl's car groups the tyre force's products differently,
# which moves the step floor, a difference of two nearly equal runs, in its seventh digit at the highest levels)
@inline function rhs_real(K, S, h, hd)
    xs, xu, vs, vu = S
    r = xs - xu
    rd = vs - vu
    G = gfull(K, xu, h, hd)
    return (vs, vu, (-K.ks*r - K.cs*rd - K.k1*r*r*r)/K.ms,
        (K.ks*r + K.cs*rd + K.k1*r*r*r - K.ku*xu - K.cu*vu - K.k2*xu*xu*xu + G)/K.mu)
end
function run_full(K, H, Hd, nstep, dt, dec)
    xu = zeros(nstep ÷ dec + 1)
    S = (0.0, 0.0, 0.0, 0.0)
    for n in 0:(nstep - 1)
        i = 2n + 1
        k1 = rhs_real(K, S, H[i], Hd[i])
        k2 = rhs_real(K, S .+ 0.5*dt .* k1, H[i + 1], Hd[i + 1])
        k3 = rhs_real(K, S .+ 0.5*dt .* k2, H[i + 1], Hd[i + 1])
        k4 = rhs_real(K, S .+ dt .* k3, H[i + 2], Hd[i + 2])
        S = S .+ dt/6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
        (n + 1) % dec == 0 && (xu[(n + 1) ÷ dec + 1] = S[2])
    end
    return xu
end

# the RK4 stages of qc_run: T[i] = S[i] + (c dt) k[i] and S[i] += dt/6 (k1 + 2 k2 + 2 k3 + k4) on the first ns slots
@inline stage(S, a, k, ns) = (
    S[1] + a*k[1], ns > 1 ? S[2] + a*k[2] : S[2], ns > 1 ? S[3] + a*k[3] : S[3])
@inline rk4_one(s, dt, a, b, c, d) = s + dt/6*(a + 2.0*b + 2.0*c + d)
@inline rk4_update(S, dt, k1, k2, k3, k4, ns) = (
    rk4_one(S[1], dt, k1[1], k2[1], k3[1], k4[1]),
    ns > 1 ? rk4_one(S[2], dt, k1[2], k2[2], k3[2], k4[2]) : S[2], ns > 1 ?
                                                                   rk4_one(
        S[3], dt, k1[3], k2[3], k3[3], k4[3]) : S[3])

# qc_run for kinds 2 and 3, no jumps: returns the wheel travel x_u every dec steps (NaN after a divergence) and rc
function run_chart(K, kind, fl, H, Hd, nstep, dt, dec)
    nd = nstep ÷ dec
    xu = zeros(nd + 1)
    ns = kind == 2 ? 1 : 3
    S = (0.0im, 0.0im, 0.0im)
    xu[1] = recon(K, kind, S)[2]
    for n in 0:(nstep - 1)
        i = 2n + 1                                    # hA = H[2n], hM = H[2n+1], hB = H[2n+2] (0-based, periodic)
        k1 = rhs_chart(K, kind, fl, S, H[i], Hd[i])
        T1 = stage(S, 0.5*dt, k1, ns)
        k2 = rhs_chart(K, kind, fl, T1, H[i + 1], Hd[i + 1])
        T2 = stage(S, 0.5*dt, k2, ns)
        k3 = rhs_chart(K, kind, fl, T2, H[i + 1], Hd[i + 1])
        T3 = stage(S, dt, k3, ns)
        k4 = rhs_chart(K, kind, fl, T3, H[i + 2], Hd[i + 2])
        S = rk4_update(S, dt, k1, k2, k3, k4, ns)
        X = recon(K, kind, S)
        if !(abs(X[1]) < 1e3 && abs(X[2]) < 1e3 && abs(X[3]) < 1e5 && abs(X[4]) < 1e5)
            xu[(cld(n + 1, dec) + 1):end] .= NaN
            return xu, 1 + n
        end
        (n + 1) % dec == 0 && (xu[(n + 1) ÷ dec + 1] = X[2])
    end
    return xu, 0
end

relrms(y, yref) = sqrt(sum((y .- yref) .^ 2) / sum(yref .^ 2))
function f32road(th, eps, nstep)
    ((H, Hd) = road(th, eps, nstep); (Float64.(Float32.(H)), Float64.(Float32.(Hd))))
end
pct(v, p) = quantile(v, p / 100)                       # numpy's percentile, linear rule
fmtg(x) = (s = @sprintf("%g", x); s)

# set = "r4a": the three-letter row (31) and the row with the two degree-three terms (31|128) on i1's roads,
# the floor and the gate column read from the i1 files (fixtures/ports/i1_car/), as r4a_car_terms.py read them.
const ROWS_R4A = [("words, three letters", 3, 31),
    ("words, three letters + the two degree-three terms", 3, 31 | 128)]
function main_r4a(; roads, levels, nstep, dec, out)
    K = Chart(load_chart())
    TH = road_phases()
    dt = T / nstep
    mkpath(out)
    I1 = thesis_data("car", "fixtures", "ports", "i1_car")
    stored = Dict{Tuple{Float64, Int}, Float64}()
    for l in readlines(joinpath(I1, "i1_errors.csv"))
        (startswith(l, "#") || startswith(l, "level")) && continue
        q = split(l, ",")
        join(q[2:(end - 3)], ",") == "words, three letters" &&
            (stored[(parse(Float64, q[1]), parse(Int, q[end - 2]))] = parse(Float64, q[end - 1]))
    end
    floor_ = Dict(parse(Float64, split(l, ",")[1]) => parse(Float64, split(l, ",")[2])
    for l in readlines(joinpath(I1, "i1_floor.csv")) if isdigit(l[1]))
    ef = open(joinpath(out, "r4a_errors.csv"), "w")
    println(ef,
        "# R4a: relative rms of x_u against the full car (2^16), i1_car's 50 roads; gate column: |three letters / stored - 1|\nlevel,model,road,rel_xu,diverged,gate")
    med = Dict{Any, Any}()
    for eps in levels
        t0 = time()
        E = fill(NaN, roads, 2)
        DV = zeros(Int, roads, 2)
        for r in 1:roads
            H, Hd = f32road(TH[:, r], eps, nstep)
            yf = run_full(K, H, Hd, nstep, dt, dec)
            for (j, (nm, kind, fl)) in enumerate(ROWS_R4A)
                y, rc = run_chart(K, kind, fl, H, Hd, nstep, dt, dec)
                DV[r, j] = rc
                E[r, j] = rc != 0 ? NaN : relrms(y, yf)
            end
        end
        for (j, (nm, kind, fl)) in enumerate(ROWS_R4A)
            for r in 1:roads
                s = stored[(eps, r - 1)]
                g = fl == 31 && isfinite(E[r, j]) && s > 0 ? abs(E[r, j] / s - 1) : 0.0
                @printf(ef,
                    "%s,%s,%d,%.6e,%d,%.2e\n", fmtg(eps), nm, r - 1, E[r, j], DV[r, j], g)
            end
            ok = filter(!isnan, E[:, j])
            med[(eps, nm)] = (median(ok), pct(ok, 10), pct(ok, 90), count(>(0), DV[:, j]))
        end
        flush(ef)
        @printf("eps %s: %s  (%.0f s)\n",
            fmtg(eps), join(
                [@sprintf("%s %.3e", nm, med[(eps, nm)][1])
                 for (nm, _, _) in ROWS_R4A], "; "), time() - t0)
    end
    close(ef)
    open(joinpath(out, "r4a_medians.csv"), "w") do io
        println(io,
            "# R4a: median, 10th, 90th percentile over i1_car's 50 roads; diverged roads excluded and counted\nlevel,model,median,p10,p90,diverged")
        for eps in levels, (nm, _, _) in ROWS_R4A

            m = med[(eps, nm)]
            @printf(io, "%s,%s,%.6e,%.6e,%.6e,%d\n", fmtg(eps), nm, m[1], m[2], m[3], m[4])
        end
    end
    open(joinpath(out, "r4a_slopes.csv"), "w") do io
        println(io,
            "# slope of log10(median) against log10(level) over the levels with median > 10 x the full car's half-step difference and < 0.1 (i1's rule)\nmodel,slope,levels_used,n")
        for (nm, _, _) in ROWS_R4A
            use = [eps
                   for eps in levels
                   if med[(eps, nm)][1] > 10 * floor_[eps] && med[(eps, nm)][1] < 0.1]
            x = log10.(use)
            y = log10.([med[(eps, nm)][1] for eps in use])
            xm = mean(x)
            k = length(use) >= 2 ? sum((x .- xm) .* (y .- mean(y))) / sum((x .- xm) .^ 2) :
                NaN
            @printf(io, "\"%s\",%.3f,%s,%d\n", nm, k, join(fmtg.(use), " "), length(use))
        end
    end
    println("wrote ", out)
end

# set = "i3": the four rows of i1 at master order p = 3, 5, 7 (tables of fixtures/chart/car_chart_p<p>.npz),
# the floor read from i1_floor.csv (fixtures/ports/i1_car/), as i3_car.py read it.
function main_i3(; roads, levels, nstep, dec, out)
    K0 = Chart(load_chart())
    KP = Dict(p => with_table(K0, p) for p in (3, 5, 7))
    TH = road_phases()
    dt = T / nstep
    mkpath(out)
    floor_ = Dict(parse(Float64, split(l, ",")[1]) => parse(Float64, split(l, ",")[2])
    for l in readlines(thesis_data("car", "fixtures", "ports", "i1_car", "i1_floor.csv"))
    if isdigit(l[1]))
    ef = open(joinpath(out, "i3_errors.csv"), "w")
    println(ef,
        "# relative rms error of x_u against the full car, every road (same 50 roads at every level), per master order p\nlevel,p,model,road,rel_xu,diverged")
    med = Dict{Tuple{Float64, Int, String}, Tuple{Float64, Int}}()
    for eps in levels
        t0 = time()
        H = Vector{Vector{Float64}}(undef, roads)
        Hd = similar(H)
        Yf = similar(H)
        for r in 1:roads
            H[r], Hd[r] = f32road(TH[:, r], eps, nstep)
            Yf[r] = run_full(K0, H[r], Hd[r], nstep, dt, dec)
        end
        for p in (3, 5, 7), (nm, kind, fl) in ROWS1

            e = zeros(roads)
            dv = zeros(Int, roads)
            for r in 1:roads
                y, rc = run_chart(KP[p], kind, fl, H[r], Hd[r], nstep, dt, dec)
                dv[r] = rc
                e[r] = rc != 0 ? NaN : relrms(y, Yf[r])
                @printf(ef, "%s,%d,\"%s\",%d,%.6e,%d\n", fmtg(eps), p, nm, r - 1, e[r], rc)
            end
            ok = filter(!isnan, e)
            med[(eps, p, nm)] = (isempty(ok) ? NaN : median(ok), count(>(0), dv))
        end
        flush(ef)
        @printf("eps %s: %.0f s\n", fmtg(eps), time() - t0)
    end
    close(ef)
    open(joinpath(out, "i3_medians.csv"), "w") do io
        println(io, "level,p,model,median,diverged,floor")
        for k in sort(collect(keys(med)))
            m, d = med[k]
            @printf(io, "%s,%d,\"%s\",%.6e,%d,%.6e\n", fmtg(k[1]), k[2], k[3], m, d,
                get(floor_, k[1], NaN))
        end
    end
    open(joinpath(out, "i3_slopes.csv"), "w") do io
        println(io, "p,model,slope,levels_used")
        for p in (3, 5, 7), (nm, _, _) in ROWS1

            u = [(e, med[(e, p, nm)][1])
                 for e in levels if 10 * floor_[e] < med[(e, p, nm)][1] < 0.1]
            if length(u) >= 2
                x = log.(first.(u))
                y = log.(last.(u))
                xm = mean(x)
                s = sum((x .- xm) .* (y .- mean(y))) / sum((x .- xm) .^ 2)
            else
                s = NaN
            end
            @printf(io, "%d,\"%s\",%.4f,%s\n", p, nm, s, join(fmtg.(first.(u)), " "))
        end
    end
    println("wrote ", out)
end

function main(; set = "i1", roads = 50, levels = LEVELS1, nstep = 2^16,
        dec = 4, out = joinpath(@__DIR__, "out", "letters_chart"))
    set == "i3" && return main_i3(; roads, levels, nstep, dec,
        out = replace(out, "letters_chart" => "letters_chart_i3"))
    set == "r4a" && return main_r4a(; roads, levels, nstep, dec,
        out = replace(out, "letters_chart" => "letters_chart_r4a"))
    K = Chart(load_chart())
    TH = road_phases()
    dt = T / nstep
    mkpath(out)
    println("chart hash ", load_chart().hash, "; roads ", roads, ", nstep ", nstep)
    ef = open(joinpath(out, "i1_errors.csv"), "w")
    println(ef,
        "# relative rms error of the wheel travel x_u against the full car, every road (same 50 roads at every level)\nlevel,model,road,rel_xu,diverged")
    ff = open(joinpath(out, "i1_floor.csv"), "w")
    println(ff,
        "# full car's own step error: relative rms difference of x_u between 2^16 and 2^17 RK4 steps, same roads\nlevel,median,p10,p90")
    med = Dict{Any, Any}()
    for eps in levels
        t0 = time()
        fe = zeros(roads)
        E = fill(NaN, roads, length(ROWS1))
        DV = zeros(Int, roads, length(ROWS1))
        for r in 1:roads                                # each road synthesised once per level (2^16 and 2^17 grids)
            H, Hd = f32road(TH[:, r], eps, nstep)
            H2, Hd2 = f32road(TH[:, r], eps, 2nstep)
            yf = run_full(K, H, Hd, nstep, dt, dec)
            fe[r] = relrms(run_full(K, H2, Hd2, 2nstep, dt / 2, 2dec), yf)
            for (j, (nm, kind, fl)) in enumerate(ROWS1)
                y, rc = run_chart(K, kind, fl, H, Hd, nstep, dt, dec)
                DV[r, j] = rc
                E[r, j] = rc != 0 ? NaN : relrms(y, yf)
            end
        end
        @printf(ff, "%s,%.6e,%.6e,%.6e\n", fmtg(eps), median(fe), pct(fe, 10), pct(fe, 90))
        flush(ff)
        med[(eps, "floor")] = median(fe)
        for (j, (nm, kind, fl)) in enumerate(ROWS1)
            for r in 1:roads
                @printf(ef, "%s,%s,%d,%.6e,%d\n", fmtg(eps), nm, r - 1, E[r, j], DV[r, j])
            end
            ok = filter(!isnan, E[:, j])
            med[(eps, nm)] = (median(ok), pct(ok, 10), pct(ok, 90), count(>(0), DV[:, j]))
        end
        flush(ef)
        @printf("eps %s: floor %.2e; %s  (%.0f s)\n", fmtg(eps),
            med[(eps, "floor")],
            join([@sprintf("%s %.3e", nm, med[(eps, nm)][1]) for (nm, _, _) in ROWS1], "; "),
            time() - t0)
    end
    close(ef)
    close(ff)
    open(joinpath(out, "i1_medians.csv"), "w") do io
        println(io,
            "# median, 10th and 90th percentile of the wheel travel's relative rms error over the 50 roads; diverged roads excluded and counted\nlevel,model,median,p10,p90,diverged")
        for eps in levels, (nm, _, _) in ROWS1

            m = med[(eps, nm)]
            @printf(io, "%s,%s,%.6e,%.6e,%.6e,%d\n", fmtg(eps), nm, m[1], m[2], m[3], m[4])
        end
    end
    open(joinpath(out, "i1_slopes.csv"), "w") do io
        println(io,
            "# slope of log10(median error) against log10(level) over the levels with median > 10 x the full car's step floor and < 0.1 (DECLARE.md)\nmodel,slope,levels_used,n")
        for (nm, _, _) in ROWS1
            use = [eps
                   for eps in levels
                   if med[(eps, nm)][1] > 10 * med[(eps, "floor")] &&
                med[(eps, nm)][1] < 0.1]
            if length(use) >= 3
                x = log10.(use)
                y = log10.([med[(eps, nm)][1] for eps in use])
                xm = mean(x)
                s = @sprintf("%.3f", sum((x .- xm) .* (y .- mean(y))) / sum((x .- xm) .^ 2))
            else
                s = "no slope"
            end
            println(io, nm, ",", s, ",\"", join(fmtg.(use), " "), "\",", length(use))
        end
    end
    println("wrote ", out)
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s in (:roads, :nstep, :dec) ? parse(Int, v) :
                s == :levels ? parse.(Float64, split(v, ",")) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
