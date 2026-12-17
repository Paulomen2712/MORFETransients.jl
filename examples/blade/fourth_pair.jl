# fourth_pair.jl (blade): why a fourth master pair raises the error (Section 6.4.2, Choice of masters).
# The stored words models of the master curve with three pairs (FE 1 3 2) and four pairs (FE 1 3 2 5), two letters, p = q = 3
# (fixtures/investigations/pm_2026-11-22/runs/mc_master_curves/blade_m1-3-2_60a2b4e.jls, blade_m1-3-2-5_60a2b4e.jls), loaded, not
# rebuilt, stepped by the package's integrate_product (unpruned) on the one-period pulse at full load:
#   1  the stored errors reproduced (mc_blade.csv: 1.68254e-3, 1.61537e-2), and the histories of the tip, z1 and z5;
#   2  bookkeeping: master eigenvalues, load shares, kernel modes, the shared masters' rows, the z1²z̄1 coefficient of ż1;
#   3  the linear limit: load × 1e-5 against the stored linear full-model run (day_2026-12-02/BLADE/fom/pulse_P0_0p074478_npt400);
#   4  the step: T1/400, T1/800, T1/1600 (the error on the T1/400 grid);
#   5  the ring-down frequency (zero crossings after 2 T1, linear fit) of the tip and of Re z1, and the error per period;
#   5b the z1²z̄1 coefficient of ż1 in both models and the four-pair model's mode-5 exchange (z5, z̄5 eliminated at quadratic order);
#   5c ablation of the four-pair model (a diagnosis, not a method): cubic terms of ż5 removed; cubic monomials holding z5 removed;
#   5d the ring-down amplitude (largest |tip| after 2 T1) against the full model's.
# There is no check 6 (an amplitude sweep): check 5 explains the rise.
#
#   main(; out = joinpath(@__DIR__, "out", "fourth_pair"))   writes b4's files (check1_reproduce.csv ... check5d_ringdown_amp.csv,
#                                                            histories_full.csv) into <out>
#
# From Git Bash: julia --project="$EX" fourth_pair.jl
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
using MORFETransients, Serialization, LinearAlgebra, Printf, SparseArrays
using MORFETransients.OnlineIntegration: integrate_product, growing_factors
const INV4 = normpath(thesis_data("blade", "fixtures", "investigations"))
const MC = joinpath(INV4, "pm_2026-11-22", "runs", "mc_master_curves")
const BR = joinpath(INV4, "afternoon_2026-11-13", "blade_rom", "data")
const FOMLIN = joinpath(INV4, "day_2026-12-02", "BLADE", "fom", "pulse_P0_0p074478_npt400")
say(a...) = (println(Libc.strftime("%H:%M:%S", time()), " ", a...); flush(stdout))
function readcol(f, name)
    (L = readlines(f); hd = split(L[1], ","); k = findfirst(==(name), hd);
        [parse(Float64, split(l, ",")[k]) for l in L[2:end]])
end
const T1 = 0.08656143989425645;
const ω1 = 2π / T1
pulse(P0) = t -> (0 <= t <= T1) ? P0 * 0.5 * (1 - cos(2π * t / T1)) : 0.0
function relE(a, b)
    (m = min(length(a), length(b));
        all(isfinite, a[1:m]) ? norm(a[1:m] .- b[1:m]) / norm(b[1:m]) : Inf)
end
function freq(y; t0 = 2.0)
    tl = (0:(length(y) - 1)) ./ 400
    s = findall(tl .>= t0)
    t = tl[s]
    v = y[s]
    z = [i for i in 1:(length(v) - 1) if v[i] < 0 && v[i + 1] >= 0]
    isempty(z) && return NaN
    tz = [t[i] + (t[i + 1] - t[i]) * (-v[i]) / (v[i + 1] - v[i]) for i in z]
    A = hcat(ones(length(tz)), 0:(length(tz) - 1))
    c = A \ tz
    return 1 / c[2]
end
zrow(c, γ) = findfirst(r -> c.exponents[r, :] == γ, axes(c.exponents, 1))
function coef(c, v, γ)
    (i = zrow(c, γ); i === nothing ? 0.0im : c.rows[1, length(c.lm) * (i - 1) + v])
end
ev(d, ps...) = (g = zeros(Int, d); for p in ps
        g[p] += 1
    end; g)
function ablate(c, pred)
    cc = deepcopy(c)
    A = cc.rows
    dd = length(cc.lm)
    for col in axes(A, 2)
        i = (col - 1) ÷ dd + 1
        v = (col - 1) % dd + 1
        pred(cc.exponents[i, :], v) || continue
        for q in nzrange(A, col)
            nonzeros(A)[q] = 0
        end
    end
    cc
end

function main(; out = joinpath(@__DIR__, "out", "fourth_pair"))
    BLAS.set_num_threads(1)
    OUT = mkpath(out)
    yf = readcol(joinpath(BR, "pulse/pulse_P0_7447p8_npt400", "obs.csv"), "tip_disp_m")
    n = length(yf) - 1
    h = T1 / 400
    X(s, r = 1) = (
        p = pulse(7447.8 * s); [p((j - 1) * (h / r) / 2) for j in 1:(2r * n + 1)])
    stored = Dict(3 => 0.0016825416902113961, 4 => 0.01615373327246775)    # mc_blade.csv, unpruned, pulse T1 full load
    files = Dict(3 => "blade_m1-3-2_60a2b4e.jls", 4 => "blade_m1-3-2-5_60a2b4e.jls")
    P = Dict(m => deserialize(joinpath(MC, files[m])) for m in (3, 4))
    tip(c, s, r = 1) = (
        o = integrate_product(c, h / r, X(s, r)); (o.obs[1, 1:r:end], o.Z[:, 1:r:end]))
    # ---- check 1: reproduce
    R = Dict{Int, Any}()
    open(joinpath(OUT, "check1_reproduce.csv"), "w") do io
        println(io, "masters,E_stored,E_now,rel_diff")
        for m in (3, 4)
            o = integrate_product(P[m], h, X(1.0))
            R[m] = o
            e = relE(o.obs[1, :], yf)
            println(io, "$m,$(stored[m]),$e,$(abs(e - stored[m]) / stored[m])")
            flush(io)
            say(@sprintf("check 1: %d pairs E = %.6g (stored %.6g, rel diff %.2e), blowup %s",
                m, e, stored[m], abs(e - stored[m]) / stored[m], string(o.blowup)))
        end
    end
    open(joinpath(OUT, "histories_full.csv"), "w") do io
        println(io,
            "step,t_over_T1,tip_full,tip_m3,tip_m4,re_z1_m3,im_z1_m3,re_z1_m4,im_z1_m4,re_z5_m4,im_z5_m4")
        a, b = R[3].Z, R[4].Z
        for j in 1:(n + 1)
            println(io, j - 1, ",", (j - 1) / 400, ",", yf[j], ",", R[3].obs[1, j],
                ",", R[4].obs[1, j], ",", real(a[1, j]), ",", imag(a[1, j]), ",",
                real(b[1, j]), ",", imag(b[1, j]), ",", real(b[4, j]), ",", imag(b[4, j]))
        end
    end
    # ---- check 2: bookkeeping
    open(joinpath(OUT, "check2_bookkeeping.txt"), "w") do io
        pr(a...) = (println(io, a...); println(a...); flush(io))
        for m in (3, 4)
            c = P[m]
            pr("== $m master pairs: d = $(length(c.lm)), p = $(c.p), letters = $(length(c.drive)), atoms = $(length(c.rates)), monomials = $(length(c.mono_parent)), master monomials = $(size(c.exponents, 1)) × $(size(c.exponents, 2))")
            pr("  truncation: ", c.truncation)
            pr("  master eigenvalues lm / ω1: ",
                join([@sprintf("%.6f%+.6fi", real(x) / ω1, imag(x) / ω1) for x in c.lm], "  "))
            pr("  gM (master load shares, letter 1): ",
                join([@sprintf("%.6e%+.6ei", real(x), imag(x)) for x in c.gM[:, 1]], "  "))
            km = sort(unique(c.atom_mode))
            pr("  atom_mode values: ", km)
            for j in km
                a = findall(
                    i -> c.atom_mode[i] == j && c.atom_letters[i] == 1 &&
                         all(==(0), c.atom_element[i][2:end]),
                    eachindex(c.rates))
                pr("   kernel mode index $j: λ/ω1 = ",
                    isempty(a) ? "—" :
                    join(
                        [@sprintf("%.6f%+.6fi", real(c.rates[i]) / ω1,
                             imag(c.rates[i]) / ω1) for i in a],
                        ", "),
                    "   elements ",
                    [c.atom_element[i] for i in a])
            end
            pr("  growing factors: ", count(growing_factors(c)), " of ", length(c.rates))
            pr("  counts: ", c.counts)
            pr("  exponent degrees present: ", sort(unique(vec(sum(c.exponents; dims = 2)))))
        end
        c3, c4 = P[3], P[4]
        i3 = [1, 2, 3, 4, 5, 6]
        i4 = [1, 2, 3, 5, 6, 7]   # coordinates z1 z3 z2 then conjugates (m4: z5 at 4, z̄5 at 8)
        pr("== normalisation of the shared masters (1 3 2): lm diff ",
            maximum(abs, c3.lm[i3] .- c4.lm[i4]), ", gM diff ",
            maximum(abs, c3.gM[i3, :] .- c4.gM[i4, :]))
        for v in 1:6
            γ3 = zeros(Int, 6)
            γ3[i3[v]] = 1
            γ4 = zeros(Int, 8)
            γ4[i4[v]] = 1
            a = c3.obs[1, c3.p * (zrow(c3, γ3) - 1) + 1]
            b = c4.obs[1, c4.p * (zrow(c4, γ4) - 1) + 1]
            pr("  tip row of coordinate $v: m3 $(a)  m4 $(b)  rel diff $(abs(a - b) / abs(a))")
        end
        γ3 = zeros(Int, 6)
        γ3[1] = 2
        γ3[4] = 1
        γ4 = zeros(Int, 8)
        γ4[1] = 2
        γ4[5] = 1
        a = c3.rows[1, 6 * (zrow(c3, γ3) - 1) + 1]
        b = c4.rows[1, 8 * (zrow(c4, γ4) - 1) + 1]
        pr("  z1² z̄1 coefficient of ż1 (constant atom monomial): m3 $(a)  m4 $(b)  m4/m3 $(b / a)")
    end
    # ---- check 3: the linear limit, load × 1e-5, against the stored linear full-model run (response rescaled by 1e5)
    yl = readcol(joinpath(FOMLIN, "obs.csv"), "tip_disp_m")
    open(joinpath(OUT, "check3_linear.csv"), "w") do io
        println(io, "masters,E_linear_limit,n_steps_compared")
        for m in (3, 4)
            o = integrate_product(P[m], h, X(1e-5))
            e = relE(o.obs[1, :], yl)
            println(io, "$m,$e,$(min(length(yl), n + 1))")
            flush(io)
            say(@sprintf("check 3: %d pairs at load × 1e-5 vs the linear full model: E = %.4g",
                m, e))
        end
    end
    # ---- check 4: step
    open(joinpath(OUT, "check4_step.csv"), "w") do io
        println(io, "masters,step,E")
        for m in (3, 4), r in (1, 2, 4)

            y, _ = tip(P[m], 1.0, r)
            e = relE(y, yf)
            println(io, "$m,T1/$(400r),$e")
            flush(io)
            say(@sprintf("check 4: %d pairs at T1/%d: E = %.6g", m, 400r, e))
        end
    end
    # ---- check 5: ring-down frequency and per-period error
    ff = freq(yf)
    Y = Dict{Int, Any}()
    open(joinpath(OUT, "check5_freq.csv"), "w") do io
        println(io, "model,f_tip_over_f1,f_rez1_over_f1")
        println(io, "full model,$ff,")
        say(@sprintf("check 5: full model f/f1 %.6f", ff))
        for m in (3, 4)
            y, Z = tip(P[m], 1.0)
            Y[m] = y
            f = freq(y)
            fz = freq(real.(Z[1, :]))
            println(io, "$m pairs,$f,$fz")
            flush(io)
            say(@sprintf("check 5: %d pairs f_tip/f1 %.6f  f(Re z1)/f1 %.6f", m, f, fz))
        end
    end
    open(joinpath(OUT, "check5_window.csv"), "w") do io
        println(io, "period,E_m3,E_m4")
        for k in 1:(n ÷ 400)
            r = ((k - 1) * 400 + 1):(k * 400)
            nf = norm(yf[r])
            println(
                io, k, ",", norm(Y[3][r] .- yf[r]) / nf, ",", norm(Y[4][r] .- yf[r]) / nf)
        end
    end
    # ---- 5b: ż1's z1²z̄1 coefficient in both models, and the four-pair model's static equivalent: z5, z̄5 eliminated at
    # quadratic order (z5 ≈ Σ c_γ z^γ / (λ_γ − λ5) over |γ| = 2 in the shared masters), put into ż1's degree-2 terms with z5 or z̄5.
    c3, c4 = P[3], P[4]
    d = 8
    lm = c4.lm
    a3 = coef(c3, 1, ev(6, 1, 1, 4))
    a4 = coef(c4, 1, ev(8, 1, 1, 5))
    sh = [1, 2, 3, 5, 6, 7]
    z5q = Dict{Vector{Int}, ComplexF64}[]
    for w in (4, 8)        # z5 and z̄5
        D = Dict{Vector{Int}, ComplexF64}()
        for i in axes(c4.exponents, 1)
            g = c4.exponents[i, :]
            (sum(g) == 2 && g[4] == 0 && g[8] == 0) || continue
            cf = c4.rows[1, d * (i - 1) + w]
            iszero(cf) && continue
            D[g] = cf / (sum(g .* lm) - lm[w])
        end
        push!(z5q, D)
    end
    ex = 0.0im
    parts = Dict{String, ComplexF64}()
    for (k, w) in enumerate((4, 8)), u in sh

        cf = coef(c4, 1, ev(8, u, w))
        iszero(cf) && continue
        for (g, s5) in z5q[k]
            gg = copy(g)
            gg[u] += 1
            gg == ev(8, 1, 1, 5) || continue
            ex += cf * s5
            key = "z$(u)·z$(w) via $(g)"
            parts[key] = get(parts, key, 0.0im) + cf * s5
        end
    end
    open(joinpath(OUT, "check5b_cubic.csv"), "w") do io
        println(io, "quantity,re,im")
        for (q, v) in (
            ("z1^2 conj(z1) in dz1, 3 pairs", a3), ("z1^2 conj(z1) in dz1, 4 pairs", a4),
            ("mode-5 exchange (static, quadratic slaving)", ex),
            ("4 pairs + mode-5 exchange", a4 + ex))
            println(io, "\"$q\",", real(v), ",", imag(v))
            say(@sprintf("check 5b: %-45s %+.6g %+.6gi", q, real(v), imag(v)))
        end
    end
    for (k, v) in parts
        say("   part ", k, ": ", v)
    end
    # ---- 5c: ablation of the four-pair model (diagnosis, not a method)
    open(joinpath(OUT, "check5c_ablation.csv"), "w") do io
        println(io, "variant,E,f_over_f1")
        for (lab, pr) in (("stored 4 pairs", (g, v) -> false),
            ("cubic terms of dz5 removed", (g, v) -> sum(g) == 3 && v in (4, 8)),
            ("cubic monomials with z5 removed, all rows",
            (g, v) -> sum(g) == 3 && (g[4] + g[8]) > 0),
            ("cubic monomials with z5 removed, rows of z1 only",
            (g, v) -> sum(g) == 3 && (g[4] + g[8]) > 0 && v in (1, 5)))
            y, _ = tip(lab == "stored 4 pairs" ? c4 : ablate(c4, pr), 1.0)
            E = relE(y, yf)
            f = freq(y)
            println(io, "\"$lab\",$E,$f")
            flush(io)
            say(@sprintf("check 5c: %-48s E %.4g  f/f1 %.6f", lab, E, f))
        end
    end
    # ---- 5d: amplitude of the ring-down (largest |tip| after 2 T1) against the full model
    open(joinpath(OUT, "check5d_ringdown_amp.csv"), "w") do io
        println(io, "model,tip_max_after_2T1,ratio_to_full")
        af = maximum(abs, yf[801:end])
        println(io, "full model,$af,1")
        for m in (3, 4)
            y, _ = tip(P[m], 1.0)
            a = maximum(abs, y[801:end])
            println(io, "$m pairs,$a,$(a / af)")
            say(@sprintf("check 5d: %d pairs ring-down max %.6g  ratio to full %.6f  (peak during pulse ratio %.6f)",
                m, a, a / af, maximum(abs, y[1:400]) / maximum(abs, yf[1:400])))
        end
    end
    say("fourth pair done: ", OUT)
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
