# vertical_split.jl (tower): the stored words models of the tower on the record with both motions and on the same record with
# the vertical letter set to zero (Section 6.3 (Television tower under an earthquake); Figure tower_static_part, not in the thesis,
# read the words and the load projected of masters {1 3} on both motions; ball_difference, Figure 6.5 (fig:E-ball-difference), reads
# the difference of the two). Every step, four readouts (tip drift, ball drift, base shear, base moment), beside the stored full model
# at T1/400 on both motions and on the horizontal motion alone.
#   two-load builds:   masters {1} (fixtures/.../night_2026-11-22/runs/b_tower/builds/..._vh1_kst_wc_l2_p7_q3_d8ae381.jls) and
#                      masters {1 3} (the thesis's build, night_2026-11-25), each as its three kinds (kinds.jl)
#   horizontal builds: masters {1} (..._vh0_kst_..._d8ae381.jls) and {1 3} (pm_2026-11-22/runs/a2_ball_kernel/builds/...), the
#                      words and the load projected, on the horizontal motion (a check)
#
#   main(; out = joinpath(@__DIR__, "out", "vertical_split"))   writes <out>/i2_series_raw.csv (i2_diff.jl's columns)
#   only=differential: differential_main(; out, series), the vertical increment table (below)
#
# From Git Bash: julia --project="$EX" vertical_split.jl
include(joinpath(@__DIR__, "kinds.jl"))
# The four stored builds were written when the package called the type ProductChart (today ProductParametrisation, the
# same fields); this name, bound here at run time only, lets Serialization read them. The package is not changed.
Core.eval(MORFETransients.StochasticParametrisationMethod, :(const ProductChart = ProductParametrisation))

function vsplit_main(; out = joinpath(@__DIR__, "out", "vertical_split"))
    LinearAlgebra.BLAS.set_num_threads(1)
    OUT = mkpath(out)
    TG = "fsturm_3x3_nz25_ball_R2.5_b1"
    BT = joinpath(INV, "night_2026-11-22", "runs", "b_tower")
    fom(t) = (
        ls = filter(l -> !startswith(l, "#"), readlines(joinpath(BT, "fom", t, "obs.csv")))[2:end];
        A = [parse.(Float64, split(l, ",")) for l in ls];
        (hcat([[a[k] for a in A] for k in 3:6]...), A[2][2]))
    YHV, h = fom(TG * "_jls_gm14_6T1_vh0.6667_npt400")
    YH, h0 = fom(TG * "_jls_gm14_6T1_npt400")
    h == h0 || error("steps differ")
    n = size(YHV, 1) - 1
    XHV = both_motions(h, n, 1)
    XH = XHV[:, 1]
    XH0 = hcat(XH, zeros(2n + 1))
    RN = ["tip", "ball", "shear", "moment"]
    cols = Any[("time_ms", collect(0:n) .* h), ("ah", XH[1:2:end]), ("av", XHV[1:2:end, 2])]
    for r in 1:4
        push!(cols, ("full|HV|" * RN[r], YHV[:, r]))
        push!(cols, ("full|H|" * RN[r], YH[:, r]))
    end
    bad(o) = (o.blowup isa Bool) ? o.blowup : o.blowup > 0
    B2 = ("1" => joinpath(BT, "builds", TG * "_vh1_kst_wc_l2_p7_q3_d8ae381.jls"),
        "1 3" =>
            joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls"))
    B1 = ("1" => joinpath(BT, "builds", TG * "_vh0_kst_wc_l2_p7_q3_d8ae381.jls"),
        "1 3" => joinpath(INV, "pm_2026-11-22", "runs", "a2_ball_kernel", "builds",
            TG * "_vh0_kst_prom1-3_wc_l2_p7_q3_60a2b4e.jls"))
    for (ms, f) in B2
        pc = deserialize(f)
        GC.gc()
        for (nm, g) in (("words", identity), ("one letter", one_letter_of), (
            "projection", projection_of))
            c = g(pc)
            for (wh, X) in (("HV", XHV), ("H", XH0))
                o = integrate_product(c, h, X)
                bad(o) && (tsay("BLOWUP ", ms, nm, wh); continue)
                for r in 1:4
                    push!(cols, ("$nm {$ms}|$wh|$(RN[r])", o.obs[r, :]))
                end
            end
            tsay("done {", ms, "} ", nm)
        end
    end
    for (ms, f) in B1
        pc = deserialize(f)
        GC.gc()
        for (nm, g) in (("words", identity), ("projection", projection_of))
            o = integrate_product(g(pc), h, XH)
            bad(o) && continue
            for r in 1:4
                push!(cols, ("$nm {$ms}|Hstored|$(RN[r])", o.obs[r, :]))
            end
        end
    end
    open(joinpath(OUT, "i2_series_raw.csv"), "w") do s
        println(s, join(("\"$(a[1])\"" for a in cols), ","))
        for i in 1:(n + 1)
            println(s, join((a[2][i] for a in cols), ","))
        end
    end
    tsay("vertical split done: ", OUT)
end

# The vertical increment d = y(H+V) - y(H) (Figure 6.5, fig:E-ball-difference). Reads i2_series_raw.csv (vsplit_main's, or the stored
# one) and the stored score series (condensation and plain Galerkin on 4 and 8 pairs: b4_gm14_vh067 for H+V, b2_gm14 for H); writes
# <out>/differential_response.csv (%.8g, every 4th step) and <out>/differential_response_errors.csv (%.4g).
#   differential_main(; series = <out>/i2_series_raw.csv, out = joinpath(@__DIR__, "out", "vertical_split"))
function _splitq(l)
    (out = String[];
        cur = IOBuffer();
        q = false;
        for c in l
            c == '"' ? (q = !q) :
            (c == ',' && !q) ? push!(out, String(take!(cur))) : write(cur, c)
        end;
        push!(out, String(take!(cur)));
        out)
end
function _csvcols(path; skip = 0)
    L = filter(l -> !startswith(l, "#"), readlines(path)[(skip + 1):end])
    hd = _splitq(L[1])
    A = [parse.(Float64, split(l, ",")) for l in L[2:end] if !isempty(l)]
    Dict(hd[j] => [a[j] for a in A] for j in eachindex(hd)), hd
end
_g(x) = isnan(x) ? "nan" : @sprintf("%.8g", x)
_g4(x) = isnan(x) ? "nan" : @sprintf("%.4g", x)
function differential_main(; out = joinpath(@__DIR__, "out", "vertical_split"),
        series = joinpath(out, "i2_series_raw.csv"))
    S = joinpath(INV, "night_2026-11-22", "runs", "b_tower", "score")
    d, _ = _csvcols(series)
    n = length(d["time_ms"])
    hv, _ = _csvcols(joinpath(S, "b4_gm14_vh067", "series.csv"); skip = 1)
    h0, _ = _csvcols(joinpath(S, "b2_gm14", "series.csv"); skip = 1)
    RN = ["tip", "ball", "shear", "moment"]
    LN = Dict(zip(RN, ["tip drift", "ball drift", "base shear", "base moment"]))
    UN = Dict(zip(RN, ["mm", "mm", "N", "Nmm"]))
    ev = 1:4:n
    keys_ = ["time_ms", "t_over_T1", "a_h", "a_v"]
    cols = Any[d["time_ms"][ev], collect(0:(n - 1))[ev] ./ 400, d["ah"][ev], d["av"][ev]]
    mods = ["full", "words {1}", "one letter {1}", "projection {1}",
        "words {1 3}", "one letter {1 3}", "projection {1 3}"]
    tab = []
    for r in RN
        L = LN[r]
        full = d["full|HV|$r"] .- d["full|H|$r"]
        for m in mods
            haskey(d, "$m|HV|$r") || continue
            x = d["$m|HV|$r"] .- d["$m|H|$r"]
            push!(keys_, "$m | $(r)_$(UN[r])")
            push!(cols, x[ev])
            if m != "full"
                push!(tab,
                    (m, L, norm(x .- full) / norm(full),
                        norm((x .- full)[ev]) / norm(full[ev]),
                        norm(d["$m|HV|$r"] .- d["full|HV|$r"]) / norm(d["full|HV|$r"]), norm(d["$m|H|$r"] .-
                                                                                             d["full|H|$r"]) /
                                                                                        norm(d["full|H|$r"])))
                if haskey(d, "$m|Hstored|$r")
                    y = d["$m|HV|$r"] .- d["$m|Hstored|$r"]
                    push!(tab,
                        (m * " (H from the horizontal-only build)",
                            L, norm(y .- full) / norm(full), NaN, NaN,
                            norm(d["$m|Hstored|$r"] .- d["full|H|$r"]) /
                            norm(d["full|H|$r"])))
                end
            end
        end
        f4 = full[ev]
        hvf = hv["full " * L] .- h0["full " * L]
        all(abs.(f4 .- hvf) .<= 1e-6 * maximum(abs, full) .+ 1e-4 .* abs.(hvf)) ||
            error("the full model's increment differs from the score series: $r")
        for k in (4, 8), kind in ("condensation", "plain Galerkin")

            a = hv["$kind $k pairs (RK4 at T1/800) | $L"]
            b = h0["$kind $k pairs | $L"]
            x = a .- b
            push!(keys_, "$kind $k | $(r)_$(UN[r])")
            push!(cols, x)
            push!(tab,
                ("$kind $k", L, NaN, norm(x .- f4) / norm(f4),
                    norm(a .- hv["full " * L]) / norm(hv["full " * L]),
                    norm(b .- h0["full " * L]) / norm(h0["full " * L])))
        end
    end
    mkpath(out)
    open(joinpath(out, "differential_response.csv"), "w") do io
        println(io,
            "# d = y(horizontal and vertical motion) - y(horizontal motion only), ball tower, full model and reduced models; mm, N, N mm; time step T1/100 (every 4th step of T1/400); words, one letter and projection of one master set: one build, vertical input set to zero for y(H); condensation and plain Galerkin: rows on the same record, H+V by RK4 at T1/800, H by the exponential stepper; a_h, a_v: base accelerations in the units of the record files")
        println(io, join(keys_, ","))
        for i in eachindex(cols[1])
            println(io, join((_g(c[i]) for c in cols), ","))
        end
    end
    open(joinpath(out, "differential_response_errors.csv"), "w") do io
        println(io,
            "# relative L2, whole record; E_diff = error of d against the full model's d (every step; _T1_100: on every 4th step); E_HV and E_H = error of y on the two records")
        println(io, "model,readout,E_diff,E_diff_T1_100,E_HV,E_H")
        for t in tab
            println(io, join(vcat("\"$(t[1])\"", t[2], [_g4(v) for v in t[3:6]]), ","))
        end
    end
    tsay("vertical increment done: ", out)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = parse_args(ARGS)
    get(kw, :only, "") == "differential" ?
    differential_main(; (k => v for (k, v) in kw if k != :only)...) : vsplit_main(; kw...)
end
