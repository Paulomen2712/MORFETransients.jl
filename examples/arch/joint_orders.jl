# joint_orders.jl (arch): the arch's three-pair words model (masters FE 3 4 8, Rayleigh damping, master order 3) at joint orders
# 1, 2, 3 after the crown impacts of 0.2, 0.4 and 0.8 thicknesses, with the load projected (Section 6.5 (Shallow arch under short
# pulses), the joint orders of the words model). Each build by reduced_model.jl; the crown histories on the T_m/400 grid scored
# against the stored finer references (fixtures/pc_results_2026-12-02/R2/out: T_m/800 at 0.2 and 0.4 h, T_m/1600 at
# 0.8 h): relative L2 over 0.5 to 10 master periods; the reference's own error 4/3 of its difference to the next finer run where
# there is one, else 1/3 of the difference from the next coarser. Joint order 4 is refused by the package at master order 3.
#
#   main(; joints = [1, 2, 3], out = joinpath(@__DIR__, "out", "joint_orders"))   builds, runs, then score(; out)
#   score(; out, prefix = "arch_words")   scores <out>/<prefix>_m3-4-8_q<q>_L<level>_crown.csv (prefix "arch_joint" for the stored
#     files) and writes <out>/joint_orders_arch.csv (score_joint.py's columns for the arch)
#
# From Git Bash: julia --project="$EX" joint_orders.jl joints=1,2,3
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "reduced_model.jl"))
const JREF = thesis_data("arch", "fixtures", "pc_results_2026-12-02", "R2", "out")
const JT4 = collect(0:4000) .* (T1 / 400);
const JW = (JT4 ./ T1) .>= 0.5

function jrows(f)
    [parse.(Float64, split(l, ","))
     for l in readlines(f) if !startswith(l, "#") && !startswith(l, "t") && !isempty(l)]
end
function on_grid(t, y)                               # score_joint.py's reader: nearest sample to each T_m/400 time, first point zero
    out = zeros(4001)
    h4 = T1 / 400
    for k in 2:4001
        i1 = clamp(searchsortedfirst(t, JT4[k]), 2, length(t))
        i = abs(t[i1] - JT4[k]) < abs(t[i1 - 1] - JT4[k]) ? i1 : i1 - 1
        abs(t[i] - JT4[k]) < 1e-3 * h4 || error("grid mismatch")
        out[k] = y[i]
    end
    out
end
function jref(lev, n)
    f = joinpath(JREF, "arch_fom_rayleigh_L$(replace(lev, "." => "p"))_npt$(n)_10T1.csv")
    isfile(f) || return nothing
    A = jrows(f)
    on_grid(first.(A), [a[2] for a in A])
end
Ew(y, r) = norm(y[JW] .- r[JW]) / norm(r[JW])

function score(; out, prefix = "arch_words", builds = Dict{Int, Float64}())
    FINE = Dict("0.2" => 800, "0.4" => 800, "0.8" => 1600)
    rows = []
    for lev in ("0.2", "0.4", "0.8")
        n = FINE[lev]
        R = jref(lev, n)
        nxt = jref(lev, 2n)
        own = nxt !== nothing ? 4 / 3 * Ew(R, nxt) : 1 / 3 * Ew(jref(lev, n ÷ 2), R)
        for q in 1:4
            f = joinpath(out, "$(prefix)_m3-4-8_q$(q)_L$(lev)_crown.csv")
            isfile(f) || continue
            A = jrows(f)
            length(A) == 4001 || error("rows")
            w = [a[3] for a in A]
            p = [a[4] for a in A]
            push!(rows,
                (; record = "crown impact $lev h", q, error = Ew(w, R),
                    load_projected_error = Ew(p, R), reference_own_error = own,
                    build_s = get(builds, q, NaN), error_on_ref_span = Ew(w, R), load_projected_on_ref_span = Ew(
                        p, R),
                    ref_span = "0.5-10 T_m against T_m/$n"))
        end
    end
    sort!(rows; by = r -> (r.record, r.q))
    open(joinpath(out, "joint_orders_arch.csv"), "w") do io
        println(io,
            "# the arch's joint orders: relative error at joint order q (master order 3), the load projected, the reference's own error (joint_orders.jl, score)")
        println(io,
            "structure,record,q,error,load_projected_error,reference_own_error,build_s,error_on_ref_span,load_projected_on_ref_span,ref_span")
        for r in rows
            println(io,
                join(
                    ("arch", r.record, r.q, r.error, r.load_projected_error,
                        r.reference_own_error, r.build_s, r.error_on_ref_span,
                        r.load_projected_on_ref_span, r.ref_span),
                    ","))
        end
    end
    for r in rows
        say(@sprintf("%-22s q=%d  err %.4e  proj %.4e  own %.2e",
            r.record, r.q, r.error, r.load_projected_error, r.reference_own_error))
    end
    return rows
end

function joint_main(; joints = [1, 2, 3], out = joinpath(@__DIR__, "out", "joint_orders"))
    mkpath(out)
    builds = Dict{Int, Float64}()
    for q in joints
        t = @elapsed main(; masters = [3, 4, 8], joint = q, levels = [0.2, 0.4, 0.8], out = out)
        L = readline(joinpath(out, "arch_words_m3-4-8_q$(q)_L0.2_crown.csv"))
        m = match(r"build ([0-9.]+) s", L)
        builds[q] = m === nothing ? NaN : parse(Float64, m[1])
        GC.gc()
    end
    score(; out, builds)
end

if abspath(PROGRAM_FILE) == @__FILE__()
    kw = Dict(Symbol(split(a, "=")[1]) => split(a, "="; limit = 2)[2] for a in ARGS)
    if get(kw, :score_only, "") == "1"
        score(; out = kw[:out], prefix = get(kw, :prefix, "arch_words"))
    else
        joint_main(;
            joints = haskey(kw, :joints) ? parse.(Int, split(kw[:joints], ",")) : [1, 2, 3],
            (k => v for (k, v) in kw if k == :out)...)
    end
end
