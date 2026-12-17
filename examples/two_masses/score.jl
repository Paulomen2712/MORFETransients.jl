# score.jl (two masses): the invariance residual of the whole equation (load and convolutions included; Section 3.5) and the
# error against the full model, for joint orders 1, 2, 3, against the size eps of the load: the check that the error slopes of
# Figure 4.10 (fig:6-orders) are 1, 2, 3. Error: the largest |x_rom - x_full| over the record relative to max |x_full| on both
# displacements, and the relative L2. Residual: invariance_error_residual(...).rel_rms, the rms over the record of ||r(t)|| relative
# to the largest single force term over the record. The full model at h/8, its own step error against h/16 in the "step" rows.
#
#   main(; eps = [2.0^(-k) for k in 0:5], orders = 1:3, out = joinpath(@__DIR__, "out"))   writes out/r1a_two_masses.csv
#
# From Git Bash: julia --project="$EX" score.jl
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
include(joinpath(@__DIR__, "full_model.jl"))
include(joinpath(@__DIR__, "reduced_model.jl"))
errmax(a, b) = maximum(abs, a .- b) / maximum(abs, b)
errL2(a, b) = norm(a .- b) / norm(b)
mean(v) = sum(v) / length(v)

function main(; eps = [2.0^(-k) for k in 0:5], orders = 1:3, out = joinpath(@__DIR__, "out"))
    mkpath(out)
    EPS = eps
    rows = Any[]
    for ε in EPS
        F1 = fom(ε, 8)
        F2 = fom(ε, 16)
        push!(rows, ("step", 0, 0, ε, errmax(F1, F2), errL2(F1, F2), NaN, NaN, NaN))
    end
    for P in orders
        pc = build(P)
        for ε in EPS
            X = rates(ε)
            y = integrate_product(pc, h, X).obs
            F = fom(ε, 8)
            r = invariance_error_residual(pc, ops, h, X)
            push!(rows,
                ("rom", P, length(pc.rates), ε, errmax(y, F),
                    errL2(y, F), r.rel_rms, maximum(r.rel), r.scale))
            tsay(@sprintf("  P=%d ε=%.5f  error max %.3e  L2 %.3e   residual rms/scale %.3e  max %.3e  scale %.3e  blowup %d",
                P, ε,
                errmax(y, F), errL2(y, F), r.rel_rms, maximum(r.rel), r.scale, r.blowup))
        end
    end
    open(joinpath(out, "r1a_two_masses.csv"), "w") do io
        println(io,
            "# r1a_two_masses.jl: two masses (fig:6-orders case), joint order P = master order = letter order; error vs full model RK4 h/8 (step rows: h/8 vs h/16); residual = invariance_residual rel (rms and max over the record) and its scale")
        println(io, "kind,joint_order,convolutions,eps,err_max,err_L2,res_rel_rms,res_rel_max,res_scale")
        for r in rows
            println(io, join(
                [x isa AbstractFloat ? @sprintf("%.6e", x) : string(x)
                 for x in r], ","))
        end
    end
    # slopes on the three smallest eps
    for P in orders, (col, name) in ((5, "error max"), (7, "residual rms"))

        d = [(r[4], r[col]) for r in rows if r[1] == "rom" && r[2] == P]
        sort!(d)
        d = d[1:3]
        x = log.(first.(d))
        yv = log.(last.(d))
        s = sum((x .- mean(x)) .* (yv .- mean(yv))) / sum(abs2, x .- mean(x))
        @printf("P=%d %-13s slope %.3f\n", P, name, s)
    end
    tsay("done")
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
