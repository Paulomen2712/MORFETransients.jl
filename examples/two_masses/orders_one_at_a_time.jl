# orders_one_at_a_time.jl (two masses): the two orders of Figure 4.10 (fig:6-orders) varied one at a time. The
# figure scales both drivers together from rest, so the masters' amplitude and the load's amplitude shrink together. Here, with the
# same model, loads, builds (joint order P = master order = letter order, 1 to 3) and error measure:
#   (a) the load held at eps = 1/4 (the third of the figure's six levels), the masters started off rest at four amplitudes over one
#       decade, the largest the largest |z_1| that the joint-order-3 model reaches at eps = 1/4 from rest;
#   (b) the start held at the second smallest amplitude of (a), the load at the figure's six levels.
# The reduced model starts at z0 = (a, a) with its convolutions at zero; the full model starts on that model's own unloaded
# parametrisation at z0 (the displacement and velocity slices of the kept fields at the empty word).
# Error: the largest |x_rom - x_full| over the record and both displacements, absolute and over the largest |x_full| (score.jl's errmax).
#   julia --project="$EX" orders_one_at_a_time.jl out=<folder>      writes orders_one_at_a_time.csv and orders_slopes.csv
include(joinpath(@__DIR__, "model.jl"));
include(joinpath(@__DIR__, "loads.jl"));
include(joinpath(@__DIR__, "full_model.jl"));
include(joinpath(@__DIR__, "reduced_model.jl"))
const OUT1 = mkpath(only(split(a, "="; limit = 2)[2]
for a in ARGS if startswith(a, "out=")))

# full_model.jl's fom with a start y0 = (x, v)
function fom_from(y0, ε, m)
    hh = h / m
    rhs(t, y) = (x = y[1:2]; v = y[3:4];
        vcat(v,
            -(C * v) .- K * x .- [κ * x[1]^3, 0.0] .+ [ε * A1 * pulse1(t), 0.0] .+
            (G1 * x) .* (ε * A2 * pulse2(t))))
    y = copy(y0)
    out = zeros(2, N + 1)
    out[:, 1] .= y[1:2]
    t = 0.0
    for k in 1:(N * m)
        a = rhs(t, y)
        b = rhs(t + hh / 2, y .+ hh / 2 .* a)
        c = rhs(t + hh / 2, y .+ hh / 2 .* b)
        e = rhs(t + hh, y .+ hh .* c)
        y = y .+ hh / 6 .* (a .+ 2b .+ 2c .+ e)
        t += hh
        k % m == 0 && (out[:, k ÷ m + 1] .= y[1:2])
    end
    return out
end
# the state on the unloaded parametrisation of the built model at the master state z0: (x, v), and the imaginary part left
function unloaded_state(pc, z0)
    F = pc.fields
    x = zeros(ComplexF64, 2)
    v = zeros(ComplexF64, 2)
    for (c, (P, g)) in enumerate(F.cols)
        P == 1 || continue
        m = prod(z0[i]^pc.exponents[g, i] for i in eachindex(z0))
        x .+= F.W[1][:, c] .* m
        v .+= F.W[2][:, c] .* m
    end
    return vcat(real.(x), real.(v)), maximum(abs, imag.(vcat(x, v)))
end
function slope(x, y)
    (lx = log.(x); ly = log.(y); mx = sum(lx) / length(lx);
        my = sum(ly) / length(ly); sum((lx .- mx) .* (ly .- my)) / sum(abs2, lx .- mx))
end

models = [build(P) for P in 1:3];
const EMID = 0.25
amax = maximum(abs, integrate_product(models[3], h, rates(EMID)).Z[1, :]);
amps = [amax * 10.0^(-k / 3) for k in 3:-1:0]
tsay(@sprintf("largest |z1| at eps = %g from rest: %.6g; amplitudes %s", EMID, amax,
    join([@sprintf("%.4g", a) for a in amps], " ")))
# check: from rest the script gives the stored figure's row (eps 1/4, joint order 3: 2.110009e-05)
let y = integrate_product(models[3], h, rates(EMID)).obs, F = fom_from(zeros(4), EMID, 8)
    tsay(@sprintf("check from rest, eps 1/4, joint order 3: error %.6e (stored 2.110009e-05)",
        maximum(abs, y .- F) / maximum(abs, F)))
end
rows = Any[]
function case(panel, a, ε)
    z0 = ComplexF64[a, a]
    for (P, pc) in enumerate(models)
        y0, im0 = unloaded_state(pc, z0)
        r = integrate_product(pc, h, rates(ε); z0)
        F = fom_from(y0, ε, 8)
        F2 = fom_from(y0, ε, 16)
        pk = maximum(abs, F)
        e = maximum(abs, r.obs .- F)
        own = maximum(abs, F .- F2)
        st = maximum(abs, r.obs[:, 1] .- F[:, 1])
        push!(rows, (panel, P, a, ε, e, e / pk, pk, own, st, im0, r.blowup))
        tsay(@sprintf("(%s) P = %d, a = %.4g, eps = %.5g: error %.3e, over the peak %.3e, peak %.4g, full model's half-step difference %.1e, start mismatch %.1e",
            panel, P, a, ε, e, e / pk, pk, own, st))
    end
end
foreach(a -> case("a", a, EMID), amps);
foreach(k -> case("b", amps[2], 2.0^(-k)), 5:-1:0)
# the same with the other driver at zero: what one amplitude does alone
foreach(a -> case("a0", a, 0.0), amps);
foreach(k -> case("b0", 0.0, 2.0^(-k)), 5:-1:0)
open(joinpath(OUT1, "orders_one_at_a_time.csv"), "w") do io
    println(io,
        "# two masses, one amplitude at a time; panel a: load held at eps = 1/4, start amplitude a varied; b: start held at $(amps[2]), load varied; a0: no load; b0: from rest (the figure's own case); orders_one_at_a_time.jl")
    println(io,
        "panel,joint_order,start_amplitude,eps,error_abs,error_over_peak,peak_full,full_half_step_difference,start_mismatch,start_imag,blowup")
    foreach(r -> println(io, join(r, ",")), rows)
end
open(joinpath(OUT1, "orders_slopes.csv"), "w") do io
    println(io, "# least-squares slopes in log-log on the three smallest values of the varied amplitude")
    println(io, "panel,joint_order,slope_absolute,slope_over_peak")
    for p in ("a", "b", "a0", "b0"), P in 1:3

        d = sort([(p[1] == 'a' ? r[3] : r[4], r[5], r[6])
                  for r in rows if r[1] == p && r[2] == P])[1:3]
        s1 = slope(getindex.(d, 1), getindex.(d, 2))
        s2 = slope(getindex.(d, 1), getindex.(d, 3))
        println(io, "$p,$P,$s1,$s2")
        tsay(@sprintf("slopes %s, joint order %d: absolute %.3f, over the peak %.3f",
            p, P, s1, s2))
    end
end
tsay("done")
