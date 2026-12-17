# load_missing_master.jl (two masses): a load that does not reach the master. The model of model.jl with one
# load of vector (1, -1), the slave's shape: equal and opposite forces. An impulse of size J at t = 0, from rest, over 20 master periods.
# The cubic spring then moves the master only through the slave's response taken three times, that is from three letters on.
#   sizes: four over one decade, J_max the size at which the full model's |x1 - x2| reaches its largest value in the chapter's largest
#          case (loads.jl at eps = 1); found by bisection on the full model before any reduced model runs
#   models: the words with one, two and three letters at joint order 3 (master order 3), three letters at joint order 5 (master order 5),
#          and the load projected (the three-letter build with its drives at zero)
#   full model: full_model.jl's RK4 at h/8 from the velocities J (1, -1) (unit masses), own error from h/16; the package's hit is an exact jump
#   julia --project="$EX" load_missing_master.jl out=<folder>   writes three_letters_errors.csv, three_letters_histories.csv
include(joinpath(@__DIR__, "model.jl"));
include(joinpath(@__DIR__, "loads.jl"));
include(joinpath(@__DIR__, "full_model.jl"))
const OUT = mkpath(only(split(a, "="; limit = 2)[2] for a in ARGS if startswith(a, "out=")))
const NP = 20;
const NS = round(Int, NP * (T / 3) / h)
opsm = SparseModelOperators(sparse(M), sparse(C), sparse(K); force2 = f2, force3 = f3,
    load = [Load([1.0, -1.0])], sensors = [1.0 1.0; 1.0 -1.0])
tsay("mode 1 ", Φ[:, 1], ", mode 2 ", Φ[:, 2],
    "; projection of the load (1, -1) on mode 1: ",
    dot(Φ[:, 1], [1.0, -1.0]), ", on mode 2: ", dot(Φ[:, 2], [1.0, -1.0]))
function free(J, m, n)           # full_model.jl's RK4 without load from x = 0, v = J (1, -1): rows sum and difference
    hh = h / m
    rhs(y) = [y[3], y[4],
        -(C[1, 1] * y[3] + C[1, 2] * y[4]) - K[1, 1] * y[1] - K[1, 2] * y[2] - κ * y[1]^3,
        -(C[2, 1] * y[3] + C[2, 2] * y[4]) - K[2, 1] * y[1] - K[2, 2] * y[2]]
    y = [0.0, 0.0, J, -J]
    o = zeros(2, n + 1)
    for k in 1:(n * m)
        a = rhs(y)
        b = rhs(y .+ hh / 2 .* a)
        c = rhs(y .+ hh / 2 .* b)
        e = rhs(y .+ hh .* c)
        y = y .+ hh / 6 .* (a .+ 2b .+ 2c .+ e)
        k % m == 0 && (o[:, k ÷ m + 1] .= (y[1] + y[2], y[1] - y[2]))
    end
    return o
end
F1 = fom(1.0, 8);
target = maximum(abs, F1[1, :] .- F1[2, :]);
n1 = round(Int, 2 * 2π / abs(imag(slave.λ)) / h)
lo, hi = 0.0, 50.0
for _ in 1:60
    global lo, hi
    mid = (lo + hi) / 2
    maximum(abs, free(mid, 4, n1)[2, :]) < target ? (lo = mid) : (hi = mid)
end
Jm = hi;
sizes = [Jm * 10.0^(-k / 3) for k in 3:-1:0]
tsay(@sprintf("largest |x1 - x2| of the chapter's largest case %.6g -> J_max = %.6g; sizes %s; %d steps of %.3g",
    target, Jm, join([@sprintf("%.5g", s) for s in sizes], " "), NS, h))
function bld(P, L)
    (
        tb = @elapsed pc = parametrise(
            opsm, master, [slave]; master_order = P, joint_order = P, max_load_letters = L);
        tsay(@sprintf("joint order %d, %d letters: build %.1f s, %d convolutions, largest rate %.3g",
            P, L, tb, length(pc.rates), maximum(real, pc.rates)));
        pc)
end
p31, p32, p33, p53 = bld(3, 1), bld(3, 2), bld(3, 3), bld(5, 3)
function rebuild(c; kw...)
    ProductParametrisation((get(kw, f, getfield(c, f))
    for f in fieldnames(ProductParametrisation))...)
end
mods = [("words_1_letter", p31), ("words_2_letters", p32), ("words_3_letters", p33),
    ("words_3_letters_joint5", p53), ("load_projected", nothing)]
E = open(joinpath(OUT, "three_letters_errors.csv"), "w");
H = open(joinpath(OUT, "three_letters_histories.csv"), "w")
println(E,
    "# two masses, impulse J at t = 0 on (1, -1), 20 master periods; sum = x1 + x2 (master's part), difference = x1 - x2 (slave's part); errors: largest |model - full| over the record, and relative L2; load_missing_master.jl")
println(E,
    "J,model,peak_sum,peak_difference,max_error_sum,max_error_difference,l2_error_sum,l2_error_difference,blowup")
println(H, "# same runs, every 5th step\nJ,model,time,sum,difference");
pk = Dict{String, Vector{Float64}}()
l2(a, b) = norm(a .- b) / norm(b)
for J in sizes
    F = free(J, 8, NS)
    F2 = free(J, 16, NS)
    function w(nm, y, bad)
        e = y .- F
        println(E,
            join(
                (J, nm, maximum(abs, y[1, :]), maximum(abs, y[2, :]),
                    maximum(abs, e[1, :]), maximum(abs, e[2, :]),
                    l2(y[1, :], F[1, :]), l2(y[2, :], F[2, :]), bad),
                ","))
        for k in 1:5:(NS + 1)
            println(H, join((J, nm, (k - 1) * h, y[1, k], y[2, k]), ","))
        end
        push!(get!(pk, nm, Float64[]), maximum(abs, y[1, :]))
        tsay(@sprintf("J = %.4g %-24s peak sum %.4e, peak difference %.4e; L2 error sum %.3e, difference %.3e; blow-up %d",
            J, nm, maximum(abs, y[1, :]), maximum(abs, y[2, :]),
            l2(y[1, :], F[1, :]), l2(y[2, :], F[2, :]), bad))
    end
    w("full", F, -1)
    w("full_half_step", F2, -1)
    for (nm, pc) in mods
        # the load projected: its vector has no projection on the master, so the model stays at rest (its drives are zero)
        r = pc === nothing ? (; obs = zeros(2, NS + 1), blowup = -1) :
            integrate_product(pc, h, zeros(2NS + 1), ImpactTrain([0], [1], [J]))
        w(nm, r.obs, r.blowup)
    end
    flush(E)
    flush(H)
end
function sl(v)
    (x = log.(sizes); y = log.(v);
        sum((x .- sum(x) / 4) .* (y .- sum(y) / 4)) / sum(abs2, x .- sum(x) / 4))
end
for nm in ("full", "words_3_letters", "words_3_letters_joint5")
    tsay(@sprintf("slope of the largest |sum| in J, %s: %.3f (four sizes), %.3f (two smallest)",
        nm, sl(pk[nm]), log(pk[nm][2] / pk[nm][1]) / log(sizes[2] / sizes[1])))
end
close(E);
close(H);
tsay("done")
