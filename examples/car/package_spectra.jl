# package_spectra.jl (car): the spectra of the wheel's and the body's displacement with the words from the package's own build
# (reduced_model.jl, three letters) instead of the hand-built chart. Same 50 roads, same record, same
# periodogram as levels_spectra.jl: the full car and the two models of Xu et al. (2025; eq13 the leading order, eq15 the next) are
# that script's own rows, the package adds its load projected and its words with three letters.
# Gates: the wheel's rows full, eq13, eq15 equal the stored out/port5/psd_eps<level>.csv where it exists; the package's load
# projected lies on eq13 (largest ratio printed).
#
#   julia --project="$EX" package_spectra.jl levels=1.5,2.5,10 out=<folder>
#     writes package_spectra_eps<level>.csv (frequency_Hz, per model the one-sided PSD per Hz of x_u and x_s, up to 16 Hz) and
#     package_band_per_road.csv (per road and model the wheel's power in 6.5 to 10.5 Hz and its largest displacement) and
#     package_records.csv (per road and model the relative rms error of x_u and x_s, the step of a blow-up or 0)
module Levels
include(joinpath(@__DIR__, "levels_spectra.jl"))
end
include(joinpath(@__DIR__, "model.jl"));
include(joinpath(@__DIR__, "reduced_model.jl"))
const L_ = Levels
kw = Dict(split(a, "="; limit = 2) for a in ARGS)
levels = parse.(Float64, split(get(kw, "levels", "1.5,2.5,10"), ","));
roads = parse(Int, get(kw, "roads", "50"));
out = mkpath(kw["out"])
const NST = 2^16;
const DEC = 4;
const DT = 60.0 / NST;
const DTD = DT * DEC

function spectra(levels, roads, out)
    ops = car_operators()
    master, hop = car_pairs(ops)
    models = build_models(ops, master, hop)
    pk = [("package_projected", models[1]), ("package_words3", models[4])]
    K = L_.Chart(L_.load_chart())
    names = ["full", "eq13", "eq15", "package_projected", "package_words3"]
    rec = open(joinpath(out, "package_records.csv"), "a")
    position(rec) == 0 && println(rec, "level,model,road,rel_xu,rel_xs,diverged_step")
    bnd = open(joinpath(out, "package_band_per_road.csv"), "a")
    position(bnd) == 0 &&
        println(bnd, "level,model,road,wheel_power_6.5_to_10.5Hz_m2,largest_xu_m")
    for eps in levels
        t0 = time()
        g = L_.numpy_rng(L_.seed_of(eps))
        TH = [L_.numpy_uniform(g, 0.0, 2π, 3819) for r in 1:roads]
        PS = Dict{Tuple{String, Int}, Vector{Float64}}()
        om = Float64[]
        used = Dict(n => 0 for n in names)
        for r in 1:roads
            H, Hd = L_.f32road(TH[r], eps, NST)
            X = hcat(H, Hd, H .^ 2, H .^ 3)
            Y = Dict{String, Matrix{Float64}}()
            bad = Dict{String, Int}()
            for (nm, kind) in (("full", 0), ("eq13", 2), ("eq15", 3))
                y, rc = L_.run_row(K, kind, 0, H, Hd, NST, DT, DEC)
                Y[nm] = y[:, 1:2]
                bad[nm] = rc
            end
            for (nm, pc) in pk
                o = integrate_product(pc, DT, X)
                Y[nm] = permutedims(o.obs[1:2, 1:DEC:end])
                bad[nm] = max(o.blowup, 0)
            end
            for nm in names
                y = Y[nm]
                f = Y["full"]
                e = [sqrt(sum(abs2, y[:, c] .- f[:, c]) / sum(abs2, f[:, c])) for c in 1:2]
                println(rec,
                    join(
                        [eps, nm, r - 1, @sprintf("%.6e", e[2]),
                            @sprintf("%.6e", e[1]), bad[nm]], ","))
                nm in ("full", "eq13", "eq15") || bad[nm] == 0 || continue                          # a road on which the package's model blows up is left out
                used[nm] += 1
                for c in 1:2
                    w, S = L_.periodogram(replace(y[:, c], NaN => 0.0), DTD)
                    om = w
                    c == 2 && println(bnd,
                        join(
                            [eps,
                                nm,
                                r - 1,
                                2π *
                                sum(S[k]
                                for k in eachindex(w) if 6.5 <= w[k] / 2π <= 10.5) *
                                (w[2] / 2π),
                                maximum(abs, replace(y[:, 2], NaN => 0.0))],
                            ","))
                    PS[(nm, c)] = get(PS, (nm, c), zeros(length(S))) .+ S
                end
            end
        end
        flush(rec)
        flush(bnd)
        i = findall(<=(2π * 16), om)
        for nm in names, c in 1:2

            PS[(nm, c)] ./= used[nm]
        end
        tag = @sprintf("%g", eps)
        st = joinpath(@__DIR__, "out", "port5", "psd_eps$tag.csv")
        if roads == 50 && isfile(st)
            l = readlines(st)
            col = Dict(n => k for (k, n) in enumerate(split(l[2], ",")))
            q = [parse.(Float64, split(x, ",")) for x in l[3:end]]
            for nm in ("full", "eq13", "eq15")
                say(@sprintf("GATE level %s, %s of the wheel against the stored row: largest relative difference %.2e",
                    tag,
                    nm,
                    maximum(abs(PS[(nm, 2)][k] / q[k][col[nm]] - 1) for k in eachindex(q))))
            end
        end
        b = findall(w -> 2π * 0.3 <= w <= 2π * 14.2, om)
        for c in 1:2
            ρ = PS[("package_projected", c)][b] ./ PS[("eq13", c)][b]
            say(@sprintf("GATE level %s, %s: package's load projected over eq13, ratio %.4f to %.4f",
                tag, c == 2 ? "wheel" : "body", minimum(ρ), maximum(ρ)))
        end
        for nm in names[2:end], c in (2, 1)

            ρ = PS[(nm, c)][b] ./ PS[("full", c)][b]
            k = argmax(abs.(log.(ρ)))
            say(@sprintf("level %s, %s, %s: PSD over the full model's %.3f to %.3f, farthest at %.2f Hz; %d roads",
                tag, c == 2 ? "wheel" : "body", nm, minimum(ρ),
                maximum(ρ), om[b[k]] / 2π, used[nm]))
        end
        open(joinpath(out, "package_spectra_eps$tag.csv"), "w") do io
            println(io,
                "# quarter car, mean over ",
                roads,
                " roads of the one-sided PSD per Hz (m^2/Hz) of the wheel's (xu) and the body's (xs) displacement at road level ",
                tag,
                "; roads left out after a blow-up: ",
                join(["$n $(roads - used[n])" for n in names], ", "),
                "; package_spectra.jl")
            println(io, "frequency_Hz,", join(["xu_$n" for n in names], ","),
                ",", join(["xs_$n" for n in names], ","))
            for k in i
                println(io,
                    join(
                        [om[k] / 2π; [2π * PS[(n, 2)][k] for n in names];
                         [2π * PS[(n, 1)][k] for n in names]],
                        ","))
            end
        end
        say(@sprintf("level %s: %d roads, %.0f s", tag, roads, time() - t0))
    end
    close(rec)
    close(bnd)
    say("done")
end
spectra(levels, roads, out)
