# identify_two_sensors.jl (swimmer): the identification of Chapter 7's swimmer (its example boxes) with two sensors, the net displacement x and the angle of the
# first joint, 1 % noise on each. The displacement has no linear part, the joint has: it relaxes at two real rates. So
#   1. identify_linear_part on the angle alone (no oscillating pair, two real rates)                    -> the two rates
#   2. identify on x with every word up to two letters at the rates zero and these two, and every product of two one-letter words,
#      offered at once (search = :degree, one level): 6 + 36 + 21 = 63 terms, one least-squares solve. No grid of rates is passed.
#      The validation records accept or reject the whole set
# The true rates are not used; they are written beside the read ones as a check.
#
#   main(; set = "thesis", draws = nothing, out = joinpath(@__DIR__, "out", "two_sensors_" * set))
#     set = "thesis"   the three draws of the noise of the thesis (loads.jl), the default of draws 1:3
#     set = "random"   draws 1:30: the 20 training and validation records of draw 1 in a new order, MersenneTwister(draw); the first 16
#                      (odd draws) or 14 (even draws) train, the last 4 validate; new noise of 1 % of each reading's rms over the
#                      training records, from the same generator
#     writes errors.csv (per record), medians.csv (per kind of test record), rates.csv, fits.csv, model_draw<d>.jls
#   Tests: the stored tests (73 records) and the fresh tests, by kind, the error on x against the clean reading.
#
# The joint angles of the stored records are in fixtures/docs/workorders_2026-12-10/drafts/swimmer_sensor/angles.jls (the swimmer's
# own equations on each record's torques).
# From Git Bash: julia --project="$EX" identify_two_sensors.jl set=random draws=1:30
isdefined(@__MODULE__, :thesis_data) ||
    include(joinpath(@__DIR__, "..", "common", "ThesisData.jl"))
include(joinpath(@__DIR__, "loads.jl"))
using Serialization, Random

const ANGLES = thesis_data("swimmer", "fixtures", "docs", "workorders_2026-12-10",
    "drafts", "swimmer_sensor", "angles.jls")
const TRUE_RATES = (-1.0, -2.3545)     # per stroke period, for the check only

# the records of a thesis draw with the clean angles of both joints beside x: C is 3 x readings (x, first angle, second angle)
function records_with_angles(d)
    R = swimmer_records(d)
    A = deserialize(ANGLES)
    hm, man = table(joinpath(EXD, "export_swimmer" * (d == 1 ? "" : "_d$d"), "manifest.csv"))
    jf = findfirst(==("file"), hm)
    return [merge(r, (; C = vcat(r.C, A[("draw$d", m[jf])]))) for (r, m) in zip(R, man)]
end
rms_of(rs, c) = sqrt(mean(abs2, reduce(vcat, [r.C[c, :] for r in rs])))
split_of(R, s) = [r for r in R if r.split == s]

# x with its stored noise, the first angle with noise from its own generator
function thesis_draw(d)
    R = records_with_angles(d)
    s = 0.01 * rms_of(split_of(R, "train"), 2)
    g = MersenneTwister(2026121000 + 10 * d + 1)
    R = [merge(r, (;
             Y = vcat(r.Y[1:1, :], permutedims(r.C[2, :] .+ s .* randn(g, size(r.C, 2))))))
         for r in R]
    return split_of(R, "train"), split_of(R, "val"), split_of(R, "test")
end
# a random draw; the noise is drawn for x and both angles, so that these are the stored runs' draws
function random_draw(d)
    R = records_with_angles(1)
    pool = [r for r in R if r.split in ("train", "val")]
    length(pool) == 20 || error("pool of $(length(pool)) records")
    g = MersenneTwister(d)
    q = randperm(g, 20)
    tr = pool[q[1:(isodd(d) ? 16 : 14)]]
    va = pool[q[17:20]]
    s = [0.01 * rms_of(tr, c) for c in 1:3]
    noisy(r) = merge(r, (; Y = r.C .+ s .* randn(g, size(r.C)...)))
    return noisy.(tr), noisy.(va), split_of(R, "test")
end

# the two steps; the records carry x in row 1 and the first angle in row 2 of Y
function two_sensor_fit(tr, va; log = nothing)
    reading(r, c) = (; t = r.t, Y = r.Y[c:c, :], path = r.path)
    linear = F.identify_linear_part([reading(r, 2) for r in tr]; pairs = 0, real_words = 2)
    x = [reading(r, 1) for r in tr]
    xv = [reading(r, 1) for r in va]
    spec = F.TruncationSpec(; word_degree = 2, master_degree = 0, ladder = [2],
        rates = ComplexF64.(real.(linear.ρ)), search = :degree)
    fit = F.identify(x; low = x, high = x, validation = xv, pairs = 0, real_words = 0,
        sampling = :midpoint, spec, candidates = :spec, keep_rule = :raw,
        returned = :last, log)
    level = fit.levels[end]
    return (; model = fit.model, rates = sort(real.(linear.ρ); rev = true),
        terms = length(fit.model.blocks), kept = level.keep,
        validation_before = level.e_minus, validation_after = level.e_plus, linear_loss = linear.loss)
end
function error_on_x(m, r)
    (Y = F.simulate(m, r.path);
        Y === nothing ? Inf : norm(Y[1, :] .- r.C[1, :]) / norm(r.C[1, :]))
end

function main(; set = "thesis", draws = nothing, out = joinpath(@__DIR__, "out", "two_sensors_" *
                                                                                 set))
    set in ("thesis", "random") || error("set = thesis | random")
    draws = draws === nothing ? (set == "thesis" ? (1:3) : (1:30)) : draws
    OUT = mkpath(out)
    fresh = fresh_records()
    errors = []
    medians = []
    rates = []
    fits = []
    say(code_line())
    say(stamp(), " identify_two_sensors.jl set ",
        set, " draws ", collect(draws), " out ", OUT)
    for d in draws
        tr, va, te = set == "thesis" ? thesis_draw(d) : random_draw(d)
        s = @elapsed f = two_sensor_fit(tr, va)
        serialize(joinpath(OUT, "model_draw$d.jls"), f)
        push!(rates, (d, f.rates..., TRUE_RATES..., f.linear_loss))
        push!(fits,
            (d, length(tr), length(va), f.terms, Int(f.kept),
                f.validation_before, f.validation_after, s,
                join([r.name for r in tr], " "), join([r.name for r in va], " ")))
        for (tests, rs) in (("stored tests", te), ("fresh tests", fresh))
            e = [(r.name, r.cls, error_on_x(f.model, r)) for r in rs]
            append!(errors, [(tests, d, x...) for x in e])
            for c in unique(r.cls for r in te)
                v = [x[3] for x in e if x[2] == c]
                push!(medians, (tests, d, c, median(v), length(v)))
            end
        end
        say(stamp(),
            @sprintf(" draw %d: rates %.4f %.4f, %d terms%s; largest kind %.4f", d,
                f.rates...,
                f.terms,
                f.kept ? "" : " (REJECTED on the validation records)",
                maximum(m[4] for m in medians if m[2] == d)))
        head = ["swimmer, two sensors (x and the first joint's angle), set $set: rates from the angle, every term up to two letters at once, one solve; error on x, relative rms against the clean reading"]
        writecsv(
            joinpath(OUT, "errors.csv"), head, [
                "tests", "draw", "record", "kind", "error_x"], errors)
        writecsv(joinpath(OUT, "medians.csv"), head,
            ["tests", "draw", "kind", "median_error_x", "records"], medians)
        writecsv(joinpath(OUT, "rates.csv"),
            head,
            ["draw", "rate_1_per_T", "rate_2_per_T",
                "true_rate_1", "true_rate_2", "linear_loss"],
            rates)
        writecsv(joinpath(OUT, "fits.csv"),
            head,
            ["draw", "training_records", "validation_records",
                "terms", "kept", "validation_before",
                "validation_after", "fit_s", "training", "validation"],
            fits)
    end
    say(stamp(), " done")
    return OUT
end

function parse_args(args)
    kw = Dict{Symbol, Any}()
    for a in args
        k, v = split(a, "="; limit = 2)
        s = Symbol(k)
        kw[s] = s === :draws ?
                (occursin(":", v) ? (:)(parse.(Int, split(v, ":"))...) :
                 parse.(Int, split(v, ","))) : String(v)
    end
    return kw
end

abspath(PROGRAM_FILE) == @__FILE__() && main(; parse_args(ARGS)...)
