# low_record_linear.jl (tower): the linear model of the low records of Section 8.2, one of the two linear models the fit is compared
# with (the other, the linear model of all records, is identify.jl with masters = 0). Step 2 of Chapter 7 alone: the third of the training
# records of lowest peak, the number of pairs from 0 to 8 chosen on the validation records (a larger number is taken if the keep rule of
# the package accepts it), no refinement on all records. The draws are those of common/IdentifyDeclaredMasters.jl.
#
#   main(; draws = 1:10, out = joinpath(@__DIR__, "out", "low_linear"))
#     writes linear_low_d<d>.jls (model, weights, pairs, scores), classes.csv; a stored draw is read, not made again
#
# From Git Bash: julia --project="$EX" low_record_linear.jl draws=1:10
include(joinpath(@__DIR__, "identification_records.jl"))
include(joinpath(@__DIR__, "..", "common", "IdentifyDeclaredMasters.jl"))

# the walk over the number of pairs of the package's identify (its step 0), then the linear fit at that number
function low_record_linear(ctx, d)
    tr, va = the_draw(ctx, d)
    S = F.sensor_weights(rec.(tr))
    h = tr[1].t[2] - tr[1].t[1]
    pk = [maximum(abs.(r.Y .* S)) for r in tr]
    low = rec.([r for (r, p) in zip(tr, pk) if p <= quantile(pk, 1 / 3)])
    val = rec.(va)
    losses(l) = F.record_losses(F._linear_model(l, h, SAMPLING), val; sensor_weights = S)
    chosen = 0
    best = nothing
    current = losses((; λ = ComplexF64[], A = zeros(ComplexF64, 1, 0, 1)))     # starts at the model that reads zero
    for p in 0:8
        # a failed identification at p pairs is skipped, but its error is printed, and an
        # interrupt or a programming error stops the script instead of reading as "no linear model is accepted"
        l = try
            F.identify_linear_part(low; pairs = p, sensor_weights = S, sampling = SAMPLING,
                real_words = 2, direct = Int[], bound = :reject)
        catch e
            e isa Union{InterruptException, MethodError, UndefVarError, BoundsError} && rethrow()
            say("draw $d, p = $p: the linear identification failed and is skipped: ", sprint(showerror, e))
            nothing
        end
        l === nothing && continue
        e = losses(l)
        if all(isfinite, e) && F.keep_block(current, e; rule = :raw).keep
            chosen = p
            current = e
            best = l
        end
    end
    best === nothing && error("draw $d: no linear model is accepted")
    return (;
        model = F._from_linear(
            best, Int[], h; gauge = 1, substeps = 4, sampling = SAMPLING),
        weights = S,
        pairs = chosen)
end

function main(; draws = 1:10, out = joinpath(@__DIR__, "out", "low_linear"))
    say(code_line())
    r = tower_records()
    ctx = fit_context("tower", r.records; r.strong, r.aside, out)
    rows = []
    for d in draws
        f = joinpath(ctx.out, "linear_low_d$d.jls")
        if !isfile(f)
            s = low_record_linear(ctx, d)
            serialize(f, merge(s, (; scores = score(ctx, s.model, s.weights))))
        end
        s = deserialize(f)
        for x in s.scores
            push!(rows, ("linear model of the low records", d, x..., Int(isfinite(x[3]))))
        end
        say(stamp(), " draw $d: ", s.pairs, " pairs; ",
            join([@sprintf("%s %.4g", x[1], x[3]) for x in s.scores], "; "))
        writecsv(joinpath(ctx.out, "classes.csv"),
            ["tower, linear model of the low records (low_record_linear.jl); err = test_error vs clean, free run from rest"],
            ["model", "draw", "record", "cls", "err", "bounded"],
            rows)
    end
    say(stamp(), " done")
end

function parse_draws(v)
    occursin(":", v) ? (:)(parse.(Int, split(v, ":"))...) : parse.(Int, split(v, ","))
end
abspath(PROGRAM_FILE) == @__FILE__() && main(;
    Dict(Symbol(k) => (k == "draws" ? parse_draws(v) : String(v))
for (k, v) in (split(a, "="; limit = 2) for a in ARGS))...)
