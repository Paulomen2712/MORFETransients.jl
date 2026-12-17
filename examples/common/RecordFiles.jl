# RecordFiles.jl: the readers of the stored identification records, shared by the identification examples (Chapters 7 and 8:
# the beam under the hammer; the beam over the electrode and the chains are not in the thesis). Data only: the records are read,
# never made here.
#   read_yA(path, split, cls)  the "yA" format: t, dX0, dX1.., y_A*, c_A*; row k of dX the increment over [t_k, t_{k+1}]
#   read_manifest_yA(folder)   every record of a folder's manifest.csv in that format
#   read_export(folder)        the export format (k, y.., c.., d0, d1..; row k the increments ending at reading k)
#   rec(r)                     the record as the package's fit reads it: (; t, Y, path)
# Each record: (; name, split, cls, t, Y (noisy readings), C (clean readings), path (the driving increments), start).
using LinearAlgebra, Printf, Statistics
using MORFETransients
const F = MORFETransients.Identification
say(x...) = (println(x...); flush(stdout))
const T0 = Ref(time())
stamp() = @sprintf("[%7.1f s]", time() - T0[])
function splitcsv(l)
    out = String[]
    cur = IOBuffer()
    q = false
    for c in l
        if c == '"'
            q = !q
        elseif c == ',' && !q
            push!(out, String(take!(cur)))
        else
            print(cur, c)
        end
    end
    push!(out, String(take!(cur)))
    return out
end
function table(p)
    ls = [l for l in readlines(p) if !startswith(l, "#") && !isempty(l)]
    hdr = splitcsv(ls[1])
    return hdr, [splitcsv(l) for l in ls[2:end]]
end
function col(hdr, rows, name)
    (i = findfirst(==(name), hdr); i === nothing && error("no column $name");
        [parse(Float64, r[i]) for r in rows])
end
# "yA" format: t, dX0, dX1.., y_A*, c_A*; dX row k = the increment over [t_k, t_{k+1}] (the last row unused)
function read_yA(p, split, cls)
    hdr, rows = table(p)
    nl = count(h -> startswith(h, "dX") && h != "dX0", hdr)
    ns = count(h -> startswith(h, "y_A"), hdr)
    t = col(hdr, rows, "t")
    h = col(hdr, rows, "dX0")[1]
    n = length(t) - 1
    U = reduce(vcat, [permutedims(col(hdr, rows, "dX$j")[1:n]) for j in 1:nl])
    Y = reduce(vcat, [permutedims(col(hdr, rows, "y_A$i")) for i in 1:ns])
    C = reduce(vcat, [permutedims(col(hdr, rows, "c_A$i")) for i in 1:ns])
    return (; name = basename(p)[1:(end - 4)], split, cls, t = collect(0:n) .* h,
        Y, C, path = vcat(fill(h, 1, n), U), start = 0)
end
# export format (k, y.., c.., d0, d1..; row k holds the increments ENDING at reading k, first row zeros) → forward increments
function read_export(D)
    hm, man = table(joinpath(D, "manifest.csv"))
    out = []
    for m in man
        r = Dict(zip(hm, m))
        hdr, rows = table(joinpath(D, r["file"]))
        ny = count(h -> occursin(r"^y\d+$", h), hdr)
        nl = count(h -> occursin(r"^d\d+$", h), hdr) - 1
        T = length(rows)
        d0 = col(hdr, rows, "d0")
        h = median(d0[2:end])
        U = reduce(vcat, [permutedims(col(hdr, rows, "d$l")[2:end]) for l in 1:nl])
        Y = reduce(vcat, [permutedims(col(hdr, rows, "y$i")) for i in 1:ny])
        C = reduce(vcat, [permutedims(col(hdr, rows, "c$i")) for i in 1:ny])
        start = parse(Int, isempty(get(r, "q", "")) ? "0" : r["q"]) +
                parse(Int, isempty(get(r, "kstart", "")) ? "0" : r["kstart"])
        cls = r["split"] == "test" ? r["class"] : r["split"]
        push!(out,
            (; name = r["name"], split = r["split"], cls, t = collect(0:(T - 1)) .* h,
                Y, C, path = vcat(fill(h, 1, T - 1), U), start))
    end
    return out
end
function read_manifest_yA(D)
    hm, man = table(joinpath(D, "manifest.csv"))
    return [read_yA(joinpath(D, Dict(zip(hm, m))["file"]),
                Dict(zip(hm, m))["split"], Dict(zip(hm, m))["class"]) for m in man]
end
rec(r) = (; t = r.t, Y = r.Y, path = r.path)

code_line() = "# code: MORFETransients.jl"
function writecsv(path, header_lines, cols, rows)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        println(io, code_line())
        for l in header_lines
            println(io, "# ", l)
        end
        println(io, join(cols, ","))
        for r in rows
            println(io,
                join(
                    [x isa AbstractString ? (occursin(',', x) ? "\"$x\"" : x) : string(x)
                     for x in r], ","))
        end
    end
    mv(tmp, path; force = true)
end
