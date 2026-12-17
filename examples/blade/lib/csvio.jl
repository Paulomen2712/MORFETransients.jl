# csvio.jl — one CSV writer. Base Julia only, so it is unit-testable without the FEM stack.
#
# Every row is checked against the header length BEFORE anything is written, fields that need quoting are quoted,
# complex numbers are refused (write re/im columns), the file is written to a temporary name and moved into place, and the
# written file is read back and every line's column count compared with the header.
module CsvIO

export write_csv, read_csv, csvfield

function csvfield(x::AbstractString)
    (occursin(r"[,\"\n\r]", x) ? "\"" * replace(x, "\"" => "\"\"") * "\"" : String(x))
end
csvfield(x::Symbol) = csvfield(String(x))
csvfield(x::Bool) = x ? "true" : "false"
csvfield(x::Integer) = string(x)
function csvfield(x::AbstractFloat)
    isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Inf" : "-Inf") : repr(Float64(x))
end
csvfield(::Nothing) = "NA"
csvfield(::Missing) = "NA"
function csvfield(x::Complex)
    throw(ArgumentError("csvio: complex value $x — write its real and imaginary parts as two columns"))
end
csvfield(x) = throw(ArgumentError("csvio: no CSV representation for a $(typeof(x)) ($x)"))

"""split one CSV line into fields (RFC-4180 quoting)"""
function _split(line::AbstractString)
    out = String[]
    buf = IOBuffer()
    inq = false
    i = firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        if inq
            if c == '"'
                j = nextind(line, i)
                if j <= lastindex(line) && line[j] == '"'
                    write(buf, '"')
                    i = j
                else
                    inq = false
                end
            else
                write(buf, c)
            end
        elseif c == '"'
            inq = true
        elseif c == ','
            push!(out, String(take!(buf)))
        else
            write(buf, c)
        end
        i = nextind(line, i)
    end
    inq && throw(ArgumentError("csvio: unterminated quote in line: $line"))
    push!(out, String(take!(buf)))
    return out
end

"""read_csv(path) -> (header, rows::Vector{Vector{String}}); errors if any line's field count differs from the header's"""
function read_csv(path::AbstractString)
    lines = readlines(path)
    isempty(lines) && throw(ArgumentError("csvio: $path is empty"))
    header = _split(lines[1])
    rows = Vector{Vector{String}}(undef, length(lines) - 1)
    for (k, l) in enumerate(lines[2:end])
        r = _split(l)
        length(r) == length(header) || throw(ArgumentError(
            "csvio: $path line $(k + 1) has $(length(r)) fields, the header has $(length(header))"))
        rows[k] = r
    end
    return header, rows
end

"""
    write_csv(path, header, rows) -> number of data rows

`rows` is any iterable of rows; a row is a tuple or vector of fields. Every row must have `length(header)` fields (checked
before the file is touched). Written atomically (temporary file, then `mv`), then read back and its column counts checked.
"""
function write_csv(path::AbstractString, header, rows)
    h = [csvfield(String(x)) for x in header]
    length(unique(h)) == length(h) ||
        throw(ArgumentError("csvio: duplicate header names in $path: $h"))
    lines = String[join(h, ',')]
    for (k, row) in enumerate(rows)
        length(row) == length(h) || throw(ArgumentError(
            "csvio: $path row $k has $(length(row)) fields, the header has $(length(h)): $row"))
        push!(lines, join((csvfield(x) for x in row), ','))
    end
    tmp = path * ".tmp_" * string(getpid())
    open(tmp, "w") do io
        for l in lines
            println(io, l)
        end
    end
    mv(tmp, path; force = true)
    hh, rr = read_csv(path)
    hh == [String(x) for x in header] ||
        throw(ArgumentError("csvio: header of $path did not read back"))
    length(rr) == length(lines) - 1 ||
        throw(ArgumentError("csvio: $path read back $(length(rr)) rows, wrote $(length(lines) - 1)"))
    return length(rr)
end

end # module
