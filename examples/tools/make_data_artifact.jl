# make_data_artifact.jl: packs the examples' stored data into the file a release carries, and writes examples/Artifacts.toml, which
# tells Julia where that file is and what its hashes are. Only a maintainer runs it, when the data or their address change:
#
#     julia examples/tools/make_data_artifact.jl <data folder> <output folder> [file name]
#
# The data folder has arch/, blade/, hammer_beam/, swimmer/, tower/, MANIFEST.md and THIRD_PARTY.md at its top. The script
#   1. copies it into an artifact of the Julia depot and checks every file against the SHA-256 that MANIFEST.md gives;
#   2. writes <output folder>/<file name>, the file to upload to the release;
#   3. writes examples/Artifacts.toml with the address below, the tree hash and the file's SHA-256.
# With the same data and a new address only, run it again: the tree hash stays, the file's SHA-256 may change with the packing, so
# upload the file that this run wrote.
using Pkg.Artifacts, SHA

# The address of the release that carries the data. If the repository moves, change the owner here and run the script again.
const OWNER = "Paulomen2712"
const TAG = "data-v1"
const FILE = "morfetransients-data-v1.tar.gz"
const NAME = "morfetransients_data"
address(file) = "https://github.com/$OWNER/MORFETransients.jl/releases/download/$TAG/$file"

# the rows "| `file` | bytes | `sha256` | ..." of MANIFEST.md
function manifest_rows(file)
    rows = Dict{String, String}()
    for line in eachline(file)
        m = match(r"^\| `([^`]+)` \| \d+ \| `([0-9a-f]{64})` \|", line)
        m === nothing || (rows[m[1]] = m[2])
    end
    return rows
end

# every data file against MANIFEST.md, and no file that it does not list
function check_files(dir)
    rows = manifest_rows(joinpath(dir, "MANIFEST.md"))
    isempty(rows) && error("MANIFEST.md lists no file")
    wrong = [f for (f, h) in rows if !isfile(joinpath(dir, f)) || bytes2hex(open(sha256, joinpath(dir, f))) != h]
    present = [replace(relpath(joinpath(d, f), dir), '\\' => '/') for (d, _, fs) in walkdir(dir) for f in fs]
    extra = setdiff(present, keys(rows), ["MANIFEST.md", "THIRD_PARTY.md"])
    isempty(wrong) || error("files missing or different from MANIFEST.md: ", join(sort(wrong), ", "))
    isempty(extra) || error("files that MANIFEST.md does not list: ", join(sort(extra), ", "))
    println(length(rows), " files match their SHA-256 in MANIFEST.md; ", length(present), " files in all")
end

function main(data, out, file)
    tree = create_artifact() do dir
        for entry in readdir(data)
            cp(joinpath(data, entry), joinpath(dir, entry))
        end
        for (d, _, fs) in walkdir(dir), f in fs                   # the tree hash contains the executable bit: no file has it
            chmod(joinpath(d, f), 0o644)
        end
    end
    check_files(artifact_path(tree))
    println("top of the artifact: ", join(readdir(artifact_path(tree)), ", "))
    mkpath(out)
    tarball = joinpath(out, file)
    sha = archive_artifact(tree, tarball)
    toml = normpath(joinpath(@__DIR__, "..", "Artifacts.toml"))
    bind_artifact!(toml, NAME, tree; download_info = [(address(file), sha)], lazy = true, force = true)
    println("written ", tarball, " (", round(filesize(tarball) / 1e6; digits = 1), " MB), sha256 ", sha)
    println("written ", toml, ", tree hash ", tree)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (2, 3) || error("usage: julia examples/tools/make_data_artifact.jl <data folder> <output folder> [file name]")
    main(ARGS[1], ARGS[2], length(ARGS) == 3 ? ARGS[3] : FILE)
end
