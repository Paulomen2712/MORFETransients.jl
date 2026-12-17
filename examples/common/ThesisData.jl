# ThesisData.jl: where the stored data of the examples are. The records, meshes, stored builds and stored full-model runs are too
# large for the repository; they come as one data bundle with the examples' names in it (tower/, blade/, ...), and these functions
# find them.
#
#   thesis_data("tower", "fixtures", ...)   the path of a stored file or folder
#   need_thesis_data(@__FILE__)             at the top of a walkthrough that reads stored data: makes sure they are there
#
# The bundle is looked for in this order:
#   1. the folder named by the environment variable MORFE_THESIS_DATA, if it is set;
#   2. examples/data/ of the repository, if it exists;
#   3. the artifact `morfetransients_data` of examples/Artifacts.toml: Julia downloads it the first time a script asks for it,
#      checks it against its hash and keeps it in the depot for every later run.
# The files each walkthrough reads are listed in examples/data_files.txt.
using LazyArtifacts

const THESIS_DATA_DEFAULT = normpath(joinpath(@__DIR__, "..", "data"))
const THESIS_DATA_ARTIFACTS = normpath(joinpath(@__DIR__, "..", "Artifacts.toml"))
const THESIS_DATA_ROOT = Ref("")                                          # found at the first use

# the artifact's folder, downloaded if it is not in the depot yet; stops with one sentence if the download fails
function downloaded_thesis_data()
    try
        return artifact"morfetransients_data"
    catch e
        url = only(artifact_meta("morfetransients_data", THESIS_DATA_ARTIFACTS)["download"])["url"]
        println(stderr, "The examples' stored data could not be downloaded (", first(split(sprint(showerror, e), '\n')),
            "): download $url by hand, unpack it into $THESIS_DATA_DEFAULT and run the script again.")
        exit(1)
    end
end

function thesis_data_root()
    if isempty(THESIS_DATA_ROOT[])
        named = get(ENV, "MORFE_THESIS_DATA", "")
        THESIS_DATA_ROOT[] = !isempty(named) ? named :
                             isdir(THESIS_DATA_DEFAULT) ? THESIS_DATA_DEFAULT : downloaded_thesis_data()
    end
    return THESIS_DATA_ROOT[]
end
thesis_data(parts...) = joinpath(thesis_data_root(), parts...)

function need_thesis_data(file::AbstractString)
    walkthrough = basename(dirname(file)) * "/" * basename(file)           # e.g. tower/walkthrough.jl
    for line in eachline(joinpath(@__DIR__, "..", "data_files.txt"))
        (isempty(strip(line)) || startswith(line, "#")) && continue
        name, rel = split(line, ' '; limit = 2)
        name == walkthrough || continue
        isfile(thesis_data(split(rel, '/')...)) && continue
        println(stderr, "The stored file $rel is not in $(thesis_data_root()): the walkthrough uses the downloaded data instead.")
        THESIS_DATA_ROOT[] = downloaded_thesis_data()
        break
    end
end
