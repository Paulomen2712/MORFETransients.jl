# setup.jl: prepares the examples. From the top folder of the repository:
#
#     julia examples/setup.jl            installs the packages of the examples and compiles them
#     julia examples/setup.jl --data     the same, and downloads the examples' stored data now (27 MB)
#
# Without --data, a walkthrough that reads stored data downloads them itself at its first run. The setup is needed once; running it
# again does no harm.
using Pkg

unknown = setdiff(ARGS, ["--data"])
isempty(unknown) || (println(stderr, "setup.jl knows one option, --data; it got ", join(unknown, " ")); exit(1))

# The packages at the versions the examples were tested with: examples/Manifest.toml, written by Julia 1.12.
Pkg.activate(@__DIR__)
if (VERSION.major, VERSION.minor) != (1, 12)
    println("The examples were tested with Julia 1.12 and this is Julia $VERSION: the package versions are resolved again.")
    # a new Julia installation has no registry yet, and resolve, unlike instantiate, does not install one
    isempty(Pkg.Registry.reachable_registries()) && Pkg.Registry.add("General")
    Pkg.resolve()
end
Pkg.instantiate()
Pkg.precompile()

include(joinpath(@__DIR__, "common", "ThesisData.jl"))
"--data" in ARGS && println("stored data: ", thesis_data_root())
data_here = !isempty(get(ENV, "MORFE_THESIS_DATA", "")) || isdir(THESIS_DATA_DEFAULT) ||
            artifact_exists(artifact_hash("morfetransients_data", THESIS_DATA_ARTIFACTS))

# (walkthrough, its run time once the packages are compiled, whether it reads stored data)
walkthroughs = [
    ("two_masses/walkthrough.jl", "20 s", false),
    ("clamped_beam/walkthrough.jl", "2 min", false),
    ("car/walkthrough.jl", "2.5 min", false),
    ("chains/walkthrough.jl", "1 min", false),
    ("tower/walkthrough.jl", "70 s", true),
    ("hammer_beam/walkthrough.jl", "2 min", true),
    ("arch/walkthrough.jl", "2.5 min", true),
    ("blade/walkthrough.jl", "70 s", true),
    ("swimmer/walkthrough.jl", "50 s", true),
    ("tower/walkthrough_identification.jl", "1.5 min", true)]
println("\nReady. Each walkthrough runs with  julia --project=examples examples/<name>\n")
for (name, time, stored) in walkthroughs
    note = !stored ? "needs no data" : data_here ? "its data are here" : "downloads the stored data first (27 MB, once)"
    println("  ", rpad(name, 37), rpad("about " * time, 15), note)
end
