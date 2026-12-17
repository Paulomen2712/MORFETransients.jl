# Builds the documentation website into docs/build.
#     julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#     julia --project=docs docs/make.jl
# The pages are in docs/src: the home page, getting started, the tutorials (one per walkthrough of examples/), the how-to pages,
# the method on one page, the plain-words library and the reference grouped by task. The tutorials state the numbers their
# walkthroughs print; docs/check_tutorials.jl runs them and compares (it needs the examples' environment and the data bundle,
# the website does not).
using Documenter, MORFETransients, MORFETransientsWords

# The repository: https://github.com/Paulomen2712/MORFETransients.jl. In a git checkout of it (as on GitHub) the pages link to
# their sources there; in a copy without git Documenter cannot place the files in a repository, so it builds without source links.
const IN_GIT = isdir(joinpath(@__DIR__, "..", ".git"))

const tutorials = [
    "The examples" => "tutorials/index.md",
    "Building a model with loads" => "tutorials/model_with_loads.md",
    "From a mesh to a reduced model under an impact" => "tutorials/clamped_beam.md",
    "Two masses" => "tutorials/two_masses.md",
    "Car on a rough road" => "tutorials/car.md",
    "Shallow arch" => "tutorials/arch.md",
    "Television tower" => "tutorials/tower.md",
    "Turbine blade" => "tutorials/blade.md",
    "Swimmer (identification)" => "tutorials/swimmer.md",
    "Hammer beam (identification)" => "tutorials/hammer_beam.md",
    "Tower (identification)" => "tutorials/tower_identification.md",
    "Mean and variance of a chain (random load)" => "tutorials/chain_moments.md",
]

makedocs(; sitename = "MORFETransients.jl",
    modules = [MORFETransients, MORFETransientsWords],
    repo = IN_GIT ? Documenter.Remotes.GitHub("Paulomen2712", "MORFETransients.jl") : "",
    remotes = IN_GIT ? Dict() : nothing,
    checkdocs = :exports,
    warnonly = [:cross_references, :missing_docs],
    format = Documenter.HTML(; prettyurls = false, mathengine = Documenter.KaTeX(),
        size_threshold = 400_000, assets = ["assets/morfe.css"]),
    pages = [
        "Home" => "index.md",
        "Getting started" => "tutorials/getting_started.md",
        "The method" => "method.md",
        "Tutorials" => tutorials,
        "How-to" => [
            "Coming from MORFE.jl" => "howto/from_morfe.md",
            "Which function for which task" => "howto/index.md",
            "Choosing masters, kept slaves and orders" => "howto/choosing.md",
            "What goes wrong and why" => "howto/troubles.md",
        ],
        "The plain-words library: a walkthrough" => "tutorials/plain_words.md",
        "Reference" => [
            "Model and loads" => "reference/model.md",
            "Building the reduced model" => "reference/build.md",
            "Running the reduced model" => "reference/run.md",
            "The full model as reference" => "reference/full_model.md",
            "Statistics" => "reference/statistics.md",
            "Identification" => "reference/identification.md",
            "The plain-words library" => "reference/words.md",
            "Modules" => "reference/modules.md",
            "Glossary" => "reference/glossary.md",
            "Index of names" => "api.md",
        ],
        "Publications" => "publications.md",
    ])

# On GitHub the workflow .github/workflows/Documentation.yml uploads docs/build to GitHub Pages.
