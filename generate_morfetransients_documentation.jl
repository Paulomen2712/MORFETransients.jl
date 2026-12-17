# generate_morfetransients_documentation.jl: the code-documentation page of MORFETransients.jl, in the look of MORFE.jl's.
#
# This file holds the configuration (modules, titles, repository) and includes the generate_documentation.jl beside it. The
# same file serves two websites:
#
#   - this package's own site: it writes documentation.html;
#   - MORFE.jl's site, as a companion page like MORFEFerrite.jl's: it writes morfetransients-documentation.html. It is the
#     companion when MORFE.jl's generate_morfeferrite_documentation.jl lies in the same folder.
#
# Run it with an environment that has MORFETransients and MORFETransientsWords, such as this package's docs/:
#
#   julia --project=docs -e 'using Pkg; Pkg.instantiate()'
#   julia --project=docs website/generate_morfetransients_documentation.jl
#
# and for MORFE.jl's site, from MORFE.jl's folder with MORFETransients.jl checked out beside or inside it:
#
#   julia --project=../MORFETransients.jl/docs website/generate_morfetransients_documentation.jl
#
# `pathof` makes the source links work in either layout. Beyond the two packages, the page needs only Julia's standard library.

using MORFETransients, MORFETransientsWords

const MORFETRANSIENTS_REPO_ROOT = normpath(joinpath(dirname(pathof(MORFETransients)), ".."))
const ON_MORFE_SITE = isfile(joinpath(@__DIR__, "generate_morfeferrite_documentation.jl"))

const MORFE_DOC_CONFIG = (
    package_name = "MORFETransients.jl",
    page_title = "Code Documentation — MORFETransients.jl",
    output_name = ON_MORFE_SITE ? "morfetransients-documentation.html" : "documentation.html",
    repo_root = MORFETRANSIENTS_REPO_ROOT,
    github_repo = "https://github.com/Paulomen2712/MORFETransients.jl",
    github_base = "https://github.com/Paulomen2712/MORFETransients.jl/blob/main",
    companion = ON_MORFE_SITE,
    description = "Reduced models of nonlinear structures under loads that change in time: impacts, recorded ground motions and random loads.",
    artwork = "core-manifold",
    modules = [
        (MORFETransients, "MORFETransients"),
        (MORFETransients.Drivers, "Drivers"),
        (MORFETransients.StochasticModel, "StochasticModel"),
        (MORFETransients.FullOrderReference, "FullOrderReference"),
        (MORFETransients.StochasticParametrisationMethod, "StochasticParametrisationMethod"),
        (MORFETransients.OnlineIntegration, "OnlineIntegration"),
        (MORFETransients.Validation, "Validation"),
        (MORFETransients.Identification, "Identification"),
        (MORFETransients.ResponseStatistics, "ResponseStatistics"),
        (MORFETransients.ExampleModels, "ExampleModels"),
        (MORFETransientsWords, "MORFETransientsWords"),
        (MORFETransientsWords.Words, "Words"),
        (MORFETransientsWords.StratonovichPolynomials, "StratonovichPolynomials"),
        (MORFETransientsWords.WordParametrisationMethod, "WordParametrisationMethod"),
        (MORFETransientsWords.WordIntegration, "WordIntegration"),
        (MORFETransientsWords.WordValidation, "WordValidation"),
        (MORFETransientsWords.ExperimentControls, "ExperimentControls"),
        (MORFETransientsWords.Evaluation, "Evaluation")
    ]
)

include("generate_documentation.jl")
