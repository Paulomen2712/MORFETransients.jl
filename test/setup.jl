# Build the package test environment (`julia --project=test test/runtests.jl`). The two
# local packages are `develop`ed by RELATIVE path so `test/Manifest.toml` carries no
# machine-specific prefix; the manifest stays untracked. `PRESERVE_ALL` keeps every
# already-resolved version. Sibling of `examples/setup.jl`.
using Pkg: Pkg
Pkg.activate(@__DIR__)
# Tiered rather than `PRESERVE_ALL`: see `examples/setup.jl` (a path package's version
# comes from its Project.toml, and MORFE `main` reset it).
cd(@__DIR__) do   # relative paths resolve against the working directory (see examples/setup.jl)
    Pkg.develop(Pkg.PackageSpec(path = joinpath("..", "..", "MORFE.jl"));
        preserve = Pkg.PRESERVE_TIERED_INSTALLED)
    Pkg.develop(Pkg.PackageSpec(path = joinpath("..")); preserve = Pkg.PRESERVE_TIERED_INSTALLED)
end
Pkg.instantiate()
Pkg.status()
