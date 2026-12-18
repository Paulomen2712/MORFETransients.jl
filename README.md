# MORFETransients.jl

<p align="center"><img src="website/assets/readme/two_masses_live.gif" width="32%"> <img src="website/assets/readme/blade_mode.gif" width="32%"> <img src="website/assets/readme/tower_earthquake.gif" width="32%"></p>
<p align="center"><em>Two masses, a turbine blade and a television tower under an earthquake, from the tutorials of the <a href="https://paulomen2712.github.io/MORFETransients.jl/">website</a>.</em></p>

**Website:** [paulomen2712.github.io/MORFETransients.jl](https://paulomen2712.github.io/MORFETransients.jl/), with the tutorials, the
method and the code documentation.

[MORFE.jl](https://github.com/MORFEproject/MORFE.jl) builds reduced models of nonlinear structures. This package adds loads that change in
time: forces and loads that multiply the state, smooth, random, or as short as an impact. You keep your MORFE.jl model and calls, and pass
the loads as one more argument.

A structure M ẍ + C ẋ + K x = f(x, ẋ) + loads is followed by a few master modes. The other modes, the slaves, are not dropped:
the parametrisation gives them as a function of the masters and of the loads. The coefficients come from linear systems on the
structure's own matrices (the cohomological equations), one per term, and no simulation of the full model is needed. The loads
enter the slaves through convolutions with the modes' decaying oscillations; online they are first-order filters integrated
beside the masters. One build serves every history of the load that acts at the same place. Without loads the package gives MORFE.jl's
parametrisation W and reduced dynamics R, coefficient by coefficient; a test holds this to 1e-12. A second part of the package
identifies a model of the same form from measured records, where no equations are at hand. The method is Chapters 3 and 4 of the
thesis, the identification Chapter 7.

## Install

The package needs Julia 1.11 or later; it is tested with Julia 1.12 (1.12.7), and its examples come with package versions for 1.12
(`examples/setup.jl` also ran on Julia 1.13.5). It stands
on [MORFE.jl](https://github.com/MORFEproject/MORFE.jl), which is in Julia's package registry, and was tested with MORFE.jl 0.2.1 (its
tag `v0.2.1`). This package is not registered: add it by its address.

```julia
using Pkg
Pkg.add(name = "MORFE", version = "0.2.1")
Pkg.add(url = "https://github.com/Paulomen2712/MORFETransients.jl", rev = "main")
```

For the examples, clone the repository and run its setup script:

```
git clone https://github.com/Paulomen2712/MORFETransients.jl
cd MORFETransients.jl
julia examples/setup.jl
```

The script installs the packages of the examples at the versions they were tested with, compiles them, and lists the
walkthroughs with their run times. It takes ten to twenty minutes on a laptop of 2019, most of it compiling, and 0.5 GB of disk. It adds
[MORFEFerrite.jl](https://github.com/MORFEproject/MORFEFerrite.jl), the finite element operators of the mesh examples, at its
commit `b161865`. With `--data` it also downloads the examples' stored data.

By hand, the same as the script, and the environment of the tests:

```
julia --project=examples -e "using Pkg; Pkg.instantiate()"
julia --project=test -e "using Pkg; Pkg.instantiate()"
```

## The smallest example

Two unit masses, each tied to the ground and to the other by springs and dampers, a cubic spring and a pulse on the first. The
in-phase mode is the master, the out-of-phase mode the slave. The first three calls are MORFE.jl's.

```julia
using MORFE, MORFETransients, LinearAlgebra
K = [2.0 -1.0; -1.0 2.0]; C = [0.06 -0.04; -0.04 0.06]; M = Matrix(1.0I, 2, 2)
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false)     # the cubic spring on mass 1
model = NthOrderModel((K, C, M), (cubic,))
spectral = SpectralData(model, spectrum(model); master = master_by_sorting(2))       # the first pair of modes is the master

force = Load([1.0, 0.0])                                                             # the load acts on mass 1
reduced = parametrise(model, spectral, 5, [force]; joint_order = 3)                  # MORFE.jl's call, and the loads
pulse(t) = t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0
run = integrate_product(reduced, pulse, (0.0, 20.0); dt = 0.01)                      # run.obs: the displacements, run.t: the times
println("largest displacements: ", round.(maximum(abs, run.obs; dims = 2)[:]; digits = 4))
```

It prints `largest displacements: [0.1251, 0.1261]`. The equations themselves, integrated with a fine step, give 0.1252 and 0.1261; over the
whole record the relative error is 9.0e-4.

The result can be read like MORFE.jl's:

```julia
reduced                                   # at the prompt: the masters, the kept slaves, the orders, the number of convolutions
R = reduced_dynamics(reduced, spectral)   # the R of MORFE.jl's parametrise(model, spectral, 5), in MORFE.jl's own type
MORFE.evaluate(R.poly, ComplexF64[0.1, 0.1])
load_terms(reduced)                       # the terms that carry the loads, as a table
```

`parametrisation(reduced, spectral)` gives MORFE.jl's `Parametrisation` W of a build made with `fields = true`. The site's page "Coming from MORFE.jl"
(in `website/`) sets the calls of the two packages side by side.

## From a mesh

With [MORFEFerrite.jl](https://github.com/MORFEproject/MORFEFerrite.jl) the structure comes from a mesh, and a load or a sensor is named by its place:

```julia
using MORFE, MORFEFerrite, Ferrite, MORFETransients
using MORFEFerrite.StructuralSVK: mechanical_model, SVKMaterial, RayleighDamping
beam = mechanical_model("examples/clamped_beam/clamped_clamped_beam.msh"; material = SVKMaterial(E = 160e3, ν = 0.22, ρ = 2.32e-3),
    damping = RayleighDamping(α = 0.01, β = 0.002), dirichlet = "Dirichlet")
(; model, spectral) = build_model(beam; master = [1], nev = 16)
place = (; at = 289, direction = :y)                                 # the node at midspan; also the name of a surface, or a point
reduced = parametrise(model, spectral, 5, [Load(beam; place...)]; joint_order = 3, sensors = sensors(beam; place...))
```

`examples/clamped_beam/walkthrough.jl` is this, on MORFE.jl's clamped beam, against the full model.

## Without a MORFE.jl model

The matrices and the forces can also be given directly. Two conventions differ from MORFE.jl's: the matrices come in the order **M, C, K**,
and the nonlinear forces stand on the **left-hand side** of M ẍ + C ẋ + K x + f₂ + f₃ = loads.

```julia
using MORFETransients, LinearAlgebra, SparseArrays
M = sparse(1.0I, 2, 2); C = sparse([0.06 -0.04; -0.04 0.06]); K = sparse([2.0 -1.0; -1.0 2.0])
f2(u, v) = zeros(ComplexF64, 2)                                     # no quadratic force
f3(u, v, w) = ComplexF64[u[1] * v[1] * w[1], 0]                     # the cubic spring on mass 1
structure = SparseModelOperators(M, C, K; force2 = f2, force3 = f3, load = [Load([1.0, 0.0])], sensors = Matrix(1.0I, 2, 2))
modes = eigen(Symmetric(Matrix(K)), Symmetric(Matrix(M))).vectors
master, slave = spectral_pair(structure, modes[:, 1]), spectral_pair(structure, modes[:, 2])
reduced = parametrise(structure, master, [slave]; master_order = 5, joint_order = 3, max_load_letters = 2)
```

It is the same reduced model as above.

## Walkthroughs

Each is one commented script, made to be read from top to bottom. It builds the model, runs it under a load and compares the
result with the full model or with the measured record. `examples/README.md` has the run times and the data each one needs;
the tutorial pages in `website/tutorials/` show each with its figures.

| script | in one line | page |
|:--|:--|:--|
| `examples/two_masses/walkthrough.jl` | the method on the smallest structure, with a force and a load on a spring | [tutorial](website/tutorials/two_masses.html) |
| `examples/car/walkthrough.jl` | a quarter car on a rough road, fifty roads | [tutorial](website/tutorials/car.html) |
| `examples/clamped_beam/walkthrough.jl` | from a mesh to a reduced model: MORFE.jl's clamped beam struck by a hammer | |
| `examples/arch/walkthrough.jl` | a shallow arch under short pulses, three master pairs | [tutorial](website/tutorials/arch.html) |
| `examples/tower/walkthrough.jl` | a television tower under a recorded earthquake, horizontal and vertical motion together | [tutorial](website/tutorials/tower.html) |
| `examples/blade/walkthrough.jl` | a turbine blade under pulses, one build for many loads | [tutorial](website/tutorials/blade.html) |
| `examples/swimmer/walkthrough.jl` | identification: a swimmer of three links seen by two sensors | [tutorial](website/tutorials/swimmer.html) |
| `examples/hammer_beam/walkthrough.jl` | identification: a beam struck by a hammer, from its velocity records | [tutorial](website/tutorials/hammer_beam.html) |
| `examples/tower/walkthrough_identification.jl` | identification: the tower from records of earthquakes | [tutorial](website/tutorials/tower_identification.html) |
| `examples/chains/walkthrough.jl` | the mean and the variance of a chain of six masses under a random load, without sampling | [tutorial](website/tutorials/chain_moments.html) |

Run one with `julia --project=examples examples/two_masses/walkthrough.jl`.

## The data

The two masses, the car, the clamped beam and the chain need no stored data. The other six walkthroughs read stored runs of the full models, meshes,
records and stored builds (a download of 27 MB, 92 MB unpacked), which are too large for the repository. Julia downloads them by
itself the first time a walkthrough asks for them, checks them against their hash and keeps them for later runs. To use a copy of your own, unpack it into
`examples/data`, or set the environment variable `MORFE_THESIS_DATA` to its folder. `examples/data_files.txt` lists the files each
walkthrough reads; the bundle's `MANIFEST.md` gives each file's size, checksum and the script that made it, and its `THIRD_PARTY.md`
the records of others it contains (the Hector Mine earthquake record of the USGS and four ground motions of Zhong and
Christopoulos, CC0) with their terms.

## The plain-words package

`lib/MORFETransientsWords` is the method before its last step: the response as a series of iterated integrals of the loads and of time, the
words. It is the form to check a coefficient by hand or to compare with the literature, not the form to compute with on a
structure. Its three examples say why (`time_letters.jl`) and compare with two papers (`roberts.jl`, Xu and Roberts 1996;
`lyons.jl`, Lyons 2014). Run one with `julia --project=test lib/MORFETransientsWords/examples/time_letters.jl`.

## What comes from MORFE.jl

| from | what |
|:--|:--|
| MORFE.jl | the model of any order in time and its nonlinear terms, the sets of monomials, the eigenvalue problem and the spectral data, the interface to finite element terms, the types of W and R |
| MORFEFerrite.jl | the mesh, the assembled model and its supports, the finite element terms |
| this package | the loads, the choice of the kept slaves, the terms that carry the loads and their convolutions, the run in time, the identification |

Without loads the result is MORFE.jl's: the test "Without loads the package gives MORFE.jl's W and R" compares every coefficient of both to 1e-12.

## Tests

`julia --project=test test/runtests.jl` runs the package's tests (1272 tests, about fourteen minutes on one thread of a laptop
of 2019, compilation included), with `slow`, `fit` or `results` at the end for the files on request.
`julia --project=test lib/MORFETransientsWords/test/runtests.jl` runs those of the plain-words package (3418 tests, about
eight minutes). One of them is marked as broken, and the summary counts it apart.
`FEM_GATES=1 julia --project=examples test/runtests.jl` adds the comparisons on meshes, such as the arch against MORFE.jl's own
finite element model (1298 tests, about seventeen minutes). One of them is marked as broken: MORFE.jl 0.2.1 defines one of the
compared errors differently.

## Versions

The thesis's numbers were made with MORFE.jl 0.1.0 at commit 9b250ca and MORFEFerrite.jl at commit 98e07fb. This release runs on
MORFE.jl 0.2.1 and MORFEFerrite.jl at commit b161865, and gives the walkthroughs' numbers again to every digit they print, with
one exception: the blade's relative error with its model built anew (`build=yes`) is 0.0016826 in place of 0.0016825 (the thesis
prints 0.0017); with the stored build it is 0.0016825.

## Licence

MIT (`LICENSE`).
