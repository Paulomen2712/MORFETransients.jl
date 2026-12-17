# Getting started


This page installs the package and runs its smallest example, then says where to go next. The first use of the
package on a machine compiles it first: the example took about two minutes (116 s) on a laptop of 2019.

```@raw html
<!-- source: 116 s: an install from nothing -->
```

## Install

The package needs Julia 1.11 or later; it is tested with Julia 1.12, and its examples come with package versions for 1.12.
[MORFE.jl](https://github.com/MORFEproject/MORFE.jl), on which it depends, is in Julia's package registry; version 0.2.1 (its tag
`v0.2.1`) is the one this package was tested with. This package is not registered: add it by its address.

```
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
walkthroughs with their run times. It takes about ten minutes on a laptop of 2019 and 0.5 GB of disk. Among the packages is
[MORFEFerrite.jl](https://github.com/MORFEproject/MORFEFerrite.jl), the finite element operators of the mesh examples. By hand,
the same is `julia --project=examples -e "using Pkg; Pkg.instantiate()"`.

The examples on a mesh and the identification examples read stored data (a download of 27 MB, 92 MB unpacked), which are not in the
repository. Julia downloads them by itself the first time a walkthrough asks for them, and keeps them; `julia examples/setup.jl --data` downloads them during the
setup. To use a copy of your own, unpack it into `examples/data`, or set the environment variable `MORFE_THESIS_DATA` to its folder.
The two masses, the car, the clamped beam, the chain and the getting-started example need no stored data.

## The smallest example

Two unit masses, each tied to the ground and to the other by springs and dampers, a cubic spring on the first mass and a force pulse
on the first mass:

```math
\begin{aligned}
\ddot x_1 + 0.06\,\dot x_1 - 0.04\,\dot x_2 + 2x_1 - x_2 + x_1^3 &= f(t)\\
\ddot x_2 - 0.04\,\dot x_1 + 0.06\,\dot x_2 - x_1 + 2x_2 &= 0
\end{aligned}
```

The first three calls are [MORFE.jl](https://github.com/MORFEproject/MORFE.jl)'s: the model, its modes, and the in-phase pair as the master. Then
comes the load, and `parametrise` with the load as one more argument. The package keeps the out-of-phase mode as a slave. The code runs in any environment that
has the two packages: your own after the two `Pkg.add` lines, or the examples' environment (`julia --project=examples` from the repository's top folder).

```julia
using MORFE, MORFETransients, LinearAlgebra
K = [2.0 -1.0; -1.0 2.0]; C = [0.06 -0.04; -0.04 0.06]; M = Matrix(1.0I, 2, 2)
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false)     # the cubic spring on mass 1
model = NthOrderModel((K, C, M), (cubic,))
spectral = SpectralData(model, spectrum(model); master = master_by_sorting(2))       # the first pair of modes is the master

force = Load([1.0, 0.0])                                                             # the load acts on mass 1
reduced = parametrise(model, spectral, 5, [force]; joint_order = 3)                  # MORFE.jl's call, and the loads
pulse(t) = t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0
run = integrate_product(reduced, pulse, (0.0, 20.0); dt = 0.01)                      # run.obs: the displacements
println("largest displacements: ", round.(maximum(abs, run.obs; dims = 2)[:]; digits = 4))
```

What each line gives:

| call | returns |
|:--|:--|
| `NthOrderModel((K, C, M), (cubic,))` | MORFE.jl's model: the matrices, and the nonlinear forces on the right-hand side |
| `SpectralData(model, spectrum(model); master)` | MORFE.jl's modes, with the masters you choose |
| `Load(g)` | one load: the force vector ``g`` that a unit load puts on the structure |
| `parametrise(model, spectral, 5, [force]; joint_order = 3)` | the reduced model: order five in the masters, three in the terms with loads |
| `integrate_product(reduced, pulse, (0.0, 20.0); dt)` | a named tuple: the times `t`, the sensors `obs` (one row per sensor, one column per time) and the master coordinates `Z` |

With several loads, `pulse` returns one value for each. A structure can also be given without a MORFE.jl model, by its matrices and two functions: see
[Coming from MORFE.jl](../howto/from_morfe.md), last section, and the [two masses tutorial](two_masses.md).

## What it prints

```text
largest displacements: [0.1251, 0.1261]
```

The two equations themselves, integrated with a fine step, give 0.1252 and 0.1261. Over the whole record the relative error is
9.0e-4. The [two masses tutorial](two_masses.md) compares the build with the usual reduced model, in which the load acts on the
master alone, and shows what that model misses.

## Where to go next

- [Building a model with loads](model_with_loads.md): this example step by step, with a second load that changes a spring.
- [Coming from MORFE.jl](../howto/from_morfe.md): the calls of the two packages side by side.
- [From a mesh to a reduced model under an impact](clamped_beam.md): the same calls on a finite element mesh.
- [The method on one page](../method.md): what the build computes, in the words of a structural engineer.
- [The examples](index.md): every example page with its picture, level, thesis section and run time.
- [The two masses](two_masses.md): the same structure with a load that multiplies the state, against the full model.
- [How to choose masters, kept slaves and orders](../howto/choosing.md).
- The walkthroughs on meshes: the [car](car.md), the [arch](arch.md), the [tower](tower.md) and the [blade](blade.md).
- The identification from records: the [swimmer](swimmer.md), the [hammer beam](hammer_beam.md) and the
  [tower](tower_identification.md).
- A random load: the [mean and variance of a chain](chain_moments.md), from the words and from sampled paths.
- [The plain-words library](plain_words.md): the series in iterated integrals before its time letters are summed.

## To change

- **Another load history.** Replace `pulse` and run `integrate_product` again. The build does not change.
- **A load at another place.** `Load([0.0, 1.0])` puts the force on mass 2, and needs a new build.
- **A load that multiplies the state.** `Load(zeros(2); G1 = G)` adds the force ``G x`` times the load. The [two masses
  tutorial](two_masses.md) uses one.
