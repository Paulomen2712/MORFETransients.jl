# Building a model with loads

Start from a MORFE.jl model, add a load, build the reduced model, run it and read it. Then add a second load, which
changes a spring in time. It needs no data and no mesh. The blocks run one after the other in one Julia session.

## The model, as in MORFE.jl

Two unit masses, each tied to the ground and to the other by springs and dampers, with a cubic spring on the first:

```math
\begin{aligned}
\ddot x_1 + 0.06\,\dot x_1 - 0.04\,\dot x_2 + 2x_1 - x_2 + x_1^3 &= f(t)\\
\ddot x_2 - 0.04\,\dot x_1 + 0.06\,\dot x_2 - x_1 + 2x_2 &= 0
\end{aligned}
```

MORFE.jl takes the matrices in the order (K, C, M) and the nonlinear forces on the right-hand side, so the cubic spring has a minus sign. `fully_asymmetric = false` tells
MORFE.jl that the function gives the same for its three vectors in any order.

```julia
using MORFE, MORFETransients, LinearAlgebra
K = [2.0 -1.0; -1.0 2.0]; C = [0.06 -0.04; -0.04 0.06]; M = Matrix(1.0I, 2, 2)
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false)
model = NthOrderModel((K, C, M), (cubic,))
spectral = SpectralData(model, spectrum(model); master = master_by_sorting(2))
```

The masters are the first pair of modes, in which the masses move together. The other pair, in which they move against each other, is the slave.

## A load, and the build

A [`Load`](@ref) is a force vector: what a load of value one puts on each unknown. `parametrise` is MORFE.jl's function; with a list of loads it calls this package.

```julia
force = Load([1.0, 0.0])
reduced = parametrise(model, spectral, 5, [force]; joint_order = 3)
display(reduced)
```

```text
Reduced model (ProductParametrisation): 1 master pair, 1 kept slave pair, 1 load, 2 sensors
  masters: λ = -0.01 + 0.99995im and their conjugates
  kept slaves: positions [3] in the spectrum, chosen by the package (the rule of `kept_slaves`)
  orders: master-only order p = 5 (given); order of the terms with a load q = 3 (given), at most 2 loads in one term
  12 convolutions, 16 products of them, 15 factorisations
  to read it: reduced_dynamics(reduced), parametrisation(reduced) (needs fields = true in the build), load_terms(reduced)
```

The first order, 5, is the degree of the terms without loads, as in MORFE.jl. `joint_order = 3` limits the terms with loads: the degree in the masters plus the number of load factors. `max_load_letters`, 2
unless given, limits the number of load factors in a term. The package kept the slave pair, because the force drives it; each kept slave adds filters, the convolutions.

## A run

The load's history is a function of time. The same build serves any history.

```julia
pulse(t) = t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0
run = integrate_product(reduced, pulse, (0.0, 20.0); dt = 0.01)
println("largest displacements: ", round.(maximum(abs, run.obs; dims = 2)[:]; digits = 4))
```

```text
largest displacements: [0.1251, 0.1261]
```

`run.obs` has one row per sensor and one column per time of `run.t`; `run.Z` holds the master coordinates. Without the keyword `sensors` the sensors of a small model are
all its displacements. The parametrisation is a series about the rest position, so its error grows with the size of the response.

## Reading the reduced model

The part without loads has MORFE.jl's types, and its numbers:

```julia
W, R = parametrise(model, spectral, 5)                # MORFE.jl alone
difference = maximum(abs, R.poly.coefficients - reduced_dynamics(reduced, spectral).poly.coefficients)
println("largest difference in R: ", difference < 1e-12 ? "below 1e-12" : difference)
```

```text
largest difference in R: below 1e-12
```

The terms with loads have no counterpart there. [`load_terms`](@ref) lists them, each with the load, what it drives (a master coordinate or a convolution), the
powers of the masters that multiply it and its coefficient:

```julia
for t in first(load_terms(reduced), 3)
    println("load ", t.load, " drives ", t.drives, " ", t.number, "; slave ", t.slave, ", masters ", t.masters, ", size ", round(abs(t.coefficient); sigdigits = 3))
end
```

```text
load 1 drives master 1; slave 0, masters [0, 0], size 0.498
load 1 drives master 2; slave 0, masters [0, 0], size 0.498
load 1 drives convolution 1; slave 1, masters [0, 0], size 0.204
```

## A second load, which changes a spring

A load may also multiply the displacement. `Load(zeros(2); G1 = G)` is the force G x times the load, on the right-hand side like every load: here the ground spring of the first mass softens by the load's value.

```julia
spring = Load(zeros(2); G1 = [1.0 0.0; 0.0 0.0])
both = parametrise(model, spectral, 5, [force, spring]; joint_order = 3)
softening(t) = t < 5 ? 0.3 * sin(π * t / 5)^2 : 0.0
run = integrate_product(both, t -> (pulse(t), softening(t)), (0.0, 20.0); dt = 0.01)
println("largest displacements: ", round.(maximum(abs, run.obs; dims = 2)[:]; digits = 4))
```

```text
largest displacements: [0.134, 0.1255]
```

The softer spring lets the first mass move further. The equations themselves, integrated with a fine step, give 0.1342 and 0.1257.

With several loads the function returns one value for each, in the order of the list.

## Where to go next

- [From a mesh to a reduced model under an impact](clamped_beam.md): the same calls on MORFE.jl's clamped beam.
- [Coming from MORFE.jl](../howto/from_morfe.md): the calls of the two packages side by side.
- [Two masses](two_masses.md): this structure against its full model, with and without the convolutions.
- [How to choose masters, kept slaves and orders](../howto/choosing.md).
