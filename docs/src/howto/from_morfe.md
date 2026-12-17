# Coming from MORFE.jl

You have a model in MORFE.jl and want its reduced model under loads that change in time. Keep your calls: the model, its modes and the
order stay as they are, and the loads are one more argument.

```julia
using MORFE, MORFETransients, LinearAlgebra
K = [2.0 -1.0; -1.0 2.0]; C = [0.06 -0.04; -0.04 0.06]; M = Matrix(1.0I, 2, 2)
cubic = MultilinearMap((r, u, v, w) -> (r[1] -= u[1] * v[1] * w[1]; r), (3, 0); fully_asymmetric = false)
model = NthOrderModel((K, C, M), (cubic,))
spectral = SpectralData(model, spectrum(model); master = master_by_sorting(2))

W, R = parametrise(model, spectral, 5)                                          # MORFE.jl: no loads
reduced = parametrise(model, spectral, 5, [Load([1.0, 0.0])]; joint_order = 3)  # this package: a force on mass 1
run = integrate_product(reduced, t -> t < 2 ? 0.2 * sin(π * t / 2)^2 : 0.0, (0.0, 20.0); dt = 0.01)
```

## Side by side

| | in MORFE.jl you write | here you write |
|:--|:--|:--|
| the model | `NthOrderModel((K, C, M), (cubic,))` | the same |
| a nonlinear force | `MultilinearMap(f!, (3, 0))`, on the right-hand side | the same |
| a load | an `ExternalSystem`: a sum of harmonics | [`Load`](@ref)`(g)`, any history in time; `Load(g; G1 = G)` if it also multiplies the displacement |
| the modes | `spectrum(model)`, then `SpectralData(model, spec; master)` | the same |
| the build | `W, R = parametrise(model, spectral, order)` | `reduced = `[`parametrise`](@ref)`(model, spectral, order, loads; joint_order, max_load_letters, sensors)` |
| the part without loads | `W`, `R` | [`parametrisation`](@ref)`(reduced, spectral)`, [`reduced_dynamics`](@ref)`(reduced, spectral)`: MORFE.jl's own types and numbers |
| the part with loads | no counterpart | [`load_terms`](@ref)`(reduced)` |
| a run in time | integrate `R` with a solver of your choice, then evaluate `W` | [`integrate_product`](@ref)`(reduced, f, (t0, t1); dt)` with `f(t)` the value of each load |
| a mesh | `SVK.mechanical_model(mesh; material, damping, dirichlet)`, then `build_model(case; master)` | the same |
| a force on the mesh | a `HarmonicForcing` in the shape of a mode, or a pressure | `Load(case; at = node, direction = :y)`, at a node, a surface or a point |
| a displacement on the mesh | `observable_polynomial(W, SVK.probe_dof(case, node, 2))` | [`sensors`](@ref)`(case; at = node, direction = :y)`, given to the build |

## What is different

**The style of the reduced dynamics.** This package always works in graph style, MORFE.jl's default: the master coordinates are the projections of the
state on the master modes. The normal forms (`ResonanceConfig(style = :complex_normal_form)`) have no counterpart here. Without loads the two packages give
the same `W` and `R`; the test "Without loads the package gives MORFE.jl's W and R" holds every coefficient to 1e-12.

**The kept slaves.** A load in time drives the slaves directly, each with its own decaying oscillation. The slaves that matter for the load are
carried by convolutions: first-order filters that run beside the masters. The package chooses them among the modes of your spectrum, so compute a
few more modes than the masters. `kept_slaves = [3, 5]` names them by their position in the spectrum, as `master` does.

**The order of the master coordinates.** In a run they are ``z = (z_1, \dots, z_m, \bar z_1, \dots, \bar z_m)``, where ``z_j`` is the one with the positive frequency. In
MORFE.jl they follow the vector `master`, and either member of a pair may come first. With the spectral data as second argument, `reduced_dynamics(reduced, spectral)` and
`parametrisation(reduced, spectral)` give MORFE.jl's order, hence its `R` and `W`.

**The older form, on matrices.** [`SparseModelOperators`](@ref) takes the structure without a MORFE.jl model. Mind two conventions there: **the matrices
come in the order (M, C, K)**, where MORFE.jl has (K, C, M), and **the nonlinear forces stand on the left-hand side** of the equation,
``M\ddot x + C\dot x + Kx + f_2(x, x) + f_3(x, x, x) = \dots``, where MORFE.jl has them on the right, so their sign is opposite. A `Load` stands on the right in both.
Nothing needs converting when you start from an `NthOrderModel`.

## Where to go next

- [Building a model with loads](../tutorials/model_with_loads.md): the two masses step by step, with a second load that softens a spring.
- [From a mesh to a reduced model under an impact](../tutorials/clamped_beam.md): MORFE.jl's clamped beam struck by a hammer, against the full model.
- [How to choose masters, kept slaves and orders](choosing.md).
