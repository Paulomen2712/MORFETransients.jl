# Building the reduced model

```@meta
CurrentModule = MORFETransients
```

[`parametrise`](@ref) has two forms: MORFE.jl's call with the loads, on a MORFE.jl model and its spectral data, and the form on the package's operators,
with the masters and the kept slaves as spectral pairs. This page has both, the reading of the result in MORFE.jl's types, the choice of the kept slaves and the cost of a build.
How-to: [coming from MORFE.jl](../howto/from_morfe.md), [choosing masters, kept slaves and orders](../howto/choosing.md). Thesis: Sections 4.3 to 4.6, 5.2 and 5.3.

```@docs
SpectralPair
spectral_pair
MORFETransients.StochasticParametrisationMethod.left_mode
kept_slaves
product_parametrisation_count
parametrise
ProductParametrisation
reduced_dynamics
parametrisation
load_terms
MORFETransients.StochasticParametrisationMethod.ProductOptions
MORFETransients.StochasticParametrisationMethod.master_order_rule
MORFETransients.StochasticParametrisationMethod.joint_order_rule
MORFETransients.StochasticParametrisationMethod.lift_mode
```

## Before the build: masters, kept slaves and the condition

The checks of the thesis's Section 4.6 on the eigenvalues alone, before any solve: the condition for bounded convolutions and the
ratio of the slowest kept slave to the fastest master ([`decay_condition`](@ref MORFETransients.StochasticParametrisationMethod.decay_condition)),
the master sets that meet it, the masters and kept slaves proposed from the operators and the design load, and the pre-build
screen of the shifts. Exported by the module `MORFETransients.StochasticParametrisationMethod`; the package imports them but
does not export them. How-to: [choosing masters, kept slaves and orders](../howto/choosing.md).

```@docs
MORFETransients.StochasticParametrisationMethod.decay_condition
MORFETransients.StochasticParametrisationMethod.admissible_sets
MORFETransients.StochasticParametrisationMethod.master_rule
MORFETransients.StochasticParametrisationMethod.resonance_screen
MORFETransients.StochasticParametrisationMethod.backbone_coefficients
```
