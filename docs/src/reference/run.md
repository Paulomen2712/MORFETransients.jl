# Running the reduced model

```@meta
CurrentModule = MORFETransients
```

The reduced model online under a load history, under impacts and under Brownian loads, and the check of a build against the full
model's equation. Thesis: Sections 3.5, 4.7 and 5.4, Appendix D.

```@docs
integrate_product
MORFETransients.OnlineIntegration.ProductIntegrationCache
MORFETransients.OnlineIntegration.integrate_product_inside
MORFETransients.OnlineIntegration.range_indicator
ImpactTrain
MORFETransients.OnlineIntegration.impact_jump!
BrownianSampler
integrate_product_noise
invariance_error_residual
invariance_error_cloud
read_convolution_fixture
MORFETransients.OnlineIntegration.convolution_step_weights
MORFETransients.OnlineIntegration.integrate_product_piecewise
MORFETransients.OnlineIntegration.integrate_modal_exponential
```

## The size of a build and its range on a record

The functions of the product form (thesis, Section 5.3) and of its range: the number of functions per level and monomial, the
factors that grow, bounds on the functions along a record and the pruning they allow, and the ratios that tell where a record
leaves the range of the build. Exported by the module `MORFETransients.OnlineIntegration`, not by the package.

```@docs
MORFETransients.OnlineIntegration.block_sizes
MORFETransients.OnlineIntegration.growing_factors
MORFETransients.OnlineIntegration.master_factors
MORFETransients.OnlineIntegration.ProductBounds
MORFETransients.OnlineIntegration.product_bounds
MORFETransients.OnlineIntegration.prune
MORFETransients.OnlineIntegration.pruning_curve
MORFETransients.OnlineIntegration.product_range_ratios
MORFETransients.OnlineIntegration.selection_rules
```
