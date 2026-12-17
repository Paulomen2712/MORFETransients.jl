# The full model as reference

```@meta
CurrentModule = MORFETransients
```

The full model integrated as the reference: a second-order model by the implicit midpoint rule with Newton iterations (the
only scheme it accepts, `scheme = :implicit_midpoint`), a first-order model by a Stratonovich–Heun step; and the same run with
the error of its own step measured. Thesis: Section 2.2, Appendix C.

```@docs
integrate_full_order
reference_with_floor
```

## The step and its floor

The Newton iteration of one implicit midpoint step, its check against the tangent stiffness, and the record of a run with the
error of its own step. Exported by the module `MORFETransients.FullOrderReference`, not by the package.

```@docs
MORFETransients.FullOrderReference.NewtonMidpoint
MORFETransients.FullOrderReference.newton_midpoint_step!
MORFETransients.FullOrderReference.tangent_check
MORFETransients.FullOrderReference.ReferenceWithFloor
MORFETransients.FullOrderReference.print_reference_floor
```
