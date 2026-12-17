# Identification

```@meta
CurrentModule = MORFETransients
```

A model of the same form identified from records of the loads and the sensors (Chapter 7 of the thesis): the identified model
is simulated from rest along the loads of a record, and the readings never correct it. Older names of the code say *fit*
where the thesis says *identification*. Tutorials:
[the swimmer](../tutorials/swimmer.md), [the hammer beam](../tutorials/hammer_beam.md), [the tower](../tutorials/tower_identification.md).

## The identified model

The model of the thesis's Eq. (7.1), and its identification by the steps of Section 7.3 with the number of masters chosen from
the validation records (the thesis's results declare the masters instead: next section), with its parts. Exported by the module
`MORFETransients.Identification`; write `using MORFETransients.Identification` or the qualified names.

```@docs
MORFETransients.Identification.IdentifiedModel
MORFETransients.Identification.identify
MORFETransients.Identification.IdentificationBlock
MORFETransients.Identification.WordSpec
MORFETransients.Identification.TruncationSpec
MORFETransients.Identification.linear_part
MORFETransients.Identification.identify_linear_part
MORFETransients.Identification.delay_rule
MORFETransients.Identification.trim_samples
MORFETransients.Identification.default_candidates
MORFETransients.Identification.spec_candidates
MORFETransients.Identification.keep_block
MORFETransients.Identification.record_losses
MORFETransients.Identification.one_step_residual
```

## With the masters declared (the thesis's identification)

```@docs
identify_linear_start
masters_by_share
start_with_masters
refine
with_master
backbone_rows
simulate
simulation_loss
sensor_weights
test_error
MORFETransients.Identification.split_test
MORFETransients.Identification.trim_fraction
MORFETransients.Identification.backbone
```

The bound on the masters' damping and the choice of the identified model on validation records (Chapter 8) are used by no
default route; the identification of the thesis's thirty draws applied them after `refine`.

```@docs
master_amplitudes
bound_master_damping
choose_on_validation
```

## The least-squares helpers

```@docs
solve_least_squares
svd_masters
delay_hankel
least_squares_start
predict
```
