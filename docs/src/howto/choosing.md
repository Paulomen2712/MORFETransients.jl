# How to choose masters, kept slaves and orders

A build needs five choices: the masters, the kept slaves, and three orders. This page says how to make each one, and which function
of the package helps. The thesis derives the rules in Sections 4.6 and 4.7.

## The masters

The masters are the mode pairs whose coordinates the reduced model integrates. Choose them in this order:

1. **The pairs you follow.** The modes that carry the response at your sensors, at the frequencies of your loads. On the arch the
   crown's response lies on modes 3, 4 and 8. On the tower the drift lies on the first two bending modes in the plane of shaking.
2. **The pairs in internal resonance with them.** A slave whose frequency is close to an integer multiple of a master's makes a
   nearly singular solve, and the build warns of it. When the ratio is within ``10^{-8}`` of an integer, the pair must join the
   masters. `master_rule` (module `MORFETransients.StochasticParametrisationMethod`) gives the table of these ratios from the
   eigenvalues alone, before any build. The two thresholds do different things: within ``10^{-8}`` of an integer the pair must
   join the masters, while the build's pre-build screen already warns within 2 % of an integer, where the solve is nearly singular
   but the build still runs ([What goes wrong and why](troubles.md)).
3. **Not too many fast masters.** A master that decays fast can break the condition for bounded convolutions of every kept slave
   (see below). Add a master only when the response needs it.

Start with one master pair. Add a pair when the response at the sensors shows a frequency that no master carries.

## The kept slaves

A kept slave answers the load through its convolutions. Keep the slaves that the load drives and that reach your sensors:

- [`kept_slaves`](@ref)`(ops, master, candidates)` proposes them from the operators and the loads alone. It ranks the candidate
  pairs by their part of the static response to each load pattern, and keeps the fewest that carry 95 % of its compliance energy
  (the keyword `threshold`). It warns when the candidates together carry less: then pass more candidates.
- Pass the lowest few tens of modes as candidates. A slave far above the loads' frequencies answers quasi-statically, and its
  convolution adds little.
- Keep the slaves that couple to the masters through the quadratic forces, even without a direct load: `kept_slaves` includes
  them.

## The condition for bounded convolutions

A convolution of a kept slave ``j`` beside a monomial ``z^\gamma`` stays bounded when the slave decays faster than the monomial.
With the joint order ``o_\mathrm{w}`` (the keyword `joint_order`), the build is safe for every load when

```math
\frac{\min_{j \in \text{kept}} |\operatorname{Re} \lambda_j|}{\max_{i \in \text{masters}} |\operatorname{Re} \lambda_i|} > o_\mathrm{w} - 1 .
```

`decay_condition(masters, slaves; joint_order)` counts the convolutions that do not decay, and `admissible_sets` lists the master
sets for which the count is zero (both in `MORFETransients.StochasticParametrisationMethod`). The build's pre-build screen prints
the same count as a warning (R3), with the time window over which the model holds. With Rayleigh damping the higher modes decay
faster, and the condition holds easily. With mass-proportional damping (the blade) every mode decays at the same rate, and the
condition fails from joint order two: the model then holds over a window, long against the blade's records.

## The orders

| keyword | what it bounds | how to choose it |
|:--|:--|:--|
| `master_order` | the degree of the terms in the masters alone, the backbone of the free vibration | the masters' amplitude: the arch and the blade use 3, the two masses 5, the tower and the car 7 |
| `joint_order` | the degree in the masters plus the number of load letters of a term with a load | the size of the load and how strongly it couples to the masters' motion: 3 in most examples, 5 for the car's road |
| `max_load_letters` | the number of load letters in one term | 1 for a force alone, 2 when a load multiplies the state or two loads act together, 3 for the car's road |

Raise one order at a time and compare. The [two masses walkthrough](../tutorials/two_masses.md) has a script for this
(`examples/two_masses/orders_one_at_a_time.jl`).

## The cost before the build

[`product_parametrisation_count`](@ref)`(ops, master, kernel; master_order, joint_order, max_load_letters)` counts the coefficients,
the convolutions and the linear solves of a build without solving anything. Use it to compare choices on a mesh. The number of
convolutions grows fast with `max_load_letters`: the arch's three masters, six kept slaves and joint order three give 420.

## A check without the full model

[`invariance_error_residual`](@ref) puts the build into the full model's equation and measures what is left, at one state or along a
run of the reduced model under a load history. It needs a build made with `fields = true`, which keeps the coefficient vectors. A residual that does not fall when an order rises can show a missing master or kept slave. It does not bound the error of the
response: for that, run the full model once ([`integrate_full_order`](@ref)) on a load of the size you design for.
