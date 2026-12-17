@doc raw"""
Module `WordIntegration` — evolving the reduced state, and rebuilding the physical one.

The solver produces coefficients. This module is what turns them into a trajectory:
integrate

```math
dz = R_0(z, J)\,dt + \sum_{\ell=1}^{m} R_\ell(z, J) \circ dB^\ell
```

along a driving path, carrying the iterated-integral vector `J` alongside `z`, and then
reconstruct `U = W(z, J)`.

# The state is the pair `(z, J)`, not `z`

This is the whole reason the module exists rather than being three lines in a caller. The
reduced vector field reads the signature, and the signature is itself driven by the same
increments, so the two advance together and a scheme that advanced one against a stale
copy of the other would be consistent-looking and wrong. `integrate_reduced!` therefore
produces the signature history it used, rather than accepting one: a trajectory and a
signature history that disagree is a defect with no symptom.

# The integrator

Exponential Stratonovich–Heun. The drift's linear part `L z` — the coefficient of `z_j` at
the drift word `(0)`, i.e. the master eigenvalues and the external coordinates' own decay —
is integrated **exactly** with `e^{LΔt}`, and everything else (the nonlinear drift and every
noise channel) is carried through `φ₁(LΔt) = (e^{LΔt} − I)/(LΔt)`, evaluated once per
distinct `Δt` and cached:

```
N(z, J)·Δ = R(z, J)·Δ − L z Δt          # the field minus its linear drift
z̃  = e^{LΔt} z + φ₁(LΔt) N(z, J_n)·Δ                        # predictor
z' = e^{LΔt} z + φ₁(LΔt) ½ (N(z, J_n)·Δ + N(z̃, J_{n+1})·Δ)   # corrector
```

For `L = 0` this is the plain Stratonovich–Heun step; for a linear system under an additive
letter it is `z' = e^{LΔt} z + φ₁(LΔt) b ΔB`, **the same step `ModalClosure.jl` takes** for
the slave modes and `ExternalSDE.jl`'s `external_ou_step!` takes for the OU parameter — one
convention for all three, which is the point. The trapezoidal average
of the noise columns at both ends of the step is what makes it converge to the Stratonovich
solution with no correction term; an Euler–Maruyama step here would silently converge to the
Itô solution instead and every trajectory would carry a drift defect proportional to the
diffusion's own derivative.

Why exponential and not plain Heun: on the blade at Δt = 1 ms the master oscillator has
ωΔt = 0.0726, and Heun's phase error `+θ³/6` per step against the full order's implicit
midpoint `−θ³/12` accumulated to E_max ≈ 0.05–0.08 over 2 s — every E_max of the plain-Heun
record was integrator phase error. The exponential step has no
phase error on the linear part at any Δt.

Both stages contract the *same* increment column against the field matrix, so the drift
and the noise channels are treated identically. That falls out of the coefficient layout:
`R` folds the channel index into the word axis, so `evaluate_with_signatures!` hands back
one `(NVAR, m+1)` matrix whose column 1 multiplies `dt` and whose column `ℓ+1` multiplies
`dB^ℓ`, and the step is a single matrix–vector product against the increment column.

# One window

The signature starts at the unit signature (the signature of the empty path) and is accumulated
over the whole path; there is no restart (the restart period and the re-seeding states were
removed).

# File layout

| File | Contents |
|:-----|:---------|
| `StepOperators.jl` | the unit signature, `IntegrationCache`, the linear drift, `e^{LΔt}` and `φ₁(LΔt)`, the shared step |
| `Propagate.jl` | the reduced path, with and without its signature history |
| `Reconstruct.jl` | the physical states from a history or streamed, on all rows or some |

The word-axis part of the former `ReducedPropagation`. The product chart's evaluator stays in the
core's `MORFETransients.OnlineIntegration`.
"""
module WordIntegration

using LinearAlgebra: I, mul!, exp, opnorm, BlasFloat

using ..Words: Word, WordSet, EMPTY_WORD_ID, child_id, differentiate, empty_word,
               find_in_set
using ..StratonovichPolynomials: DenseStratonovichPolynomial, PolynomialCache,
                                 SignaturePlan, chen_concatenate!,
                                 coeff_shape, evaluate_with_signatures!,
                                 straight_segment_signature!, word_set
using ..WordParametrisationMethod: StochasticParametrisation,
                   StochasticReducedDynamics

export IntegrationCache, unit_signature, unit_signature!, linear_drift,
       integrate_reduced!, integrate_reduced,
       reconstruct_trajectory!, reconstruct_trajectory,
       stream_trajectory!, stream_trajectory,
       integrate_reduced_trajectory, integrate_reduced_trajectory!, level_one_part

include("StepOperators.jl")
include("Propagate.jl")
include("Reconstruct.jl")


end # module
