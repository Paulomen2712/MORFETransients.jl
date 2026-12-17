# The method

```@raw html
<!-- Section, equation and figure numbers of the thesis: candidate_1214_notes/THESIS_LABELS.txt (Thesis.aux of 13 Dec) and
     THESIS_SECTIONS.md (chapter sources of 14 Dec). The text is a new wording of chapters 3, 4, 5 and 7; notation of
     thesis/preamble/notation.tex. -->
```

This page explains what the package computes, in eight steps: from the full model to a reduced model that runs along any
history of its loads, and the identification of the same model from records. Each section names the section of the thesis
that derives it; the thesis is the reference for every formula. The notation is the thesis's:
``N`` unknowns, ``n`` master coordinates, ``L`` loads. The [glossary](reference/glossary.md) sets the code's words against the
thesis's.

## 1. The full model and its loads

The package reduces a structure discretised in space, with ``N`` displacements ``\mathbf x(t)``, under ``L`` loads given as
histories (thesis, Section 2.2, Eq. (2.1), and Section 4.1):

```math
\mathbf M\ddot{\mathbf x} + \mathbf C\dot{\mathbf x} + \mathbf K\mathbf x + \mathbf F_2(\mathbf x,\mathbf x)
  + \mathbf F_3(\mathbf x,\mathbf x,\mathbf x)
  = \sum_{l=1}^{L} \mathbf G_l(\mathbf x,\dot{\mathbf x})\,\dot B_l(t)
```

``\mathbf F_2`` and ``\mathbf F_3`` are the quadratic and cubic internal forces, as multilinear maps with repeated arguments.
Load ``l`` acts through its *load vector*
``\mathbf G_l = \mathbf g_l + \mathbf G_{l,\mathrm x}\mathbf x + \mathbf G_{l,\mathrm v}\dot{\mathbf x} + \dots``: ``\mathbf g_l`` is an additive force, and a load with ``\mathbf G_{l,\mathrm x}`` or
``\mathbf G_{l,\mathrm v}`` changes a stiffness or a damping, so it *multiplies the state*. The scalar ``\dot B_l(t)`` says how the load
varies in time.

The method works with the *driver* ``B_l(t) = \int_0^t \dot B_l\,\mathrm ds``, the impulse of the load so far. Written as
``\mathbf G_l\,\mathrm dB_l``, one model covers smooth loads, an impact, whose driver jumps (Section 4.1.1), and white noise, a
Brownian driver read in the Stratonovich sense (Section 4.1.2). Time is the driver ``B_0(t) = t``. The thesis writes the model for
any order ``p`` in time, with matrices ``\mathbf A_k``; a structure is ``p = 2``, and its linear part enters through
``\mathbf L(s) = \mathbf K + s\mathbf C + s^2\mathbf M`` (Sections 3.1 and 4.1).

*In the code:* [`Load`](@ref) holds one load; [`SparseModelOperators`](@ref) holds ``\mathbf M``, ``\mathbf C``, ``\mathbf K``,
the element forces, the loads and the sensors; [`integrate_full_order`](@ref) integrates the full model as the reference.

## 2. Masters and slaves

The modes solve ``\mathbf L(\lambda_j)\boldsymbol\phi_j = \mathbf 0``, with the eigenvalue ``\lambda_j`` (frequency and decay) and
the right mode ``\boldsymbol\phi_j``; the left mode ``\boldsymbol\psi_j`` gives the *modal coordinate*, the component of a state
along mode ``j``. A few modes are the *masters*, the others the *slaves* (Section 3.3); one master pair gives ``n = 2`` master
coordinates ``\mathbf z``. Under the loads each mode moves by its own equation, driven through its left mode (Section 4.1,
Eq. (4.1)):

```math
\frac{\mathrm d}{\mathrm dt}\begin{bmatrix}\mathbf q_{\mathrm m}\\ \mathbf q_{\mathrm s}\end{bmatrix}
= \begin{bmatrix}\widetilde{\boldsymbol\Lambda} & \mathbf 0\\ \mathbf 0 & \boldsymbol\Lambda_{\mathrm s}\end{bmatrix}
  \begin{bmatrix}\mathbf q_{\mathrm m}\\ \mathbf q_{\mathrm s}\end{bmatrix}
+ \begin{bmatrix}\boldsymbol\Psi_{\mathrm m}^{\mathsf H}\\ \boldsymbol\Psi_{\mathrm s}^{\mathsf H}\end{bmatrix}
  \Bigl(\mathbf F + \sum_l \mathbf G_l\,\dot B_l\Bigr)
```

The simplest reduced model under a load adds to the masters' dynamics the part of the load along their left modes: the *load
projected* (Section 4.1.3, Eq. (4.3)). It loses the slaves' memory of the load; on the linear part the missing response is the
slaves' Duhamel integral (Eq. (4.5)):

```math
\mathbf x_{\mathrm{lin}}(t) - \widetilde{\boldsymbol\Phi}^{(0)}\widetilde{\mathbf z}_{\mathrm{lin}}(t)
= \boldsymbol\Phi_{\mathrm s}\int_0^t e^{\boldsymbol\Lambda_{\mathrm s}(t-r)}\,\boldsymbol\Psi_{\mathrm s}^{\mathsf H}\mathbf g_l\,
  \mathrm dB_l(r)
```

This part is linear in the load, so the error it leaves, relative to the response, does not shrink with a smaller load. The
reduced model of this package keeps it.

*In the code:* a mode is a [`SpectralPair`](@ref) from [`spectral_pair`](@ref); [`master_rule`](@ref MORFETransients.StochasticParametrisationMethod.master_rule) proposes masters and kept slaves from the
operators and the design load.

## 3. The parametrisation and the reduced dynamics

Without loads, the direct parametrisation of MORFE.jl seeks a map ``\mathbf x = \mathbf W(\mathbf z)`` and reduced dynamics
``\dot{\mathbf z} = \mathbf R(\mathbf z)`` such that every reduced trajectory, lifted by ``\mathbf W``, solves the full model
(Section 3.2, Eq. (3.3)). Both are power series in ``\mathbf z``, and each monomial ``\mathbf z^\gamma`` has one linear
*cohomological equation* (Section 3.3, Eq. (3.6)),

```math
\mathbf L(\lambda_\gamma)\,\mathbf W_\gamma + \widetilde{\mathbf C}_{\boldsymbol\Phi}(\lambda_\gamma)\,\widetilde{\mathbf R}_\gamma
= \mathbf f_\gamma, \qquad \lambda_\gamma = \sum_i \gamma_i\lambda_i ,
```

with a right-hand side of coefficients already found. The *graph style*, used throughout, treats every master as resonant at
every monomial, so ``\mathbf z`` are the masters' modal coordinates (Section 3.4).

Under loads the manifold moves with the history of the load (Figure 4.4 below). The parametrisation depends on that history,
and the reduced dynamics have one part per driver (Section 4.2, Eq. (4.9)):

```math
\mathbf x = \mathbf W(\mathbf z, t) = \sum_{\gamma, I}\mathbf W_{\gamma,I}\,\mathbf z^\gamma\,J_I(t), \qquad
\mathrm d\mathbf z = \sum_{a=0}^{L}\mathbf R^a(\mathbf z, t)\circ\mathrm dB_a
```

``\mathbf z^\gamma`` carries the state of the structure and ``J_I(t)`` the history of the load. The coefficients
``\mathbf W_{\gamma,I}`` depend on the model alone: computed once, they serve every history of the same loads.

![Figure 4.4 of the thesis: the invariant manifold without a load (left) and the time-dependent parametrisation under a load (right).](assets/thesis/time_dependent_manifold.png)

*Figure 4.4 of the thesis.* Left: the manifold of the autonomous model over the masters, and a trajectory on it. Right: under a
load whose driver is drawn below, the surface moves with the history of the load, and the trajectory goes with it.

In the graph style the reduced model is the model projected on the masters, with the forces evaluated on the state the
parametrisation gives (Section 4.6, Eq. (4.28)):

```math
\dot{\mathbf z} = \boldsymbol\Lambda\mathbf z + \boldsymbol\Psi_{\mathrm m}^{\mathsf H}\Bigl[\mathbf F\bigl(\mathbf W^{(0)},\dots,
\mathbf W^{(p-1)}\bigr) + \sum_{l=1}^{L}\mathbf G_l\bigl(\mathbf W^{(0)},\dots,\mathbf W^{(p-1)}\bigr)\,\dot B_l\Bigr],
\qquad \mathbf W^{(k)} = \mathbf W^{(k)}(\mathbf z, t)
```

The load drives the masters directly, and the slaves' memory enters through the state; the build expands these forces into a
polynomial in the monomials and the convolutions of Section 5.

*In the code:* [`parametrise`](@ref) computes the coefficients and returns a [`ProductParametrisation`](@ref).

## 4. Loads as letters and words

A *letter* is the index of a driver: ``0`` for time, ``l`` for load ``l``. A *word* ``I = (i_1,\dots,i_k)`` lists letters in the
order of integration, and ``J_I`` is its *iterated integral* (Section 4.2.1, Eq. (4.7)):

```math
J_{\varnothing} = 1, \qquad J_{Ia}(s,t) = \int_s^t J_I(s,r)\circ\mathrm dB_a(r), \qquad \mathrm dJ_{Ia} = J_I\circ\mathrm dB_a
```

So ``J_{(l)}`` is the driver's increment and ``J_{(l,0^n)}`` the load followed by ``n`` time integrations; each integral
advances from a shorter word and one driver increment. A product of two iterated integrals is the sum over the *shuffle* of
their words, every interleaving that keeps the order of each (Section 4.2.2, Eq. (4.10)):

```math
J_U\,J_V = \sum_{w \in U \mathbin{\sqcup\!\sqcup} V} J_w
```

So the nonlinear forces stay in the same series, and the invariance equation splits into a time block, the equation of
Chapter 3, and one load block per load, which says that a load acts on the highest time derivative only (Section 4.3,
Eq. (4.11)). Each pair ``(\gamma, I)`` then has a recursion in its word, solved by increasing word length and, within a word, by
increasing degree (Section 4.4). By the degree ``|\gamma|`` and the number ``|I|_+`` of load letters the pairs are of four kinds:
the slaves' linear response, the load entering linearly on the masters' manifold, and the nonlinear response to the load with
the masters at rest and on their manifold.

*In the code:* the plain-words library `MORFETransientsWords` computes the series in this form
([tutorial](tutorials/plain_words.md), [reference](reference/words.md)).

## 5. The convolutions and the kept slaves

The series in words converges slowly on a mesh: from ``|\nu|T \approx 40``, for a rate ``\nu`` and a record of length ``T``,
its largest terms pass ``10^{16}``, and on a mesh ``|\nu|T`` reaches the thousands within one master period (Section 4.5.1).

```@raw html
<!-- source: thesis/chapters/ch04_parametrisation_under_loads.tex l. 826-829 (|nu|T about 40; 1e16; thousands within one master period) -->
```

The time letters belong to the known linear structure, so the package sums them in closed form. A load letter followed by
any number of time letters is a *convolution*, the output of a first-order filter of rate ``\nu`` driven by the load
(Eqs. (4.15), (4.16)):

```math
\mathcal Z_{(l,\nu)}(t) = \int_0^t e^{\nu(t-s)}\circ\mathrm dB_l(s) = \sum_{n\ge0}\nu^n J_{(l,0^n)}(t), \qquad
\mathrm d\mathcal Z_{(l,\nu)} = \nu\,\mathcal Z_{(l,\nu)}\,\mathrm dt + \mathrm dB_l
```

A word ``w = (l_1,\nu_1)\cdots(l_r,\nu_r)`` of several load letters is a chain of filters at the cumulative rate
``\mu_w = \nu_1 + \dots + \nu_r``, ``\mathrm d\mathcal Z_w = \mu_w\mathcal Z_w\,\mathrm dt + \mathcal Z_{w'}\circ\mathrm dB_{l_r}``
(Eq. (4.18)); products obey the shuffle rule and their rates add (Eq. (4.20)). The cohomological equation of a pair
``(\gamma, w)`` is that of Chapter 3 with its operator *shifted* by the rate of the word (Section 4.5.2, Eq. (4.22)):

```math
\mathbf L(\lambda_\gamma + \mu_w)\,\mathbf W_{\gamma,w} + \mathbf C_{\boldsymbol\Phi}(\lambda_\gamma + \mu_w)\,\mathbf R^0_{\gamma,w}
= \mathbf f_{\gamma,w}
```

A pair with a right-hand side is *inhomogeneous*, one regular solve. A pair without one is *homogeneous*: it is nonzero only
where the operator is singular, at an eigenvalue ``\lambda_j``, which fixes the rate of its last letter,
``\nu = \lambda_j - \lambda_\gamma - \mu_w`` (Eq. (4.23)); its coefficient lies along mode ``j``, and the load block fixes its amplitude, as an initial
condition does (Eq. (4.24)). At ``\gamma = \mathbf 0`` it is the slave's Duhamel integral of Section 2. A homogeneous pair needs
its slave's eigenvalue and mode, so the model keeps them for a set ``\mathcal K`` of slaves that the loads drive, the *kept
slaves*.

Four choices truncate the series (Section 4.7): the order ``o`` of the letter-free part, the *joint order*
``o_{\mathrm w} \le o`` (degree plus load letters, ``|\gamma| + |w|_+ \le o_{\mathrm w}``), the largest number ``r_{\max}`` of load letters, and
``\mathcal K``. The size of the masters' motion sets ``o``, the size of the load ``o_{\mathrm w}`` and ``r_{\max}``.

*In the code:* [`kept_slaves`](@ref) proposes ``\mathcal K``, the third argument of [`parametrise`](@ref); its keywords `master_order`, `joint_order` and `max_load_letters` are ``o``, ``o_{\mathrm w}`` and ``r_{\max}``.

## 6. The condition for bounded convolutions

A convolution can grow although every mode decays. The homogeneous pair of slave ``j`` at the monomial ``\mathbf z^\gamma`` weighs
a load increment of time ``s`` at time ``t`` by ``e^{(\lambda_j - \lambda_\gamma)(t-s)}``, which decays when the slave decays
faster than the monomial (Section 4.6, Eq. (4.25)):

```math
\operatorname{Re}\lambda_j < \operatorname{Re}\lambda_\gamma = \sum_{i=1}^{n}\gamma_i\operatorname{Re}\lambda_i
```

When every kept homogeneous pair meets it, every convolution stays bounded, under a bounded load and, for one load letter, in
mean square under white noise. It holds eigenvalues and orders only, so it is checked before any load. The worst case, the
slowest kept slave against the power ``o_{\mathrm w} - 1`` of the fastest master, gives a ratio on the eigenvalues (Eq. (4.26)):

```math
\frac{\min_{j\in\mathcal K}|\operatorname{Re}\lambda_j|}{\max_{i\le n}|\operatorname{Re}\lambda_i|} > o_{\mathrm w} - 1
```

A fast-decaying master lowers the ratio, so more masters can break it. Where a kept pair fails, its convolution grows with the
time scale ``T_\mu = 1/\max_{j,\gamma}\operatorname{Re}(\lambda_j - \lambda_\gamma)`` (Eq. (4.27)), and the reduced model follows the
full one over a limited window. On the thesis's two masses the ratio is five with the coupling damper, so the condition holds
up to joint order five; without it the ratio is one and ``T_\mu = 100``, about sixteen master periods, at joint order three
(Example 4.10).

```@raw html
<!-- source: thesis/chapters/ch04_parametrisation_under_loads.tex l. 1144-1146 (Example 4.10): ratio five, joint order five; ratio one, T_mu = 100 about 16 T_m at joint order three -->
```

The condition also places the load on the masters: along the master's own mode it would need the master to decay faster than
the monomial, true only at degree zero, so the load on the masters goes into the reduced dynamics at every degree, the graph
style for every pair. Its cost is its range: a graph ends where the manifold folds over the master subspace.

*In the code:* [`decay_condition`](@ref MORFETransients.StochasticParametrisationMethod.decay_condition) evaluates it, [`admissible_sets`](@ref MORFETransients.StochasticParametrisationMethod.admissible_sets) lists the sets that meet it, and the
build warns before any solve ([What goes wrong and why](howto/troubles.md)).

## 7. The offline build and the online integration

The build needs three operators of the model: the matrices ``\mathbf A_k``, the internal force evaluated on given vectors, and
the load vectors ``\mathbf G_l`` (Section 5.2), so one code serves dense matrices and a finite-element mesh. It follows MORFE.jl
for the full model and the solve of one cohomological equation (Section 5.1).

By default the build takes as ``\mathcal K``, for each load and for the masters' quadratic coupling, the fewest slaves that carry
95 % of its static strain energy outside the masters; where the computed eigenpairs do not reach 95 %, those that carry at least
5 % each, with a warning. Before any solve it warns of shifts near an eigenvalue and of rates with ``\operatorname{Re}\mu_w \ge 0``,
and it stops at a shift equal to a kept slave's eigenvalue.

```@raw html
<!-- source: thesis/chapters/ch05_implementation.tex l. 34-39 (95 % of the static strain energy outside the masters; at least 5 % each; the warnings) -->
```

The pairs are taken by joint order, then by number of load letters, so every right-hand side holds coefficients already found.
The masters' part of each right-hand side goes first into the reduced dynamics; the solve with ``\mathbf L(s)`` then equals the
bordered system of Chapter 3, solved as such only where ``s`` is a master's eigenvalue. A homogeneous pair needs no solve: its
coefficient is a projection. The offline cost is the eigenpairs of the masters and of ``\mathcal K``, one factorisation per
distinct shift, one back-substitution per inhomogeneous pair and the force evaluations; the online run needs no operator of the
model.

In word form the online state would hold one convolution per word, a number that multiplies at every letter. The *product form*
regroups the series (Section 5.3): all homogeneous words behind one monomial ``\gamma`` on one kept slave ``j`` share the rate
``\lambda_j - \lambda_\gamma`` and the mode, so their sum is one function ``P^{(r)}_{\gamma,j}`` per number ``r`` of load letters,
driven by those with fewer letters:

```math
n_P = 2|\mathcal K|\sum_{r\le r_{\max}}\binom{o_{\mathrm w} - r + n}{n}
```

For eight slave pairs, one master pair, joint order three and one load, three load letters take 71 728 convolutions in word form
and 160 functions in product form.

```@raw html
<!-- source: thesis/chapters/ch05_implementation.tex l. 91-94 (n_P; 71728 convolutions against 160 functions) -->
```

Online, over one step ``h`` of the load history, each function advances by the exact exponential of its rate, its drive
interpolated through the start, the middle and the end of the step: an exponential integrator, exact for a drive quadratic in
time, so a stiff rate sets no limit on ``h``. The master coordinates take one step of the classical fourth-order Runge–Kutta rule,
with the products of the functions at the same three instants. An impact, at a step boundary, is the exact jump of the state;
under Brownian drivers a one-letter function with a constant drive takes its exact Gaussian increment (Section 5.4). The
*invariance residual*, the full model's equation evaluated on the truncated series, checks a build without a full run; it checks
the coefficients and does not bound the error of the response (Sections 3.5 and 4.7).

*In the code:* [`integrate_product`](@ref) is the online run, with impacts as an [`ImpactTrain`](@ref); [`BrownianSampler`](@ref) and [`integrate_product_noise`](@ref) run it under Brownian loads; [`invariance_error_residual`](@ref) is the invariance residual.

## 8. The identification

Where no reliable model exists, the same series is identified from recorded loads and sensor readings (Chapter 7). The
*identified model* has three lines: the readout ``\mathbf y`` of the sensors, the reduced dynamics of the masters, and the
convolutions of the loads (Section 7.1, Eq. (7.1)):

```math
\begin{aligned}
\mathbf y(t) &= \sum_{(\gamma,w)\in\mathcal S_W}\mathbf W_{\gamma,w}\,\mathbf z^\gamma\,\mathcal Z_w(t),\\
\dot{\mathbf z} &= \sum_{(\gamma,w)\in\mathcal S_R}\Bigl(\mathbf R^0_{\gamma,w} + \sum_{l=1}^{L}\mathbf R^l_{\gamma,w}\,\dot B_l\Bigr)
  \mathbf z^\gamma\,\mathcal Z_w(t), \qquad \mathbf z(0) = \mathbf 0,\\
\mathrm d\mathcal Z_w &= \mu_w\,\mathcal Z_w\,\mathrm dt + \mathcal Z_{w'}\circ\mathrm dB_{l_r}
\end{aligned}
```

The loads are the only input. The identified model is simulated from rest along the loads of a record, and the readings never
correct the simulation: it is used as a reduced model is, started from rest under a load it has not seen. The loss is the
simulation error over the training records, each sensor scaled by its rms (Section 7.2, Eq. (7.3)):

```math
\mathcal L(\nu,\mathbf R,\mathbf W) = \frac{\sum_k\bigl\|\mathbf S\bigl(\widehat{\mathbf y}_k - \mathbf y_k\bigr)\bigr\|^2}
{\sum_k\|\mathbf S\,\mathbf y_k\|^2}, \qquad \mathbf S = \operatorname{diag}(1/\mathrm{rms}_c)
```

For given rates and reduced dynamics the readout follows from one least-squares problem (Eq. (7.4)). The six steps
(Section 7.3) are the records, the linear part, the master pairs chosen by their share of the response, the masters' resonant
terms, the coefficients with words, and a joint refinement on the loss. Four conditions join the limits below: every load acting during a
record is recorded, each record starts from rest, the model holds within the amplitudes and frequency band of its training
records, and a master needs enough of the response to fix its coefficients (Section 7.4).

*In the code:* the thesis's results declare the masters: [`identify_linear_start`](@ref), [`masters_by_share`](@ref), [`start_with_masters`](@ref) and one joint [`refine`](@ref); [`identify`](@ref MORFETransients.Identification.identify) runs the
workflow with the number of masters chosen from validation records and returns an
[`IdentifiedModel`](@ref MORFETransients.Identification.IdentifiedModel). [`simulate`](@ref) runs a model from rest along a record and [`simulation_loss`](@ref) is the loss. The [swimmer](tutorials/swimmer.md), the [hammer beam](tutorials/hammer_beam.md) and
the [tower](tutorials/tower_identification.md) show it.

## The limits

The thesis lists them in Section 4.8. Those of the direct parametrisation remain (Section 3.6), except its condition on the
kind of load: the results are local, near an equilibrium; the model is polynomial about it; and an outer resonance makes the
slave join the masters. The loads add five:

1. **The load amplitude.** The model is a series in the size of the load; no theorem gives the range of the truncated series,
   so it is found after the build, from the invariance residual or against the full model.
2. **The condition of Section 6.** Where a kept pair fails it, the model holds only for a limited number of time scales
   ``T_\mu``.
3. **An outer resonance along a load**, ``\lambda_j = \lambda_\gamma + \mu_w`` for a slave the right-hand side projects onto:
   the pair has no solution among the exponentials, and the slave joins the masters.
4. **Defective modes.** The masters and the kept slaves need a full set of modes; a repeated eigenvalue with fewer modes, as at
   critical damping, is outside the method.
5. **The place of the load.** The build takes the load vectors ``\mathbf G_l``; it serves every history of these loads, and a
   load acting elsewhere or with another shape needs its own load vector and a new build.
