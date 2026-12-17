# MORFETransients.jl

```@raw html
<p class="morfe-tagline">Reduced models of nonlinear structures under loads that change in time, built once from the structure's
own matrices and run under every history of the loads.</p>
```

A structure is followed by a few *master* modes. The other modes, the *slaves*, are not dropped: the parametrisation gives them
as a function of the masters and of the loads. The coefficients come from linear systems on the structure's own matrices, one per
term, and no run of the full model is needed to build them. The loads enter the slaves through convolutions with the modes' decaying
oscillations; online these are first-order filters integrated beside the masters. One build serves every history of the loads that
act at the same places. Where no equations are at hand, a model of the same form is identified from measured records.

The package extends [MORFE.jl](https://morfeproject.github.io/MORFE.jl/), the direct parametrisation of invariant manifolds, to loads
that are given as histories: impacts, records and random loads. The method is Chapters 3 and 4 of the thesis, its implementation
Chapter 5 and the identification Chapter 7.

## From the full model to the reduced model

From a full model with ``N`` unknowns ``\mathbf x`` and ``L`` loads,

```math
\sum_{k=0}^{p}\mathbf A_k\,\mathbf x^{(k)}
=\mathbf F\bigl(\mathbf x,\dots,\mathbf x^{(p-1)}\bigr)
+\sum_{l=1}^{L}\mathbf G_l\bigl(\mathbf x,\dots,\mathbf x^{(p-1)}\bigr)\,\dot B_l ,
\qquad \mathbf x\in\mathbb R^{N},
```

to a reduced model with ``n \ll N`` master coordinates ``\mathbf z``,

```math
\mathbf x=\mathbf W(\mathbf z,t)=\sum_{\gamma,w}\mathbf W_{\gamma,w}\,\mathbf z^{\gamma}\,\mathcal Z_{w}(t),
\qquad
\dot{\mathbf z}=\mathbf R(\mathbf z,t)=\sum_{\gamma,w}\mathbf R_{\gamma,w}\,\mathbf z^{\gamma}\,\mathcal Z_{w}(t),
\qquad \mathbf z\in\mathbb C^{n}.
```

For a structure ``p = 2``, with the mass, damping and stiffness matrices as ``\mathbf A_2``, ``\mathbf A_1``, ``\mathbf A_0``. Each
load ``l`` acts through its driver ``B_l(t)``, the integral of the load over time: an impulse is a jump of the driver, white noise
its Brownian increments. Its operator ``\mathbf G_l(\mathbf x,\dot{\mathbf x})=\mathbf g_l+\mathbf G^{1}_l\mathbf x+\dots`` has
the force vector ``\mathbf g_l`` as its constant part; the terms in the state change a stiffness or a damping, so the load
multiplies the state. In the reduced model each word ``w`` of the load has a convolution ``\mathcal Z_w``: for one load letter it
obeys ``\mathrm d\mathcal Z_{(l,\nu)}=\nu\,\mathcal Z_{(l,\nu)}\,\mathrm dt+\mathrm dB_l``, a filter of rate ``\nu`` that the
load drives. The build computes the coefficients ``\mathbf W_{\gamma,w}`` and ``\mathbf R_{\gamma,w}`` once; online the reduced
model integrates ``\mathbf z`` and the convolutions. [The method](method.md) gives each step.

```@raw html
<!-- source: the two equations are the thesis's notation table (thesis/preamble/notation.tex, \notationtable, rows "full model,
     generic", "parametrisation" and "reduced dynamics"); the load operator and its parts: chapters/ch04 l. 31-42 (Section 4.1);
     the driver, the impulse as its jump and white noise as Brownian increments: ch04 l. 48-50; the one-letter convolution:
     ch04 eq. (ch5-zdef), l. 778-784 (Section 4.5.1) -->
```

## What it does

```@raw html
<div class="morfe-tiles">
  <div class="morfe-tile">
    <div class="morfe-num">01 · Section 4.1</div>
    <h3>Loads that change in time</h3>
    <p>A force, a ground motion or a pressure given as a history, not as the output of a small autonomous system. One build serves
    every history of the loads that act at the same places.</p>
    <a class="morfe-more" href="tutorials/tower.html">Television tower →</a>
  </div>
  <div class="morfe-tile">
    <div class="morfe-num">02 · Section 4.1</div>
    <h3>Loads that multiply the state</h3>
    <p>A load that changes a stiffness or a damping, such as the vertical motion of a tower's base or a spring that varies in
    time. The load projected onto the masters misses what it does to the slaves.</p>
    <a class="morfe-more" href="tutorials/two_masses.html">Two masses →</a>
  </div>
  <div class="morfe-tile">
    <div class="morfe-num">03 · Section 4.1.1</div>
    <h3>Impacts</h3>
    <p>An impact as the limit of ever shorter pulses of the same impulse. Across it the reduced coordinates and the convolutions
    jump, and together their jumps are the jump of the full model.</p>
    <a class="morfe-more" href="tutorials/arch.html">Shallow arch →</a>
  </div>
  <div class="morfe-tile">
    <div class="morfe-num">04 · Section 4.1.2</div>
    <h3>Random loads</h3>
    <p>White noise as the increments of a Brownian driver, in the Stratonovich interpretation, and random roads; the mean and the
    variance of a response from the coefficients, without sampled paths.</p>
    <a class="morfe-more" href="tutorials/chain_moments.html">Mean and variance of a chain →</a>
  </div>
  <div class="morfe-tile">
    <div class="morfe-num">05 · Chapter 7</div>
    <h3>Identification from records</h3>
    <p>Where no equations are at hand, a reduced model of the same form is identified from records of the loads and of the
    sensors, then simulated from rest along new loads.</p>
    <a class="morfe-more" href="tutorials/hammer_beam.html">Hammer beam →</a>
  </div>
  <div class="morfe-tile">
    <div class="morfe-num">06 · Section 5.1</div>
    <h3>Built on MORFE.jl</h3>
    <p>The direct parametrisation of MORFE.jl, extended to loads given as histories. The mesh examples take their finite
    element operators from MORFEFerrite.jl.</p>
    <a class="morfe-more" href="https://morfeproject.github.io/MORFE.jl/">MORFE.jl's website →</a>
  </div>
</div>
<!-- source: tile sections from candidate_1214_notes/THESIS_SECTIONS.md (4.1 The driven model and what a projection loses; 4.1.1
     Transients; 4.1.2 Brownian motion and the Stratonovich interpretation; Chapter 7 Data-Driven Identification; 5.1 Extension of
     MORFE.jl). "simulated from rest along new loads": ch07 l. 36 and ch07 l. 59. Impact as a limit of pulses: ch04 l. 78-80,
     Appendix D.1; the jumps: ch04 l. 1190-1192 (Section 4.7). Not a small autonomous system: ch01 l. 35.
     Mean and variance without sampling: Appendix D.6. -->
```

## Get started

MORFE.jl is in Julia's package registry, as [its website](https://morfeproject.github.io/MORFE.jl/) says on its installation page;
this package is not registered. Add MORFE.jl at the tag this package was tested with, then this package by its address:

```jl
using Pkg
Pkg.add(name = "MORFE", version = "0.2.1")
Pkg.add(url = "https://github.com/Paulomen2712/MORFETransients.jl", rev = "main")
```

A MORFE.jl user keeps the model and the calls they know, and adds the loads. The smallest example: two masses, a cubic spring and a
force pulse on the first mass. The in-phase mode is the master; the package keeps the out-of-phase mode as a slave.

```jl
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

It prints `largest displacements: [0.1251, 0.1261]`. [Getting started](tutorials/getting_started.md) runs it line by line, says
what each call returns, and how to get the examples and their data.

```@raw html
<!-- source: the install lines and the example are those of docs/src/tutorials/getting_started.md (its julia block and its
     text block), shown here in a jl fence so that nothing on this page runs. Registration: MORFE.jl/website/tutorials/
     installation.html ("add MORFE from the package registry"); this package: candidate_1214/README.md "Install". -->
```

## One build, the full model and the other reduced models

![Figure 6.15 of the thesis: the crown of the shallow arch after a short pulse, the full model, the words with one and with three master pairs, and static condensation](assets/thesis/arch_impact_history.png)

*Figure 6.15 of the thesis (Section 6.5.2).* A shallow arch of 4 977 unknowns, struck at its crown by the largest of three short
pulses. With three master pairs the reduced model has 6 master coordinates and 420 convolutions, and the words follow the crown at a
relative error of ``1.4 \times 10^{-3}`` against the full model. One master pair parts from the full model within the first periods,
and static condensation with four pairs stays far above the words (right: each model's error per master period). The [arch's page](tutorials/arch.md)
builds this model in the script.

```@raw html
<!-- source: figure thesis/figures/ch06/arch_impact_history.pdf = Figure 6.15 (fig:E-arch-record, THESIS_LABELS.txt), PNG made by
     a page writer (partC/assets/thesis/arch_impact_history.png), copied here; recorded in partC/site_figures_home.md.
     4 977 unknowns: \sAArDof in thesis/numbers/numbers_story_A.tex = 4\,977 (Table 6.4, ch06 l. 433, 438).
     6 and 420 states: Table 6.4 (tab:E-arch-setup), ch06 l. 438. "largest of the three pulses", 0.8 h: Figure 6.15 caption, ch06 l. 452.
     1.4e-3: \sEvArRayWC in thesis/numbers/numbers_text_0212e.tex = 1.4\times10^{-3}, ch06 l. 447 (Section 6.5.2).
     one pair parts from the full model within the first periods: ch06 l. 446-447; static condensation, 4 pairs: the figure's legend. -->
```

## Where to start

| you want to | read |
|:--|:--|
| install the package and run the smallest example | [Getting started](tutorials/getting_started.md) |
| understand what the build computes | [The method on one page](method.md) |
| start from a MORFE.jl model | [Coming from MORFE.jl](howto/from_morfe.md), [Building a model with loads](tutorials/model_with_loads.md) |
| start from a mesh | [From a mesh to a reduced model under an impact](tutorials/clamped_beam.md) |
| see every example with its picture, level and run time | [The examples](tutorials/index.md) |
| see the method on a structure you can follow by hand | [Two masses](tutorials/two_masses.md) |
| reduce a finite element model under a load history | [Arch](tutorials/arch.md), [Tower](tutorials/tower.md), [Blade](tutorials/blade.md) |
| reduce under random loads | [Car on a rough road](tutorials/car.md), [Mean and variance of a chain](tutorials/chain_moments.md) |
| identify a model from records | [Swimmer](tutorials/swimmer.md), [Hammer beam](tutorials/hammer_beam.md), [Tower identified](tutorials/tower_identification.md) |
| find the function for a task | [Which function for which task](howto/index.md) |
| choose masters, kept slaves and orders | [How to choose](howto/choosing.md) |
| understand a warning or a wrong result | [What goes wrong and why](howto/troubles.md) |
| see the response as a series in iterated integrals | [The plain-words library](tutorials/plain_words.md) |
| cite the package | [Publications and citing](publications.md) |

## The examples and their run times

Each example page is one walkthrough of the repository's `examples` folder, written out for a reader; every page's code was run and what it prints
compared with what the page states. The times below were measured one page at a time, with the package already compiled, on a
laptop of 2019. The first use of the package on a machine adds its
compilation.

| page | level | stored data | run time |
|:--|:--|:--|--:|
| [Getting started](tutorials/getting_started.md) | first steps | none | 12 s |
| [Two masses](tutorials/two_masses.md) | first steps | none | 17 s |
| [Car on a rough road](tutorials/car.md) | first steps | none | 152 s |
| [Shallow arch](tutorials/arch.md) | a mesh example | data bundle | 135 s |
| [Television tower](tutorials/tower.md) | a mesh example | data bundle | 60 s |
| [Turbine blade](tutorials/blade.md) | a mesh example | data bundle | 65 s |
| [Swimmer](tutorials/swimmer.md) | identification | data bundle | 47 s |
| [Hammer beam](tutorials/hammer_beam.md) | identification | data bundle | 166 s |
| [Tower identified](tutorials/tower_identification.md) | identification | data bundle | 70 s |
| [Mean and variance of a chain](tutorials/chain_moments.md) | first steps | none | about a minute |

The data bundle downloads by itself the first time a walkthrough needs it; see [Getting started](tutorials/getting_started.md).

```@raw html
<!-- source: run times: code_review_1214/topics/FIRST_USER.md, table "The walkthroughs as a first-time user meets them"
     (docs/check_tutorials.jl, one page at a time, offline, with the local data bundle; coordinator's run of 14 Dec, 02:08-02:22,
     also WEBSITE.md l. 9): getting_started 12 s, two_masses 17 s, car 152 s, arch 135 s, tower 60 s, blade 65 s, swimmer 47 s,
     hammer_beam 166 s, tower_identification 70 s. "with the package already compiled": the work order of 14 Dec, Part C (night
     order to this writer). chain_moments "about a minute": the night order (the page is new and not yet in that run).
     Which pages need the data bundle: WEBSITE.md section 2 item 6 and FIRST_USER.md step 5 (six of eight; two masses and car
     run without it). -->
```

## The parts of the package

| part | what it holds |
|:--|:--|
| the structure and its loads | MORFE.jl's `NthOrderModel` or [`SparseModelOperators`](@ref), [`Load`](@ref), [`sensors`](@ref) |
| the build | [`parametrise`](@ref), [`kept_slaves`](@ref), [`spectral_pair`](@ref) |
| reading it in MORFE.jl's types | [`reduced_dynamics`](@ref), [`parametrisation`](@ref), [`load_terms`](@ref) |
| the reduced model online | [`integrate_product`](@ref), [`ImpactTrain`](@ref), [`integrate_product_noise`](@ref) |
| the full model as reference | [`integrate_full_order`](@ref), [`reference_with_floor`](@ref) |
| statistics without sampling | the module `MORFETransients.ResponseStatistics` |
| identification | [`identify_linear_start`](@ref), [`masters_by_share`](@ref), [`refine`](@ref), [`simulate`](@ref) |
| the plain-words library | `lib/MORFETransientsWords`, the series in iterated integrals |

## The thesis and MORFE.jl

The package was written for the thesis
P. M. F. d. S. Saraiva, "Parametrisation Method for Reduced Order Modelling Nonlinear Multiphysical Systems with
Transient and Stochastic Excitations", Master's thesis, Technische Universität München, 2026.
Every page of this site names the thesis's chapter and section that it follows.

[MORFE.jl's website](https://morfeproject.github.io/MORFE.jl/) explains the direct parametrisation without loads, with its own
tutorials. To cite the package, the thesis and the papers of the method, see [Publications and citing](publications.md).
Licence: MIT.
