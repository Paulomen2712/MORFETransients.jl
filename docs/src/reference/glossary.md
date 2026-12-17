# The code's words and the thesis's words

The code was written while the thesis's vocabulary was still being settled, and some names and docstrings keep older
words. This table maps them to the words of the thesis and to the section that defines each.

```@raw html
<!-- source: section numbers from candidate_1214_notes/THESIS_LABELS.txt (Thesis.aux of 13 Dec) and THESIS_SECTIONS.md; word list from code_review_1214/topics/YARDSTICK.md section 2 -->
```

## The model and the loads

| In the code | In the thesis | Thesis section |
|:------------|:--------------|:---------------|
| full-order model, full-order reference, `integrate_full_order` | full model | 2.2, 3.1 |
| letter (in docstrings: a load) | load ``l`` with load vector ``\mathbf G_l``; its driver ``B_l`` | 4.1 |
| letter (index of a word), time letter `0`, noise letter or load letter `l` | letter: time letter ``0``, load letter ``l`` | 4.2.1 |
| drift letter, drift tower | time letter; the time letters of a word | 4.2.1, 4.5.1 |
| letter rates `X`, `dX` | the load ``\dot B_l``, the driver's increment ``\mathrm dB_l`` | 4.1 |
| noise (as the load), `integrate_product_noise`, `BrownianSampler` | load with a Brownian driver | 4.1.2 |
| hit, `ImpactTrain`, `sampling = :hit` | impact (an impulse of the load) | 4.1.1 |
| letters that multiply the state, `multiplies_state` | a load that multiplies the state, ``\mathbf G_{l,\mathrm x}\mathbf x + \mathbf G_{l,\mathrm v}\dot{\mathbf x}`` | 4.1 |
| the load projected on the master, `projected` | load projected | 4.1.3 |

## The build

| In the code | In the thesis | Thesis section |
|:------------|:--------------|:---------------|
| chart, word chart, product chart, `ProductParametrisation` | parametrisation ``\mathbf W`` and reduced dynamics ``\mathbf R`` (in product form) | 4.2, 5.3 |
| master, master pair, `master` | masters, master coordinates ``\mathbf z`` | 3.3 |
| kernel, kernel modes, `kernel` argument, `kernel_levels`, `kept_slaves` | kept slaves ``\mathcal K`` | 4.5.2, 4.7 |
| master order, `master_order` | order ``o`` | 4.7 |
| joint degree ``q``, `joint_order` | joint order ``o_{\mathrm w}`` | 4.7 |
| letter order, `max_load_letters` | largest number of load letters ``r_{\max}`` | 4.7 |
| word, kernel word | word ``w``; convolution ``\mathcal Z_w`` with rate ``\mu_w`` | 4.5.1 |
| signature, Stratonovich polynomial, `iterated_stratonovich_integrals` | iterated integrals ``J_I`` | 4.2.1 |
| blocks ``(r, \gamma)`` | pairs ``(\gamma, w)`` | 4.4, 4.5.2 |
| factors, atoms ``Y_a`` | product-form functions ``P^{(r)}_{\gamma,j}`` | 5.3 |
| homogeneous factor | homogeneous pair | 4.5.2 |
| time channel, driving channel | time block, load block of the invariance equation | 4.3 |
| graph style | graph style | 3.4, 4.6 |
| pre-build screen, `resonance_screen`, `decay_condition` | the condition for bounded convolutions and its ratio (Eqs. (4.25), (4.26)); outer resonance | 4.6, 4.8 |
| admissible set, `admissible_sets` | master sets that meet the condition | 4.6 |

## The run and its checks

| In the code | In the thesis | Thesis section |
|:------------|:--------------|:---------------|
| evaluator, `integrate_product` | online integration | 5.4 |
| invariance residual, `invariance_error_residual` | invariance residual | 3.5, 4.7 |
| range indicator, `range_indicator`, `product_range_ratios` | the range of the series (a check, no bound) | 4.8 |
| deterministic shadow, `deterministic_shadow` | the autonomous parametrisation with the load projected | 4.1.3 |

## The identification

| In the code | In the thesis | Thesis section |
|:------------|:--------------|:---------------|
| fit, fitted word parametrisation, `IdentifiedModel`, `identify` | identification, identified model | 7.1, 7.3 |
| free run, `simulate` | the identified model simulated from rest along the loads | 7.1 |
| free-run loss, `simulation_loss` | loss ``\mathcal L`` | 7.2 |
| readout, sensors | readout ``\mathbf y`` | 7.1 |
| kernel features, convolution columns | the products ``\mathbf z^\gamma\mathcal Z_w`` of the readout | 7.1, 7.2 |
| masters by share, `masters_by_share` | master pairs chosen by their share of the response | 7.3 |
| joint refinement, `refine` | joint refinement (Levenberg–Marquardt) | 7.3 |
