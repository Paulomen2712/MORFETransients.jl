# A television tower under an earthquake


!!! info "What this page covers"
    A mesh model of a slender tower shaken at its base by both motions of a recorded earthquake. A stored build of the words follows
    the tip drift and the base shear; the load projected cannot see the vertical motion. Thesis:
    Section 6.3, "Television tower under an earthquake". Run time: about a minute with the data bundle (60 s on a laptop of 2019).

This page follows `examples/tower/walkthrough.jl`. It assembles the mesh's operators and loads a stored reduced model. It reads
15 MB of the data bundle:

```
julia --project=examples examples/tower/walkthrough.jl
```

## The structure and the load

The tower is a slender cantilever with a heavy ball near its top, shaken at its base (Figure 6.4 of the thesis). A horizontal motion
bends it; a vertical one has no projection on the bending modes, yet changes the drift through the coupling of bending and axial
deformation, a load that only the slaves carry. The displacements ``x`` relative to the base obey

```math
M \ddot x + C \dot x + K x + f_2(x, x) + f_3(x, x, x) = g_H\, a_H(t) + g_V\, a_V(t)
```

``a_H`` and ``a_V`` are the horizontal and the vertical ground acceleration, and ``g_H``, ``g_V`` the forces of inertia of a unit
acceleration in each direction, ``g_H = -[M_{11}\ M_{12}]\,\iota`` with ``\iota`` the rigid displacement of the free and the
support unknowns. Two loads, two load letters. Units: mm, N, ms.

![Figure 6.4 of the thesis: the tower's mesh, its first two bending shapes and the section through the ball](../assets/thesis/tower_mesh_shapes_readouts.png)

Figure 6.4 of the thesis: the mesh, two bending shapes, the section through the ball.

The table gives the tower at full size. The runs use a model 624 times smaller, without self-weight, so every ratio holds at full size.

| quantity (Table 6.2 of the thesis) | value |
|:--|:--|
| height; section at the base, at 125 m; mast | 140 m; 6.9 by 8.9 m, 5.6 by 7.3 m; 15 m, 1.7 by 2.2 m |
| mass of the tower; of it the ball | 23 100 t; 9 650 t |
| material: ``E``, ``\nu``, ``\rho`` | 160 GPa, 0.22, 2 320 kg/m³ |
| mesh | quadratic hexahedra, ``3\times3`` across the section, 8 232 unknowns |
| damping | Rayleigh, ratios 0.0108 and 0.0113 on modes 1 and 3 |
| first frequency | bending, 0.358 Hz (223.6 Hz on the small model) |
| masters | modes 1 and 3, the bending pairs in the plane of shaking; master order 7 |
| kept slaves | seven bending modes that the horizontal load drives; the three that the vertical load drives most; joint order 3, two load letters |
| states | 4 and 400 in the reduced model: masters and convolutions |
| records | Hector Mine 1999, horizontal and vertical; GM14, with and without a vertical motion; six master periods |
| step | ``T_m/400``; reference ``T_m/1600`` on GM14, ``T_m/400`` on Hector Mine |

```@raw html
<!-- source: Table 6.2 (ch06 l. 180-198); \sATvDof = 8 232 (numbers_story_A.tex); \sETvZetaA 0.0108, \sETvZetaB 0.0113 (numbers_story_E.tex); 624: ch06 l. 206; tower.log "first bending frequency 223.6 Hz" -->
```

## The model

`model.jl` defines `ball_setup`, which reads the mesh, assembles the model with MORFEFerrite.jl and computes the lowest modes. It
returns a named tuple with the size `N`, the first period `T1`, the modes `Φ` and the two load vectors `gH`, `gV`. The mesh reader
prints a few `Info` lines of its own.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
need_thesis_data(@__FILE__)                                                   # the stored data, downloaded at the first run
using MORFETransients, Statistics
using MORFETransients.OnlineIntegration: integrate_product
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "loads.jl"))
LinearAlgebra.BLAS.set_num_threads(1)
S = ball_setup(; nev = 24);
T1 = S.T1
println(S.N, " unknowns; first bending frequency ", round(1000 / T1; digits = 1), " Hz")
```

## The load

The earthquake of Hector Mine, California, 1999: the horizontal and the vertical motion at the station Montecito Memorial Park of the
U.S. Geological Survey. The model is 224 mm tall, so the record is played 624 times faster. Its tip drift is linear to a relative
0.00015 at the recorded size, so both motions are raised 59.6 times, to a peak of about 7.5 g. The readings are linear in
between. `X` holds both accelerations at the ends and the middle of 2 400
steps, six master periods.

```@raw html
<!-- source: ch06 l. 202-208 (Montecito Memorial Park; 0.00015; 59.6; about 7.5 g) -->
```

```julia
quake = thesis_data("tower", "hector_mine")
function table(file)
    (L = filter(l -> !startswith(l, "#"), readlines(file));
        (split(L[1], ","),
            reduce(hcat, [parse.(Float64, split(l, ",")) for l in L[2:end]])))
end
_, record = table(joinpath(quake, "record_B.csv"))                          # rows: time (ms), horizontal, vertical (mm/ms²)
const dt = record[1, 2]                                                     # the record's own step, 0.0447 ms
function between(t, a)
    (k = floor(Int, t / dt + 1e-9);
        k + 2 > length(a) ? 0.0 :
        a[k + 1] + (a[k + 2] - a[k + 1]) * clamp(t / dt - k, 0, 1))
end
h = T1 / 400;
n = 2400                                                      # 400 steps per master period, six periods
X = [between((j - 1) * h / 2, record[i, :]) for j in 1:(2n + 1), i in 2:3]  # at the ends and the middle of every step
println("peaks: horizontal ", round(maximum(abs, X[:, 1]); digits = 1),
    ", vertical ", round(maximum(abs, X[:, 2]); digits = 1), " mm/ms²")
```

## The masters and the kept slaves

The masters are modes 1 and 3, the bending pairs in the plane of shaking. The vertical motion does not push them: only slaves carry
it. Ten slaves are kept: the bending modes 6, 9, 12, 14, 18, 19 and 23 that the horizontal load drives, and the modes 8, 15 and 24
that the vertical load drives most. The slowest kept slave decays 59 times as fast as the first master, so every convolution decays
(Eq. (4.25) of the thesis). The loop prints each motion's component on modes 1, 3 and 8: the horizontal one
drives the masters, the vertical one mode 8 alone.

```@raw html
<!-- source: ch06 l. 210 (59 times) -->
```

```julia
for (name, g) in (("horizontal", S.gH), ("vertical", S.gV))
    println(rpad(name, 11), "load on modes 1, 3, 8: ",
        join([round(abs(S.Φ[:, j]' * g); sigdigits = 2) for j in (1, 3, 8)], ", "))
end
```

## The build

Master order seven, joint order three, at most two load letters. The build takes longer than a walkthrough should, so the stored one
is loaded. `reduced_model.jl joint=3 letter=2` makes it again with [`parametrise`](@ref). The loaded object is a
[`ProductParametrisation`](@ref), the same type the build returns.

```julia
using Serialization
pc = deserialize(joinpath(INV, "night_2026-11-25", "runs", "ball_vh_prom1-3_wc_l2_p7_q3.jls"))
println("loaded: 4 master coordinates and ", length(pc.rates),
    " convolutions, for ", S.N, " unknowns")
projected = load_projected(pc)                                              # the same build without its convolutions
```

## One run, and the stored full model

The sensors of the build are the tip drift (row 1 of `obs`) and the base shear (row 3). The full model's run at the same step is
stored. It took twenty minutes, and `full_model.jl` makes such runs. The thesis prints no number for these two errors: they are the
points at the record's own size of its Figure 6.6, words at joint order three against the full model at the same step (0.0013 and
0.048). Against a reference extrapolated from finer steps the tip drift's error is ``7.8\times10^{-4}``. The full model's own step error at
``T_m/400``, ``7.3\times10^{-4}`` in the tip drift and 0.013 in the base shear, bounds how fine the gates are.

```@raw html
<!-- thesis/figures/ch06/src/tower_error_by_joint_order.csv, size 1.0: 0.00133715, 0.0484701; extrapolated 0.000783819; full model's own step error, T_m/400 against T_m/800: tip 0.000726765, base shear 0.0131785 -->
```

```julia
seconds = @elapsed y = integrate_product(pc, h, X).obs
println("words: ", round(seconds; digits = 2), " s, with compilation")
yp = integrate_product(projected, h, X).obs
head, F = table(joinpath(quake, "fom", "s1_HV_npt400", "obs.csv"))
full = Dict(1 => F[findfirst(==("tip_drift_mm"), head), :], 3 =>
    F[findfirst(==("base_shear_N"), head), :])
for (i, name) in ((1, "tip drift"), (3, "base shear"))
    println(name, ", relative error with the load projected: ",
        round(relative_l2(yp[i, :], full[i]); sigdigits = 3))
end
source = "Figure 6.6 of the thesis plots"
gate("relative error of the words, tip drift", relative_l2(y[1, :], full[1]), 0.0013; source)
gate("relative error of the words, base shear", relative_l2(y[3, :], full[3]), 0.048; source)
```

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "tower.csv")
write_record(file; title = "Hector Mine 1999, both motions", time = (0:n) .* h,
    time_label = "time (ms)", load_label = "acceleration (mm/ms²)",
    response_label = "tip drift (mm) | base shear (N)", period = T1, loads = [
        "horizontal" => X[1:2:end, 1], "vertical" => X[1:2:end, 2]],
    responses = [("$m: $name" => v for (i, name) in ((1, "tip drift"), (3, "base shear"))
    for (m, v) in (("full model", full[i]), ("load projected", yp[i, :]), (
        "words", y[i, :])))...])
draw(file)
```

## What it prints

The components below ``10^{-12}`` are round-off and differ between machines, so the page leaves them out.

```text
8232 unknowns; first bending frequency 223.6 Hz
peaks: horizontal 45.5, vertical 14.1 mm/ms²
horizontal load on modes 1, 3, 8: 8.1, 3.8, …
vertical   load on modes 1, 3, 8: …, …, 8.8
loaded: 4 master coordinates and 400 convolutions, for 8232 unknowns
words: … s, with compilation
tip drift, relative error with the load projected: 0.00922
base shear, relative error with the load projected: 0.208
GATE relative error of the words, tip drift: 0.0013371, Figure 6.6 of the thesis plots 0.0013  PASS
GATE relative error of the words, base shear: 0.04847, Figure 6.6 of the thesis plots 0.048  PASS
```

The load projected misses the tip drift by 0.9 % and the base shear by 21 %. The kept slaves bring them to 0.13 % and 4.8 %.
Four master coordinates and 400 convolutions stand for 8 232 unknowns.

![Tip drift and base shear: the full model, the load projected and the reduced model](../assets/tower_response.png)

## To change

- **Another earthquake.** Two accelerations at every half step, in the two columns of `X`, and `integrate_product` again. The build
  holds for every pair of base motions. `loads.jl` reads the synthetic motion GM14 of the thesis (`record_acceleration`).
- **The vertical motion alone.** It gives no tip drift. The drift it adds to the horizontal motion is the product of the two
  loads, a term with two load letters.
- **Another build.** `reduced_model.jl` makes builds with other orders and other kept slaves, in some minutes each.

## What the thesis shows

**The vertical motion's increment (Section 6.3.2).** The vertical motion adds about a hundredth to the tip drift. Alone it leaves
the tip at round-off: the increment is the interaction of the two motions, zero in every model linear in the load. The load projected
gives none; the words follow it through the three slaves of the vertical load. Without the seven slaves of the horizontal load the
base-shear error rises fourfold, while the tip-drift error stays below 0.002.

![Figure 6.5 of the thesis: the tip drift's increment from the vertical motion](../assets/thesis/tower_vertical_increment_recorded.png)

Figure 6.5 of the thesis: the ground accelerations and the tip drift's increment from the vertical motion.

**Joint order and size of the motion (Section 6.3.3).** Figure 6.6 scales both motions by a factor ``s``. At the record's size the
tip-drift error falls with each joint order: ``9.2\times10^{-3}``, ``2.7\times10^{-3}`` and ``1.3\times10^{-3}`` at joint orders
one to three; joint order one stays at the load projected's level. Static condensation and plain Galerkin on eight pairs reach
0.091 and 1.29. In the base shear: words 0.048, load projected 0.21, static condensation 0.48, plain Galerkin 1.7; it does not
follow the joint order.

```@raw html
<!-- source: ch06 l. 220-236, 239-243; tower_error_by_joint_order.csv, size 1.0, T_m/400: tip 0.00916756, 0.00272824, 0.00133715, 0.00921953, 0.0906884, 1.28629; base shear 0.0484701, 0.207801, 0.477241, 1.70008 -->
```

![Figure 6.6 of the thesis: tip-drift and base-shear error against the factor on the record, by joint order](../assets/thesis/tower_error_by_joint_order.png)

Figure 6.6 of the thesis: tip-drift and base-shear error against the factor ``s``, by joint order; filled markers against the
extrapolated reference.

**Statistics over the set of motions (Section 6.3.4).** Each of the data set's 100 motions acts horizontally, alone and with ten
others vertically: 1 000 pairs, one build. On twenty reference runs the words follow the tip drift to the reference's own error,
nearly two orders of magnitude below the load projected, and their median base-shear error is a sixth of the load projected's. Over eleven records the next best model lies 3 to 82 times
above the words (Appendix C).

![Figure 6.7 of the thesis: one build over 1 000 pairs of ground motions](../assets/thesis/tower_ensemble_of_motion_pairs.png)

Figure 6.7 of the thesis: errors on the reference runs, and the peak base shear.

The words keep the tip drift's power where the load projected loses it; above 15.6 Hz, among the slaves left out, their PSD is
more than twice the full model's.

```@raw html
<!-- source: ch06 l. 261-262 (3 to 82), l. 272-283 (100, 1 000, twenty, a sixth), l. 284-287 (15.6 Hz) -->
```

![Figure 6.8 of the thesis: PSD of the tip drift and of the base shear](../assets/thesis/tower_spectra_reference_runs.png)

Figure 6.8 of the thesis: the PSD of the tip drift and of the base shear on the twenty reference runs.

## The cost

The build is offline and stored. Online, per master period on this record, the words with two letters at joint order three take
0.40 s, static condensation on four pairs ``5.5\times10^{-4}`` s, and the full model 203 s (stored for GM14): the words cost several
hundred times static condensation, at a far lower error, and two to three orders of magnitude less than the full model. Without a full model, the difference of two successive joint orders
estimates the tip drift's error within a factor of two.

```@raw html
<!-- source: error_against_online_cost_by_family.csv, tower: words two letters o_w=3 0.4030554; static condensation 4 0.0005548833; full model 202.8; ch06 l. 557-563 -->
```

![Figure 6.22 of the thesis: error against online cost on the tower, the blade and the arch](../assets/thesis/error_against_online_cost_by_family.png)

Figure 6.22 of the thesis: the tip-drift error (left panel) against the online time per master period.

## Recap

- Base excitation enters as inertia loads ``g_H``, ``g_V``, one load letter per ground motion.
- The vertical motion reaches no master: three kept slaves carry it, and the load projected misses its increment.
- A stored build of 4 master coordinates and 400 convolutions stands for 8 232 unknowns, for any pair of motions.
- At the record's size the words' error falls with each joint order in the tip drift, not in the base shear.
- One build gives the distribution of the peaks over 1 000 pairs of motions.

## Where to next?

- [Tower identification](tower_identification.md): a coarser model of the same tower, identified from records instead of built.
- [Shallow arch](arch.md): a mesh model built inside the script, and the damping law that decides whether the convolutions decay.
