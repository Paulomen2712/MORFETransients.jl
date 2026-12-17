# From a mesh to a reduced model under an impact

!!! info "What this page covers"
    MORFE.jl's clamped beam, from its mesh to a reduced model with MORFE.jl's and MORFEFerrite.jl's own calls, then struck by a hammer and
    compared with the full model. It needs no stored data. Run time: about two minutes. The beam is not in the thesis.

This page follows `examples/clamped_beam/walkthrough.jl`. Most of its two minutes is Julia's compilation:

```
julia --project=examples examples/clamped_beam/walkthrough.jl
```

## The beam

`model.jl` builds the beam as MORFE.jl's tutorial "From a mesh to a ROM" does: the mesh, the material, the damping and the supports go to
MORFEFerrite's `mechanical_model`. The beam is 10 thick; lengths are in micrometres, times in microseconds, forces in micronewtons.

```julia
include(joinpath(@__DIR__, "..", "common", "Walkthrough.jl"))
include(joinpath(@__DIR__, "model.jl"))
println(beam.info.n_dofs, " unknowns")
```

```text
4977 unknowns
```

## The modes

MORFE.jl's call, as in its tutorial. The first pair of modes is the master. `nev` asks for sixteen pairs of modes, so that the package can
choose the kept slaves among the other fifteen.

```julia
(; model, spectral) = build_model(beam; master = [1], nev = 16)
println("master: λ = ", round(spectral.master.eigenvalues[1]; digits = 4), " per microsecond")
```

```text
master: λ = -0.0053 + 0.5374im per microsecond
```

## The load and the sensor

The hammer strikes node 289, at midspan, in direction y, and the displacement is read at the same node. A place can also be the name of a
surface of the mesh or a point in space.

```julia
hammer_load = Load(beam; at = MID, direction = :y)
readout = sensors(beam; at = MID, direction = :y)
```

## The build

The same call as MORFE.jl's, with the loads as one more argument: order five in the masters, three in the terms with loads. The package
keeps the modes that the hammer drives most, beside the first: here five pairs. It warns that none of the candidates carries the static
response to the master's quadratic force, which is the stretching of the beam: that part does not depend on the load's history, and the
parametrisation has it without a convolution.

```julia
seconds = @elapsed reduced = parametrise(model, spectral, 5, [hammer_load]; joint_order = 3, max_load_letters = 2, sensors = readout)
println("built in ", round(seconds; digits = 1), " s")
display(reduced)
```

```text
built in … s
Reduced model (ProductParametrisation): 1 master pair, 5 kept slave pairs, 1 load, 1 sensor
  masters: λ = -0.0052888 + 0.53739im and their conjugates
  kept slaves: positions [7, 15, 21, 23, 29] in the spectrum, chosen by the package (the rule of `kept_slaves`)
  orders: master-only order p = 5 (given); order of the terms with a load q = 3 (given), at most 2 loads in one term
  90 convolutions, 346 products of them, 60 factorisations
  to read it: reduced_dynamics(reduced), parametrisation(reduced) (needs fields = true in the build), load_terms(reduced)
```

## One run

The force is a function of time: `hammer` in `loads.jl` is a smooth pulse of two microseconds, about a sixth of the first mode's period.

```julia
include(joinpath(@__DIR__, "loads.jl"))
run_words = integrate_product(reduced, hammer, (0.0, DURATION); dt = STEP)
println("largest displacement: ", round(maximum(abs, run_words.obs); digits = 3), ", the beam is ", THICKNESS, " thick")
```

```text
largest displacement: 5.073, the beam is 10.0 thick
```

## Against the full model

`full_model.jl` integrates the beam's own equations, all its unknowns, under the same force. That takes ten to twenty minutes, so its run
is stored in `full_model.csv`. The second reduced model is the usual one: the load acts on the master only.

```julia
include(joinpath(@__DIR__, "full_model.jl"))
full = reshape([parse(Float64, split(l, ',')[2]) for l in readlines(joinpath(@__DIR__, "full_model.csv"))[3:end]], 1, :)
run_projected = integrate_product(load_projected(reduced), hammer, (0.0, DURATION); dt = STEP)
error_words = relative_l2(run_words.obs, full)
error_projected = relative_l2(run_projected.obs, full)
println("relative error over five periods: words ", round(error_words; sigdigits = 3), ", load projected ", round(error_projected; sigdigits = 3))
first_period = 1:round(Int, PERIOD / STEP)
println("in the first period: words ", round(relative_l2(run_words.obs[:, first_period], full[:, first_period]); sigdigits = 3),
    ", load projected ", round(relative_l2(run_projected.obs[:, first_period], full[:, first_period]); sigdigits = 3))
```

```text
relative error over five periods: words 0.0371, load projected 0.0757
in the first period: words 0.00359, load projected 0.0851
```

The reduced model follows the impact and the period after it closely, where the model with the load projected misses the faster modes. Its
error then grows, and by the fifth period it is as large as the other's. The beam swings half its thickness, so its frequency depends on the
amplitude: the small error left by the impact shifts the frequency, and the phase drifts. A higher order in the masters does not change this;
`joint_order = 5`, with order 7 in the masters, halves the error in a build of five to ten minutes. For half the pulse the two orders agree to 0.3 %.

![Displacement at midspan: the full model, the load projected and the reduced model](../assets/clamped_beam_response.png)

The histories go to a CSV, and the CSV to three plots: the load, the responses, and each model's error in time.

```julia
file = joinpath(@__DIR__, "out", "walkthrough", "clamped_beam.csv")
write_record(file; title = "clamped beam under a hammer impact", time = run_words.t,
    time_label = "time (µs)", load_label = "force (µN)", response_label = "displacement at midspan (µm)", period = PERIOD, zoom = (0.0, PERIOD),
    loads = ["hammer" => hammer.(run_words.t)],
    responses = ["full model: midspan" => full[1, :], "load projected: midspan" => run_projected.obs[1, :], "words: midspan" => run_words.obs[1, :]])
draw(file)
```

```text
written …/examples/clamped_beam/out/walkthrough/clamped_beam_load.pdf
written …/examples/clamped_beam/out/walkthrough/clamped_beam_response.pdf
written …/examples/clamped_beam/out/walkthrough/clamped_beam_error.pdf
written …/examples/clamped_beam/out/walkthrough/clamped_beam.csv
```

## Reading the reduced model

The part without loads is MORFE.jl's: `reduced_dynamics(reduced, spectral)` is the R of `parametrise(model, spectral, 5)`. The terms that carry the load
come as a table. The first ones are the load on the two master coordinates and on the first convolution of a kept slave (slave 0 is none):

```julia
R = reduced_dynamics(reduced, spectral)
for t in first(load_terms(reduced), 3)
    println("load ", t.load, " drives ", t.drives, " ", t.number, "; slave ", t.slave, ", masters ", t.masters, ", size ", round(abs(t.coefficient); sigdigits = 3))
end
```

```text
load 1 drives master 1; slave 0, masters [0, 0], size 0.0627
load 1 drives master 2; slave 0, masters [0, 0], size 0.0627
load 1 drives convolution 1; slave 1, masters [0, 0], size 0.0179
```

## To change

- **Another impact.** Change `hammer` and run `integrate_product` again; the build does not change.
- **Another place.** `Load(beam; at = …)` with another node, a surface or a point needs a new build.
- **Two hammers.** Give two loads, and a function that returns two values: `t -> (f1(t), f2(t))`.

## Where to go next

- [Coming from MORFE.jl](../howto/from_morfe.md): the calls of the two packages side by side.
- [Shallow arch](arch.md): a mesh example of the thesis, with three master pairs.
- [How to choose masters, kept slaves and orders](../howto/choosing.md).
