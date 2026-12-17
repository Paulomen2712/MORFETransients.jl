# The examples

Each page follows one walkthrough of the repository's `examples` folder and the section of the thesis that the example belongs to.
New to the package? Start with [Getting started](getting_started.md) (12 s, no data), then the two masses. The levels: *first
steps* (small models written by hand), *a mesh example* (a finite element model, reduced) and *identification* (a model identified
from records, without the structure's equations).

The run times were measured one page at a time, with the package already compiled, on a laptop of 2019. The pages marked "data bundle" read stored data (meshes, full-model runs, records): unpack the bundle as
[Getting started](getting_started.md) says.

```@raw html
<div class="morfe-cards">

  <a class="morfe-card" href="model_with_loads.html">
    <div class="morfe-body">
      <h3>Building a model with loads</h3>
      <p>From a MORFE.jl model to a reduced model with loads, step by step: a force, then a second load that changes a spring.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-first">first steps</span><span class="morfe-tag">no data</span></div>
    </div>
  </a>

  <a class="morfe-card" href="clamped_beam.html">
    <div class="morfe-body">
      <h3>From a mesh to a reduced model under an impact</h3>
      <p>MORFE.jl's clamped beam struck by a hammer: the mesh, the modes, the load at a node, the build and the run, against the
      full model.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-mesh">a mesh example</span><span class="morfe-tag">no data</span></div>
    </div>
  </a>

  <a class="morfe-card" href="two_masses.html">
    <img src="../assets/two_masses_response.png" alt="Two masses: response of the reduced model against the full model">
    <div class="morfe-body">
      <h3>Two masses</h3>
      <p>The whole method on two degrees of freedom: a force and a spring that changes in time, one master pair and one kept
      slave, against the full model and the load projected.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-first">first steps</span><span class="morfe-tag">Chapters 3–4, Section 4.7</span><span class="morfe-tag">17 s</span><span class="morfe-tag">no data</span></div>
    </div>
  </a>

  <a class="morfe-card" href="car.html">
    <img src="../assets/car_response.png" alt="Car on a rough road: wheel travel of the reduced model against the full car">
    <div class="morfe-body">
      <h3>Car on a rough road</h3>
      <p>A quarter car with cubic springs on 50 random roads: one build for every road, and the power of the wheel travel in the
      wheel mode's band against the full car.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-first">first steps</span><span class="morfe-tag">Section 6.2</span><span class="morfe-tag">152 s</span><span class="morfe-tag">no data</span></div>
    </div>
  </a>

  <a class="morfe-card" href="arch.html">
    <img src="../assets/arch_response.png" alt="Shallow arch: crown of the reduced model against the full model">
    <div class="morfe-body">
      <h3>Shallow arch</h3>
      <p>A finite element arch of 4 977 unknowns, assembled and reduced in the script, struck at its crown by a short pulse: three
      master pairs and their kept slaves against the full model.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-mesh">a mesh example</span><span class="morfe-tag">Section 6.5</span><span class="morfe-tag">135 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="tower.html">
    <img src="../assets/tower_response.png" alt="Television tower: tip drift of the reduced model against the full model">
    <div class="morfe-body">
      <h3>Television tower</h3>
      <p>A slender tower of 8 232 unknowns under the horizontal and the vertical motion of a recorded earthquake: a stored build
      follows the tip drift, where the vertical motion reaches only the slaves.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-mesh">a mesh example</span><span class="morfe-tag">Section 6.3</span><span class="morfe-tag">60 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="blade.html">
    <img src="../assets/blade_response.png" alt="Turbine blade: tip of the reduced model against the full model">
    <div class="morfe-body">
      <h3>Turbine blade</h3>
      <p>A twisted blade of 8 910 unknowns under a pressure pulse on one face: one stored build for many loads, against the stored
      full model and the load projected.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-mesh">a mesh example</span><span class="morfe-tag">Section 6.4</span><span class="morfe-tag">65 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="swimmer.html">
    <img src="../assets/swimmer_response.png" alt="Swimmer: identified model against the record">
    <div class="morfe-body">
      <h3>Swimmer</h3>
      <p>A three-link swimmer under two torques, identified from two sensors: the rates read from a record, the other sensor as a
      sum of 63 words.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-id">identification</span><span class="morfe-tag">Section 7.3</span><span class="morfe-tag">47 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="hammer_beam.html">
    <img src="../assets/hammer_beam_response.png" alt="Hammer beam: identified model against a test record">
    <div class="morfe-body">
      <h3>Hammer beam</h3>
      <p>A clamped beam struck by hammers: four master pairs identified from three sensors, then simulated on four test
      records not used in training.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-id">identification</span><span class="morfe-tag">Section 8.1</span><span class="morfe-tag">166 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="tower_identification.html">
    <img src="../assets/tower_identification_response.png" alt="Tower identified: tip drift of the identified model against a test record">
    <div class="morfe-body">
      <h3>Tower identified</h3>
      <p>The tower identified from the ground acceleration and the tip drift alone, with one master pair, and simulated on 15 test
      records not used in training.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-id">identification</span><span class="morfe-tag">Section 8.2</span><span class="morfe-tag">70 s</span><span class="morfe-tag">data bundle</span></div>
    </div>
  </a>

  <a class="morfe-card" href="chain_moments.html">
    <img src="../assets/thesis/chain_moments.png" alt="Chain of six masses: mean shift and variance of the tip from the words against sampled paths">
    <div class="morfe-body">
      <h3>Mean and variance of a chain without sampling</h3>
      <p>A chain of six masses whose ground spring is modulated by white noise, a random load that multiplies the state: the mean
      and the variance of the tip from the words, against paths drawn with a Brownian driver.</p>
      <div class="morfe-meta"><span class="morfe-tag morfe-level-random">first steps · random load</span><span class="morfe-tag">Appendix D.6, Example D.1</span><span class="morfe-tag">about a minute</span><span class="morfe-tag">no data</span></div>
    </div>
  </a>

</div>
<!-- sources of the cards:
     run times: code_review_1214/topics/FIRST_USER.md, table "The walkthroughs as a first-time user meets them" (check_tutorials.jl,
       coordinator's run of 14 Dec 02:08-02:22): getting_started 12 s, two_masses 17 s, car 152 s, arch 135 s, tower 60 s, blade 65 s,
       swimmer 47 s, hammer_beam 166 s, tower_identification 70 s; chain_moments "about a minute": the night order of 14 Dec (new page).
     data bundle or none: code_review_1214/topics/WEBSITE.md section 2 item 6 (two masses and car run without it); chain_moments
       reads no stored data (work order 14 Dec, Part C item 2).
     sections: candidate_1214_notes/THESIS_SECTIONS.md and THESIS_LABELS.txt: two masses = the running example of Chapters 3 and 4,
       Example 4.11 in Section 4.7 (ex:tm-written-out); car 6.2; tower 6.3; blade 6.4; arch 6.5; swimmer = example boxes of
       Chapter 7 in Section 7.3 (ex:swimmer-*); hammer beam 8.1; tower identified 8.2; chain = Appendix D.6 "Moments without
       sampling", Example D.1 (ex:chain-moments).
     car, 50 roads: mac_candidate/docs/check_tutorials_logs/car.log "over 50 roads, power in the band over the full car's: words
       1.0041, load projected 0.000514"; cubic springs: car.log "their cubic terms 250000.0 and 30000.0 N/m³".
     arch, 4 977 unknowns: arch.log "4977 unknowns; mode 3, the first symmetric one, at 283.3 Hz"; masters 3 4 8: arch.log
       "build masters 3 4 8 q = 3".
     tower, 8 232 unknowns: tower.log "8232 unknowns; first bending frequency 223.6 Hz"; vertical motion on the slaves only:
       tower.log "vertical   load on modes 1, 3, 8: 2.5e-13, 1.5e-13, 8.8" and thesis ch06 l. 164.
     blade, 8 910 unknowns: blade.log "frozen blade: 8910 free DOFs".
     swimmer, 63 words: swimmer.log "identified in 38.0 s: 63 terms"; three links, two torques, two sensors: the current home's
       table (docs_orig/src/index.md l. 46).
     hammer beam, four master pairs and four test records: hammer_beam.log "masters (pairs) [6, 1, 4, 2]" and "4 tests";
       three sensors: docs_orig/src/index.md l. 47.
     tower identified, one master pair, 15 test records: tower_identification.log "masters (pairs) [1]" and "15 tests".
     chain: six masses, ground spring of mass 1 modulated by white noise, the words against sampled paths: thesis Appendix D,
       Example D.1 (appendices/appD_mathematical_supplements.tex l. 180-187); figure thesis/figures/appD/chain_moments.pdf,
       converted with sips (partC/site_figures_home.md). -->
```

## By level

- **First steps.** [Getting started](getting_started.md), [Building a model with loads](model_with_loads.md), [Two masses](two_masses.md), [Car on a rough road](car.md),
  [Mean and variance of a chain without sampling](chain_moments.md).
- **A mesh example.** [From a mesh to a reduced model under an impact](clamped_beam.md), [Shallow arch](arch.md) (it builds the reduced model in the script),
  [Television tower](tower.md), [Turbine blade](blade.md).
- **Identification.** [Swimmer](swimmer.md), [Hammer beam](hammer_beam.md), [Tower identified](tower_identification.md).

The [plain-words library](plain_words.md) has its own page: the series in iterated integrals before its time letters are summed.
