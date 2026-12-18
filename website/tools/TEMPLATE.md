# The figures: which script makes which, and how to make another

| script | makes | reads |
|:--|:--|:--|
| `figures_PAGE.py` | the plots of one tutorial | `specs/PAGE/` |
| `meshes.py` | the meshes with their modes, and the runs played on them | `specs/PAGE/modes_mesh.json` and `runs/`, written by `export_mesh_*.jl` |
| `explorers.py` | the figures on which the visitor chooses among stored runs | `specs/PAGE/runs/`, written by `export_mesh_*.jl` and `export_car_levels.jl` |
| `make_live.py` | the live two masses | `specs/two_masses/online_model.json`, written by `export_online_model.jl`; check with `node check_online_model.js` |
| `schematics.py` | the animated drawings | `specs/PAGE/` |
| `make_gifs.py` | `assets/readme/*.gif` | the figures themselves, in headless Firefox (playwright) |

The Julia scripts run from the package's folder, with `--project=examples`; their first lines say how. The rest of this page is about the plots.

# A plot

One self-contained HTML file per figure, made from a small JSON spec. Run with a Python that has numpy.

```
python make_history.py SPEC.json OUT.html     time histories: load, responses, running relative error
python make_plot.py    SPEC.json OUT.html     everything else: errors, sweeps, spectra, categories, phase plots
```

From Python: `from make_history import build; build(spec, out)` and the same from `make_plot`. A file over 500 KB, or a text
with a word the site does not use, stops with an error. Paths in a spec may start with `${WORK}` (the folder that holds
`website_site`), `${STORE}`, `${DATA}`, `${FIGURES}` (the thesis's figures; set in `tools/paths.json` or the environment); other paths
are relative to the spec.

In the page (reference size 900 x 560; four panels are more comfortable at 900 x 680):

```html
<iframe class="tall" src="assets/two_masses/history.html" loading="lazy" title="Two masses: load, displacements and error"></iframe>
```

The heights are in `assets/docs.css`: class `tall` for plots, `mesh` for meshes and drawings, `live` for figures with controls.

## Histories: make_history.py

Worked example, from a walkthrough's CSV (every key but `csv` is optional):

```json
{"csv": "${WORK}/candidate_1217/examples/car/out/walkthrough/car.csv",
 "title": "Quarter car on one road", "meta": "one road at level 5",
 "load_labels": {"road under the wheel": "road elevation (mm)"}, "load_factor": 1000,
 "output_labels": {"wheel": "wheel displacement (mm)", "body": "body displacement (mm)"}, "output_factor": 1000,
 "zoom": [30, 32], "note": "One build serves every road."}
```

| key for a CSV | meaning |
|:--|:--|
| `rename` | `{"old": "new"}` for models, outputs, loads. an older CSV's "words" becomes "reduced model" and its "fitted model" "identified model" by themselves |
| `drop` | names of models, outputs or loads to leave out |
| `time_factor`, `load_factor`, `output_factor` | a number, or `{"name": number}` (new names). Give the new unit in the label too. `period` and `zoom` of the CSV are scaled with the time; a `zoom` or `period` in the spec is in the NEW unit |
| `load_labels`, `output_labels` | `{"name": "axis label (unit)"}` |
| `window` | `[a, b]` part of the record to keep, in the CSV's time. The errors are then those of that part |

| key of any history | meaning |
|:--|:--|
| `t` | list of times, or `{"start":0,"step":0.01,"n":1000}`, or `{"csv": path, "column": "time", "factor": 1, "every": 1}` |
| `loads` | `[{"name", "label", "y"}]`; loads with the same label share a panel; `"step": true` for a load constant in each step; a load that is zero all along is left out |
| `outputs` | `[{"name", "label", "models": {"full model": y, "reduced model": y, ...}, "ylim"}]`; `y` as for `t` |
| `reference` | the model the errors are measured against; default "full model", else "measured", else "sampled" |
| `period` | window of the running error, in the unit of `t` (one master period); no period, no error panel |
| `period_name` | text of the heading, such as `"one master period"` |
| `zoom` | `[a, b]`; default one period each side of the largest response; `null` for no zoom tab |
| `title`, `meta`, `note`, `xlabel` | browser title; short text at the top right; text after the errors in the line below; "time (s)" |
| `styles` | `{"model name": {"color": "purple+45", "dash": "dashed", "width": 1.5}}` for variants |
| `error` false, `error_label`, `error_ylim`, `load_height` 0.7, `hidden` `["name"]`, `max_points` 4000 | fine tuning |

The generator computes from the series before thinning: the running error (root mean square of the difference over a window of one
period centred at each time, over the reference's root mean square of the whole record) and the error of the whole record (norm of
the difference over norm of the reference), which goes into the note. With more than two outputs each gets a tab.
`errors_of(spec)` returns those numbers, so that a caption can be checked against them.

## Other figures: make_plot.py

Worked example (`${FIGURES}/ch04/src/two_masses_error_by_order.csv` has the columns panel, series, x, y):

```json
{"title": "Two masses: error by order", "meta": "joint orders 1 and 2", "note": "Both loads are multiplied by the same scale.",
 "tables": {"t": "${FIGURES}/ch04/src/two_masses_error_by_order.csv"},
 "panels": [{"xlabel": "scale of both loads", "ylabel": "displacement error / full model's peak", "xscale": "log", "yscale": "log",
   "xticks": {"at": [0.03125, 0.125, 0.5], "labels": ["1/32", "1/8", "1/2"]},
   "curves": [
     {"name": "reduced model, joint order 1", "color": "purple+45", "dash": "dotted", "marker": "circle",
      "from": {"table": "t", "where": {"panel": "error", "series": "total degree 1"}, "x": "x", "y": "y"}},
     {"name": "reduced model, joint order 2", "color": "purple+12", "marker": "square",
      "from": {"table": "t", "where": {"panel": "error", "series": "total degree 2"}, "x": "x", "y": "y"}}],
   "bands": [{"name": "full model's own error",
      "from": {"table": "t", "where": {"panel": "error", "series": "full model half-step difference"}, "x": "x", "hi": "y"}}]}]}
```

Top level: `title`, `meta`, `note`, `tables`, `styles` (as above), `panels`, and
- `rows`, `cols`: relative heights and widths, `[1, 2]`.
- `sharex`: `true` (all panels share x, ticks under the lowest one only) or `"col"` (per column).
- `hover`: `"x"` for a cursor through all panels (curves over time); default: the nearest point's name and values.
- `labels`: `"top"` puts the y labels above the panels; by itself this happens when they do not fit beside them.
- `tabs`: `[{"name", "note", "rows", "cols", "xlim", "panels": [...]}]`. Panels in a tab show only there; panels at the top level show
  in every tab. A tab with only `xlim` (needs `sharex`) is a zoom of the same panels.

Panel:
- `row`, `col`, `rowspan`, `colspan` (from 0); `title`; `xlabel`, `ylabel` ("name (unit)": the unit is read for the hover; `\n` allowed).
- `xscale`, `yscale`: `"log"`; `xlim`, `ylim`: `[a, b]`; `decades`: 4 (a log axis goes at most that far below its top); `ymin`.
- `xticks`, `yticks`: `[..]` or `{"at", "labels"}`; `xformat`, `yformat`: `"percent"` (data stay fractions).
- `categories`: `["a", "b"]` or `[{"key": "name in the table", "label": "two\nlines"}]`; then the x of a curve is a text column or text
  list, and the positions are 0, 1, 2, ...
- `windows`: `[{"x0", "x1", "color", "alpha"}]` shaded; `hlines`: `[{"y", "label", "color", "dash", "align": "left", "below": true}]`;
  `vlines`: `[{"x", "label", "at": "bottom"}]`; `texts`: `[{"x", "y", "text", "color", "align", "dx", "dy", "name"}]` (`fx`, `fy` from 0 to 1 place
  it in the panel instead; with `name` it hides with that curve); `right`: pixels kept free at the right for texts with `"outside": true`.
- `cap`: name of the reference curve; a model that runs away then no longer flattens it. `optional`: true, dropped when there is no height.

Curve: `name` (same name in several panels = one legend entry), `x`, `y` (lists) or `from`, and
- `color`, `dash` (`dashed`, `dotted`, `dashdot`, `long`), `width`, `alpha`, `line`: false for points only, `step`: true (the value holds until the next
  x; give one x more than y for the last step), `legend`: false.
- `marker` (`circle`, `square`, `diamond`, `triangle`, `hexagon`, `cross`), `open`: true, `size` 4, `stem`: true (a line down to the axis).
- `lo`, `hi`: whiskers, with `rangeName` ("10 to 90 % of the roads") for the hover; `names`: a text per point for the hover.
- `x_factor`, `y_factor` change units; `shift` moves x (markers side by side in one category).
- `from`: `{"table", "where": {column: value or list}, "x": column, "y": column, "lo", "hi", "names": column, "sort": true, "every": n}`.

Band: `x`, `hi`, `lo` (absent: down to the axis) or `from`; `name` (legend), `color` "grey", `alpha` 0.22, `fit`: false to leave it out of the limits. With one x
more than `hi` it is drawn in steps.

Colours: `ink`, `ink2`, `ink3`, `purple`, `blue`, `green`, `red`, `orange`, `grey`; `purple+45` is 45 % towards white, `purple-20` towards the stage. A curve
named "full model", "measured", "reduced model", "identified model", "load projected", "linear model", "static condensation" (also
"reduced model, ...") gets its colour by itself: leave `color` out. The site's purple curves use `purple+12`.

## Changing the data in the page

```js
const V = createViewer(root, data);            // root: an element with flex column layout (#wrap); made by the page itself as V
V.setData(data, {keepLimits: true});           // new curves, same axis limits; 60 times a second is fine
```

- `data` is what `data_of(spec)` returns (both generators): `{title, meta, note, labels, hover, xpad, rows, cols, arrays, styles, tabs, panels}` with
  panels, curves and bands as above. For a live page, `x`, `y`, `lo`, `hi` are plain arrays or `Float64Array`s and `arrays` is `[]`. Let the
  curves share one `x` array. Panels that share the time axis have the same `share` ("t").
- `setData` keeps hidden curves, tab, zoom and cursor as long as the tabs, the styles and the curves' names stay the same. Limits: a panel's
  `ylim`/`xlim` always win; `keepLimits: true` keeps the automatic limits of the first data; without it they follow the data.
- Put your own controls with `render(data, out, title, controls=HTML, css=..., js=...)` of `thin.py`: they stand between the buttons and the
  stage, and the script runs after `V` and `DATA` exist. `pack`, `pack_x`, `thin_with_window` store more runs compactly; `V.unpack(a)` reads them.
- `V.onClick = (x, y, panelIndex) => ...` (data units, when no tool is armed), `V.onCursor = t => ...`, `V.onTab`, `V.setCursor(t)` (draws the cursor and the
  values; `data.keepCursor: true` keeps it when the mouse leaves), `V.setTab("view", 1)`, `V.hide(name, true)`, `V.setNote(text)`, `V.resetView()`, `V.limits`.
- Errors in the page: `createViewer.relativeError(ref, y)` and `createViewer.runningError(t, ref, y, period)`, the generator's formulas.

In the page: zoom (drag a rectangle; a flat one zooms only the time; wheel while armed), pan, reset (also double click); two fingers zoom;
arrow keys move the cursor when the plot has the focus.
