#!/usr/bin/env python3
"""figures_tower_identification.py [--refresh FOLDER]: every plot of tutorials/tower_identification.html, from the files in
tools/specs/tower_identification/. Viewer code adapted from MORFE.jl's website (MIT licence).

  response.html           the test motion GM14: ground acceleration, tip drift measured and predicted, running error (the walkthrough's record)
  training_records.html   the ten training records of draw 1
  error_by_masters.html   ten draws: error for each kind of test record, for identified models with one and two masters and for other models

The page's third figure is assets/hammer_beam/masters_frequency_and_damping.html, made by figures_hammer_beam.py.
--refresh copies the data again: FOLDER holds the thesis's figures and the runs; the walkthrough's record comes from $PACKAGE (default: beside the site).

The data files are in the units of the small model that made the records (millimetres, milliseconds), as for the television tower's page.
They are drawn at full size, with the factors of figures_tower.py."""
import csv, gzip, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from figures_tower import IN_G, METRES, SECONDS
from thin import pack, read_table, render

PAGE = "tower_identification"; DATA = HERE / "specs" / PAGE; OUT = HERE.parent / "tutorials/assets" / PAGE
SOURCES = {"walkthrough": "examples/tower/out/walkthrough/tower_identification.csv", "training": "pc_results_2026-12-05/night3/S3_tower_training.csv",
           "error_by_masters": "one_2026-12-03/thesis/figures/ch08/src/tower_identification_error_by_masters.csv"}
KINDS = {"GM14 windows": "GM14", "GM10 shape": "GM10", "S1 thirty": "thirty others", "stored windows": "burst, shock", "pulses": "pulses",
         "noise 0.2x": "random 0.57", "noise": "random 1", "noise 0.5x": "random 1.43", "decays": "free decays"}
ONE, TWO, RANDOM = "identified model, one master", "identified model, two masters", "identified model, one master, from random motions only"
ALL, LOW = "linear model, all records", "linear model, low records"
MODELS = {"ours, one master": ONE, "ours, two masters": TWO, "fit trained on random motion only (S7 set L1, one master)": RANDOM, "linear model of all records (m=0)": ALL,
          "linear model of the low records": LOW, "ARX, same records": "ARX", "fastSSM, three noise seeds": "fastSSM"}


def refresh(folder):
    folder = Path(folder).expanduser(); package = Path(os.environ.get("PACKAGE", HERE.parent.parent)); DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "walkthrough.csv").write_bytes((package / SOURCES["walkthrough"]).read_bytes())

    c = read_table(folder / SOURCES["training"])[1]; names = list(dict.fromkeys(c["record"])); order = sorted(names, key=lambda s: (s.startswith("gm"), s)); rec = np.array(c["record"])
    step = c["t_ms"][1] - c["t_ms"][0]; n = iter(range(1, 99)); rows = []
    for r in order:
        on = np.flatnonzero(rec == r); assert np.allclose(c["t_ms"][on], step * np.arange(len(on)), atol=1e-6)
        label = f"{r.split('_')[0].upper()} × {float(r.split('_x')[1]):g}" if r.startswith("gm") else f"random {next(n)}"
        rows += [f"{label},{a:.5g},{y:.5g}" for a, y in zip(c["ground_acc_mean_over_step"][on], c["noisy_reading_mm"][on])]
    text = f"# step = {step:.10g}\n# ground acceleration (mm/ms²), mean over the step that follows (none after the last reading); tip drift (mm), with the sensor noise; step in ms; small model\nrecord,acceleration,drift\n" + "\n".join(rows) + "\n"
    (DATA / "training_records.csv.gz").write_bytes(gzip.compress(text.encode("utf8"), mtime=0))

    c = read_table(folder / SOURCES["error_by_masters"])[1]
    with open(DATA / "error_by_masters.csv", "w", encoding="utf8", newline="") as f:
        f.write("# relative error of the tip drift; per draw the median over the records of the kind; over the draws the median, the least and the largest\n")
        w = csv.writer(f, lineterminator="\n"); w.writerow(["kind", "model", "median", "least", "largest", "draws"])
        for k, m, *v, d in zip(c["class"], c["model"], c["median_error"], c["least_draw"], c["largest_draw"], c["draws"]):
            if "not drawn" not in m: w.writerow([KINDS[k], MODELS[m], *(f"{x:.6g}" for x in v), int(d)])
    for f in sorted(DATA.glob("*.csv*")): print(f"{f.name}: {f.stat().st_size / 1000:.0f} KB")


def response():
    spec = {"csv": str(DATA / "walkthrough.csv"), "title": "Identified tower: tip drift under the test motion GM14", "meta": "GM14, a test record · full size", "xlabel": "time (s)",
            "time_factor": SECONDS, "load_factor": IN_G, "output_factor": METRES, "rename": {"horizontal": "horizontal ground motion"},
            "load_labels": {"horizontal ground motion": "ground acceleration (g)"}, "output_labels": {"tip drift": "tip drift (m)"}, "period_name": "one period", "error_ylim": [1e-3, 1e-1],
            "note": "Against the readings, with their sensor noise."}
    print("response, against the readings:", make_history.errors_of(make_history.expand(spec))); make_history.build(spec, OUT / "response.html")


# one page for both widths: a wide one shows two grids, and a click on a record opens it alone; a narrow one has one button per record
TRAINING_CSS = """@media (min-width:584px){.tabs button:nth-child(n+3):not(.on){display:none}}
@media (max-width:583px){.tabs button:nth-child(-n+2){display:none}}"""
TRAINING_JS = """V.onClick=(x,y,id)=>{const k=DATA.open[id];if(k!=null&&V.tab.set<2)V.setTab('set',k)};
const narrow=()=>{if(innerWidth<584&&V.tab.set<2)V.setTab('set',2)};narrow();addEventListener('resize',narrow);"""

def training():
    with gzip.open(DATA / "training_records.csv.gz", "rt", encoding="utf8") as f: lines = f.read().split("\n")
    h = float(lines[0].split("=")[1]) * SECONDS; R = {}
    for l in lines[3:]:
        if l: r, a, y = l.split(","); R.setdefault(r, []).append((float(a) * IN_G, float(y) * METRES))
    R = {r: np.array(v).T for r, v in R.items()}; longest = h * (max(v.shape[1] for v in R.values()) - 1)
    top = [1.08 * max(np.nanmax(np.abs(v[i])) for v in R.values()) for i in (0, 1)]; print(f"training: {len(R)} records, {longest:.1f} s, largest acceleration {top[0] / 1.08:.1f} g, largest drift {top[1] / 1.08:.1f} m")

    def pair(r, row, col):
        a, y = R[r]; t = h * np.arange(len(a)); same = {"col": col, "share": "t", "xlim": [0, longest], "xlabel": "time (s)"}
        return [{**same, "row": row, "h": 0.6, "title": r, "ylabel": "load (g)", "ylim": [-top[0], top[0]], "curves": [{"name": "ground acceleration", "x": t, "y": a}]},
                {**same, "row": row + 1, "h": 1, "ylabel": "tip drift (m)", "ylim": [-top[1], top[1]], "curves": [{"name": "measured", "x": t, "y": y}]}]
    random, strong = [r for r in R if r.startswith("random")], [r for r in R if not r.startswith("random")]; assert (len(random), len(strong)) == (6, 4)
    grid = lambda names, cols: [p for k, r in enumerate(names) for p in pair(r, 2 * (k // cols), k % cols)]
    note = "All records have the same axes. The tip drift is shown as read, with sensor noise of 1 % of its root mean square."; more = " Click a record to see it alone."
    data = make_plot.data_of({"title": "Identified tower: the ten training records of one draw", "meta": "training records · full size", "labels": "top", "hover": "x", "xpad": 0,
        "styles": {"ground acceleration": {"color": "green", "width": 1}, "measured": {"color": "ink", "width": 1.6}},
        "tabs": [{"name": "six random motions", "note": note + more, "panels": grid(random, 3)}, {"name": "GM15 and GM16", "note": note + more, "panels": grid(strong, 2)}]
                + [{"name": r, "note": note, "panels": pair(r, 0, 0)} for r in random + strong]})
    stored = {}; data["open"] = {}                                              # each series is stored once and used by its two panels
    for i, p in enumerate(data["panels"]):
        q = p["curves"][0]; key = json.dumps(q["y"])
        if key not in stored: stored[key] = len(data["arrays"]); data["arrays"].append(q["y"])
        q["y"] = stored[key]
        if p["show"]["set"] < 2: data["open"][i] = 2 + i // 2
    render(data, OUT / "training_records.html", data["title"], css=TRAINING_CSS, js=TRAINING_JS)


def error_by_masters():
    f = DATA / "error_by_masters.csv"; c = read_table(f)[1]
    look = {"ARX": ("grey+15", "triangle", False), LOW: ("blue+25", "square", True), ALL: ("blue+25", "cross", False), RANDOM: ("purple+35", "circle", True), ONE: ("purple+12", "diamond", True), TWO: ("purple+12", "circle", False), "fastSSM": ("ink2", "hexagon", True)}
    place = {"ARX": -2.5, LOW: -1.5, ALL: -0.5, RANDOM: 0.5, ONE: 1.5, TWO: 2.5, "fastSSM": -2.5}; assert set(look) == set(c["model"]); panels = []
    for k, (title, kinds) in enumerate([("ground motions", ["GM14", "GM10", "thirty others"]),
                                        ("other kinds and levels of load", ["burst, shock", "pulses", "random 0.57", "random 1", "random 1.43", "free decays"])]):
        assert set(kinds) <= set(c["kind"]); curves = []
        for m, (colour, mark, hollow) in look.items():
            if not any(a == m and b in kinds for a, b in zip(c["model"], c["kind"])): continue
            curves.append({"name": m, "color": colour, "marker": mark, "open": hollow, "line": False, "size": 4.6, "shift": 0.145 * place[m], "rangeName": "three noise seeds:" if m == "fastSSM" else "ten draws:",
                           "from": {"table": "t", "where": {"model": m, "kind": kinds}, "x": "kind", "y": "median", "lo": "least", "hi": "largest"}})
        split = lambda s: s.replace(" ", "\n", 1)
        panels.append({"row": 0, "col": k, "title": title, "ylabel": "relative error" if k == 0 else "", "yname": "relative error", "yscale": "log", "ylim": [5e-4, 0.7],
                       "categories": [{"key": s, "label": split(s)} for s in kinds], "curves": curves})
    assert {k["key"] for p in panels for k in p["categories"]} == set(c["kind"])
    make_plot.build({"title": "Identified tower: error for each kind of test record", "meta": "median and range over the draws", "labels": "top", "cols": [1.25, 1.9], "tables": {"t": str(f)}, "panels": panels,
        "styles": {m: {"color": look[m][0]} for m in (ONE, TWO, RANDOM, ALL, LOW, "ARX", "fastSSM")},
        "note": "Relative error of the tip drift. Random motions: the number is their level over the trained level."}, OUT / "error_by_masters.html")


if __name__ == "__main__":
    if "--refresh" in sys.argv: refresh(sys.argv[sys.argv.index("--refresh") + 1])
    OUT.mkdir(parents=True, exist_ok=True); response(); training(); error_by_masters()
