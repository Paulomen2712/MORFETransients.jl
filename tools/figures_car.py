#!/usr/bin/env python3
"""figures_car.py [--refresh FOLDER...]: rebuilds every plot of tutorials/car.html from the files in tools/specs/car/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  history.html           road, wheel, body, running error: car.csv.gz, from the file written by examples/car/walkthrough.jl
  wheel_spectrum.html    power spectral density of the wheel's displacement: car_wheel_travel_psd_grid.csv
  error_by_level.html    error against the road level, one to five loads in one term: car_error_by_letters_package.csv,
                         with the full model's own step error, i1_floor.csv

--refresh copies the files again: each FOLDER is searched for car.csv (the walkthrough's out folder) and for the three other names (the
folders of the thesis's figure data). A file that no FOLDER holds stays as it is. car.csv is stored compressed, rounded to 0.1 micrometre.
The specs (*.spec.json) are written beside the data, for reading."""
import gzip, json, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from thin import read_table

PAGE = "car"; DATA = HERE / "specs" / PAGE; OUT = HERE.parent / "tutorials/assets" / PAGE
TABLES = {"car_wheel_travel_psd_grid.csv": "one-sided power spectral density of the wheel's displacement (m^2/Hz), mean over 50 roads; left: level 5, right: four road levels, means over 0.2 Hz",
          "car_error_by_letters_package.csv": "relative error of the wheel's displacement per model and road level over 50 roads; roads on which a model grows without bound are left out and counted (blow_ups)",
          "i1_floor.csv": "full model's own step error: relative rms difference of the wheel's displacement between 2^16 and 2^17 steps, same 50 roads"}
BAND = (6.5, 10.5)                                                               # Hz, the wheel mode's band of the page


def refresh(folder):
    for f in ("car.csv", *TABLES):
        found = sorted(Path(folder).expanduser().rglob(f))
        if len(found) > 1: raise SystemExit(f"{f}: {len(found)} copies under {folder}; name a narrower folder")
        if not found: continue
        lines = found[0].read_text(encoding="utf8").splitlines(); body = [l for l in lines if not l.lstrip('"').startswith("#")]
        if f == "car.csv":
            time = lambda v: f"{float(v):.10g}"; metre = lambda v: f"{round(float(v), 7):.7g}"
            rows = [",".join([time(l.split(",")[0]), *map(metre, l.split(",")[1:])]) for l in body[1:]]
            text = "\n".join([*(l for l in lines if l.startswith("#")), body[0], *rows]) + "\n"
            (DATA / "car.csv.gz").write_bytes(gzip.compress(text.encode(), 9, mtime=0))
        else: (DATA / f).write_text("\n".join([f"# {TABLES[f]}", *body]) + "\n", encoding="utf8")
        print("copied", f)


def write(name, spec, maker):
    (DATA / f"{name}.spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    maker.build(spec, OUT / f"{name}.html", DATA)


def history():
    spec = {"csv": "car.csv", "title": "Car on one rough road", "meta": "road 1 at level 5",
        "load_labels": {"road under the wheel": "road elevation (mm)"}, "load_factor": 1000,
        "output_labels": {"wheel": "wheel displacement (mm)", "body": "body displacement (mm)"}, "output_factor": 1000,
        "period_name": "one period of the body mode"}
    (DATA / "history.spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "car.csv").write_bytes(gzip.decompress((DATA / "car.csv.gz").read_bytes()))
        full = make_history.expand(spec, tmp); print("errors over the whole record:", make_history.errors_of(full))
        make_history.build(spec, OUT / "history.html", tmp)


ANCHOR = "load projected + wheel's linear response"
LEVEL5 = [("full model", "full model"), ("projected load", "load projected"), ("linear car", "linear model"),  # series of the table, name on the figure
          ("model with the anchor trajectory", ANCHOR), ("word series, three letters", "reduced model")]
LEVELS = [("1.5", "purple+35", "dotted"), ("5", "purple+20", "dashed"), ("8", "purple+5", None), ("10", "purple-20", "dashdot")]


def wheel_spectrum():
    _, c = read_table(DATA / "car_wheel_travel_psd_grid.csv")
    panel, series, f, v = np.array(c["panel"]), np.array(c["series"]), np.array(c["frequency_Hz"], float), np.array(c["value"], float)

    def psd(side, level, name):
        k = np.flatnonzero((panel == f"{side}, PSD (m^2/Hz), level {level}") & (series == name)); k = k[np.argsort(f[k])]
        return f[k], 1e6 * v[k]                                                  # mm²/Hz

    def tab(name, note, curves):
        """curves: (name on the figure, name of the curve, x, PSD, PSD of the full model at the same road level or None)"""
        marks = [{"x": 1.24, "label": "body mode"}, {"x": 8.39, "label": "wheel mode"}]; shade = [{"x0": BAND[0], "x1": BAND[1]}]
        common = {"xlabel": "frequency (Hz)", "xlim": [0, 14.2], "yscale": "log", "windows": shade}
        top = {**common, "row": 0, "ylabel": "PSD of the wheel displacement (mm²/Hz)", "vlines": marks,
               "curves": [{"name": n, "x": x.tolist(), "y": y.tolist()} for n, x, y, _ in curves]}
        low = {**common, "row": 1, "ylabel": "relative error of the PSD", "yformat": "percent", "vlines": [{"x": m["x"]} for m in marks],
               "curves": [{"name": n, "x": x.tolist(), "y": np.abs(y / r - 1).tolist()} for n, x, y, r in curves if r is not None]}
        return {"name": name, "note": note, "rows": [1.35, 1], "panels": [top, low]}
    ref = psd("left", "5", "full model")[1]
    five = [(new, *psd("left", "5", old), None if new in ("full model", "linear model") else ref) for old, new in LEVEL5]
    # the linear model's curve is a closed form, not a mean over the 50 roads: its scatter against that mean is no error of the model
    four = []
    for lv, _, _ in LEVELS: four.append(("full model", *psd("right", lv, "full model"), None))
    for lv, _, _ in LEVELS: four.append((f"reduced model, level {lv}", *psd("right", lv, "word series, three letters"), psd("right", lv, "full model")[1]))
    a = tab("road level 5", "Shaded: the wheel mode's band, 6.5 to 10.5 Hz. Mean over 50 roads; the linear model is a formula, so it has no error curve.", five)
    b = tab("four road levels", "Mean over 50 roads and over 0.2 Hz. Shaded: the wheel mode's band, 6.5 to 10.5 Hz.", four)
    for p in b["panels"]:                                                        # each road level named at the right end of its curve
        p["right"] = 72; p["texts"] = [{"x": q["x"][-1], "y": q["y"][-1], "text": q["name"].split(", ")[1], "dx": 8, "dy": 4, "color": "ink2", "align": "left",
                                        "outside": True, "name": q["name"]} for q in p["curves"] if q["name"] != "full model"]
    styles = {"full model": {"color": "ink", "width": 3.2}, "load projected": {"color": "blue", "width": 1.6},
              "linear model": {"color": "blue+45", "width": 1.5, "dash": "dotted"}, ANCHOR: {"color": "blue+20", "width": 1.5, "dash": "dashed"},
              "reduced model": {"color": "purple+12", "width": 1.7}}
    styles.update({f"reduced model, level {lv}": {"color": col, "width": 1.7, **({"dash": d} if d else {})} for lv, col, d in LEVELS})
    write("wheel_spectrum", {"title": "Car: power spectral density of the wheel's displacement", "meta": "50 roads, up to three loads in one term",
        "labels": "top", "hover": "x", "sharex": True, "styles": styles, "tabs": [a, b]}, make_plot)


COUNT = [("one", 1, "purple+65", "dotted", "triangle"), ("two", 2, "purple+45", "dashed", "diamond"), ("three", 3, "purple+12", None, "circle"),
         ("four", 4, "purple-15", "dashdot", "square"), ("five", 5, "purple-35", "long", "cross")]


def error_by_level():
    _, c = read_table(DATA / "car_error_by_letters_package.csv"); _, own = read_table(DATA / "i1_floor.csv"); model = np.array(c["model"])
    curves, bands, styles, slopes = [], [], {}, []

    def add(key, name, marker, style, band):
        k = np.flatnonzero(model == key); lost = c["blow_ups"][k].astype(int); x, y, lo, hi = (c[q][k].tolist() for q in ("level", "median", "p10", "p90"))
        styles[name] = style
        curves.append({"name": name, "marker": marker, "size": 4.5, "x": x, "y": y, "names": [f"{n} of 50 roads grew without bound and are left out" if n else "" for n in lost]})
        if band: bands.append({"name": name, "x": x, "lo": lo, "hi": hi, "color": style["color"], "alpha": 0.2, "fit": False})
        return float(c["slope"][k][0])
    add("load projected", "load projected", "square", {"color": "blue", "width": 1.6}, True)
    for word, n, col, dash, marker in COUNT:
        s = add(f"words, {word} letter" + ("s" if n > 1 else ""), f"reduced model, {word} load" + ("s" if n > 1 else ""), marker,
                {"color": col, "width": 1.7, **({"dash": dash} if dash else {})}, n == 3)
        slopes.append(f"{word} {s:.1f}")
    x = own["level"]; bands.insert(0, {"name": "full model, against half its step", "x": x.tolist(), "hi": own["median"].tolist(), "color": "grey", "alpha": 0.3, "fit": False})
    write("error_by_level", {"title": "Car: error against the road level", "meta": "medians over 50 roads", "styles": styles,
        "note": "Bands: 10 to 90 % of the roads. Slopes by number of loads in one term: " + ", ".join(slopes) + ".",
        "panels": [{"xlabel": "road level", "ylabel": "relative error of the wheel displacement", "xscale": "log", "yscale": "log", "xlim": [0.055, 23], "ylim": [1e-8, 8],
            "xticks": {"at": [0.1, 1, 5, 10, 20], "labels": ["0.1", "1", "5", "10", "20"]}, "hlines": [{"y": 0.1}],
            "curves": curves, "bands": bands}]}, make_plot)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and (a[0] != "--refresh" or len(a) < 2): raise SystemExit(__doc__)
    for folder in a[1:]: refresh(folder)
    OUT.mkdir(parents=True, exist_ok=True); history(); wheel_spectrum(); error_by_level()
