#!/usr/bin/env python3
"""figures_two_masses.py [--refresh FOLDER]: rebuilds every plot of tutorials/two_masses.html from the files in tools/specs/two_masses/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  history.html          loads, displacements, running error: two_masses.csv, the file written by examples/two_masses/walkthrough.jl
  kinds_of_term.html    error as kinds of term are added: two_masses_orders_and_kinds.csv
  error_by_order.html   residual and error against the scale of the loads: two_masses_error_by_order.csv

--refresh copies the files again: FOLDER is searched for each of the three names (the walkthrough's out folder, or the folder of the
thesis's figure data). A file that FOLDER does not hold stays as it is. The specs (*.spec.json) are written beside the data, for reading."""
import json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from thin import read_table

PAGE = "two_masses"; DATA = HERE / "specs" / PAGE; OUT = HERE.parent / "tutorials/assets" / PAGE
FILES = ("two_masses.csv", "two_masses_orders_and_kinds.csv", "two_masses_error_by_order.csv")


def refresh(folder):
    for f in FILES:
        found = sorted(Path(folder).expanduser().rglob(f))
        if len(found) > 1: raise SystemExit(f"{f}: {len(found)} copies under {folder}; name a narrower folder")
        if found: shutil.copyfile(found[0], DATA / f); print("copied", f)


def write(name, spec, maker):
    (DATA / f"{name}.spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    maker.build(spec, OUT / f"{name}.html", DATA); print(f"{name}.html {(OUT / f'{name}.html').stat().st_size / 1024:.0f} KB")


def history():
    info, c = read_table(DATA / "two_masses.csv"); t, T = c["time"], float(info["period"])
    peak = t[np.argmax(np.abs(c["full model: mass 1"]))]                         # the zoom: one period each side of the first mass's peak
    joint = lambda m: make_history.relative_error(*(np.concatenate([c[f"{k}: mass 1"], c[f"{k}: mass 2"]]) for k in ("full model", m)))
    both = {"reduced model": joint("reduced model"), "load projected": joint("load projected")}
    print("error, both masses together:", {k: f"{v:.4g}" for k, v in both.items()})
    write("history", {"csv": "two_masses.csv", "title": "Two masses under two smooth pulses", "meta": "two smooth pulses · dimensionless",
        "xlabel": "time", "load_labels": {n: "loads" for n in ("force on mass 1", "change of the ground spring")},
        "output_labels": {n: f"{n}, displacement" for n in ("mass 1", "mass 2")}, "period_name": "one master period",
        "zoom": [round(max(t[0], peak - T), 3), round(min(t[-1], peak + T), 3)],
        "note": "Both masses together: " + ", ".join(f"{k} {make_history.percent(v)}" for k, v in both.items()) + "."}, make_history)


KINDS = [("load projected", "load\nprojected", "load on the master only"),              # row of the table, tick, text of the hover
         ("+ slaves' linear response", "+ slave's\nlinear\nresponse", "degree 0 in the master, one load"),
         ("+ master times one convolution", "+ master ×\nconvolution", "degree ≥ 1 in the master, one load"),
         ("+ words of several letters", "+ several\nloads", "degree 0 in the master, two loads"),
         ("+ master times such a word (all)", "+ master ×\nseveral loads", "degree ≥ 1 in the master, two loads")]


def kinds_of_term():
    _, c = read_table(DATA / "two_masses_orders_and_kinds.csv"); y = [float(v) for v in c["relative_error_L2"]]
    if list(c["model"]) != [k[0] for k in KINDS]: raise SystemExit("the rows of two_masses_orders_and_kinds.csv changed")
    n = len(y); hover = [k[2] for k in KINDS]
    write("kinds_of_term", {"title": "Two masses: error as terms are added", "meta": "joint order 3, both loads at full scale",
        "note": "Each point keeps the terms of the points to its left. Both displacements together, over the whole record.",
        "panels": [{"ylabel": "relative error of the displacements", "yscale": "log", "ylim": [1e-3, 1], "xlim": [-0.5, n - 0.1],
            "categories": [k[1] for k in KINDS],
            "curves": [{"name": "path", "x": list(range(n)), "y": y, "color": "grey", "width": 1.2, "legend": False},
                       {"name": "load projected", "x": [0], "y": y[:1], "line": False, "marker": "circle", "size": 6, "names": hover[:1]},
                       {"name": "reduced model", "x": list(range(1, n)), "y": y[1:], "line": False, "marker": "circle", "size": 6, "names": hover[1:]}],
            "texts": [{"x": i, "y": v, "text": f"{v:.2g}", "dx": 10, "dy": -10, "color": "ink", "name": "reduced model" if i else "load projected"}
                      for i, v in enumerate(y)]}]}, make_plot)


def error_by_order():
    _, c = read_table(DATA / "two_masses_error_by_order.csv"); panel, series = np.array(c["panel"]), np.array(c["series"])
    look = [("purple+55", "dotted", "circle"), ("purple+30", "dashed", "square"), ("purple", None, "triangle")]; panels, styles = [], {}
    for k, (p, label, ylim) in enumerate([("residual", "residual (rms) / largest force term", [1e-9, 1]),
                                          ("error", "displacement error / full model's peak", [1e-13, 1])]):
        curves, texts = [], []
        for q, (colour, dash, marker) in enumerate(look, 1):
            row = (panel == p) & (series == f"total degree {q}"); x, y = c["x"][row], c["y"][row]; name = f"reduced model, joint order {q}"
            slope = np.polyfit(np.log(x[:3]), np.log(y[:3]), 1)[0]                # over the three smallest scales, as in the thesis
            styles[name] = {"color": colour, "width": 1.7, **({"dash": dash} if dash else {})}
            curves.append({"name": name, "marker": marker, "size": 4.5, "x": x.tolist(), "y": y.tolist()})
            texts.append({"x": float(x[-1]), "y": float(y[-1]), "text": f"slope {slope:.2f}", "dx": 9, "dy": 4, "color": colour, "align": "left", "outside": True, "name": name})
        if p == "error":
            row = series == "full model half-step difference"
            curves.append({"name": "full model, against half its step", "x": c["x"][row].tolist(), "y": c["y"][row].tolist(), "color": "ink", "dash": "dashed", "width": 1.4})
        panels.append({"row": 0, "col": k, "xlabel": "scale of both loads, ε", "ylabel": label, "xscale": "log", "yscale": "log", "xlim": [1 / 36, 1.12], "ylim": ylim,
            "xticks": {"at": [1 / 32, 1 / 8, 1 / 2], "labels": ["1/32", "1/8", "1/2"]}, "right": 74, "curves": curves, "texts": texts})
    write("error_by_order", {"title": "Two masses: residual and error by joint order", "meta": "joint orders 1, 2 and 3", "labels": "top", "styles": styles,
        "note": "Slopes by least squares over the three smallest scales. Displacement error: largest difference over time, both masses.",
        "panels": panels}, make_plot)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and (a[0] != "--refresh" or len(a) < 2): raise SystemExit(__doc__)
    for folder in a[1:]: refresh(folder)
    OUT.mkdir(parents=True, exist_ok=True); history(); kinds_of_term(); error_by_order()
