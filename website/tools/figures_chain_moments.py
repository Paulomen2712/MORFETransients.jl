#!/usr/bin/env python3
"""figures_chain_moments.py [--refresh FOLDER...]: rebuilds the figure of tutorials/chain_moments.html from the files in tools/specs/chain_moments/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  moments.html      shift of the mean and variance of the last mass, computed without sampling and from sampled paths, with their relative
                    error. First tab: chain_moments.csv, 10 000 paths of the full chain (the data of the thesis's figure). Second tab:
                    walkthrough.csv, 1000 paths of the reduced model, the file written by examples/chains/walkthrough.jl

--refresh copies the files again: each FOLDER is searched for the two names. A file that no FOLDER holds stays as it is. The spec
(moments.spec.json) is written beside the data, for reading."""
import json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_plot
from make_history import percent, relative_error, running_error
from thin import read_table

PAGE = "chain_moments"; DATA = HERE / "specs" / PAGE; OUT = HERE.parent / "tutorials/assets" / PAGE
FULL, REDUCED = "full model, 10 000 sampled paths", "reduced model, 1000 sampled paths"
ONE, THREE = "computed, one load per term", "computed, up to three loads per term"
PATHS = 1000                                                                     # of the walkthrough; its CSV does not hold the number
FROM = 0.5                                                                       # the page counts the times from half a master period on


def refresh(folder):
    for f in ("chain_moments.csv", "walkthrough.csv"):
        found = sorted(p for p in Path(folder).expanduser().rglob(f) if p.parent != DATA)
        if len(found) > 1: raise SystemExit(f"{f}: {len(found)} copies under {folder}; name a narrower folder")
        if not found: continue
        if f == "walkthrough.csv": shutil.copyfile(found[0], DATA / f)
        else:                                                                    # the same rows under a shorter first line
            rows = [l for l in found[0].read_text(encoding="utf8").splitlines() if not l.startswith("#")]
            (DATA / f).write_text("# last mass of the chain against t / T_m: mean shift (1e-3) and variance (1e-4), from 10 000 sampled paths of the "
                                  "full chain (mc, with two standard errors) and computed without sampling (cf)\n" + "\n".join(rows) + "\n", encoding="utf8")
        print("copied", f)


def full_chain():
    c = read_table(DATA / "chain_moments.csv")[1]
    return c["t_over_Tm"], {"mean": (c["mean_shift_mc_e3"], c["two_se_mean_e3"], {THREE: c["mean_shift_cf_e3"]}),
                            "variance": (c["var_mc_e4"], c["two_se_var_e4"], {ONE: c["var_cf_one_letter_e4"], THREE: c["var_cf_total_e4"]})}


def walkthrough():
    """The two standard errors with the walkthrough's formulas, sqrt(v/m) and v sqrt(2/(m-1))."""
    c = read_table(DATA / "walkthrough.csv")[1]; v = c["sampled: variance"]
    return c["time"], {"mean": (1e3 * c["sampled: mean shift"], 2e3 * np.sqrt(v / PATHS), {THREE: 1e3 * c["reduced model: mean shift"]}),
                       "variance": (1e4 * v, 2e4 * v * np.sqrt(2 / (PATHS - 1)), {THREE: 1e4 * c["reduced model: variance"]})}


def tab(name, sampled, data):
    t, quantities = data; L = lambda a, n=4: [float(f"{v:.{n}g}") for v in a]; x = L(t, 6); on = t > FROM - 1e-9; panels, below, errors, inside = [], [], [], []
    band = {"name": "two standard errors of the sample", "color": "grey", "alpha": 0.34}
    for k, (q, label, unit) in enumerate((("mean", "mean shift", "×10⁻³"), ("variance", "variance", "×10⁻⁴"))):
        ref, two, computed = quantities[q]; rms = lambda a: running_error(t, ref, a, 1.0)
        panels.append({"row": 0, "col": k, "short": label.split()[0], "xlabel": "time (master periods)", "ylabel": f"{label} ({unit})", "xlim": [0, 5],
                       "bands": [{**band, "x": x, "lo": L(ref - two), "hi": L(ref + two)}],
                       "curves": [{"name": n, "x": x, "y": L(y)} for n, y in {sampled: ref, **computed}.items()]})
        below.append({"row": 1, "col": k, "short": f"{label.split()[0]} error", "xlabel": "time (master periods)", "ylabel": f"relative error of the {label}", "xlim": [0, 5],
                       "yscale": "log", "yformat": "percent", "ylim": [1e-3, 3], "bands": [{**band, "x": x, "hi": L(rms(ref + two))}],
                       "curves": [{"name": n, "x": x, "y": L(rms(y))} for n, y in computed.items()]})
        errors.append(f"{label} {percent(relative_error(ref, computed[THREE]))}" + (f" (one load per term {percent(relative_error(ref, computed[ONE]))})" if ONE in computed else ""))
        inside.append(f"{label} {100 * np.mean((np.abs(computed[THREE] - ref) <= two)[on]):.0f} %")
    note = f"Relative error over the whole record: {', '.join(errors)}. Times from half a master period on inside two standard errors: {', '.join(inside)}."
    print(f"{name}: {note}"); return {"name": name, "note": note, "panels": panels + below}


def moments():
    spec = {"title": "Mean and variance of the chain's last mass", "meta": "white noise on the first ground spring", "labels": "top", "sharex": "col", "hover": "x",
            "rows": [1.35, 1], "styles": {FULL: {"color": "ink", "width": 3}, REDUCED: {"color": "ink", "width": 3},
                                           ONE: {"color": "purple+50", "width": 1.6, "dash": "dashed"}, THREE: {"color": "purple+12", "width": 1.7}},
            "tabs": [tab("full model sampled", FULL, full_chain()), tab("reduced model sampled", REDUCED, walkthrough())]}
    (DATA / "moments.spec.json").write_text(json.dumps(spec, ensure_ascii=False) + "\n", encoding="utf8"); make_plot.build(spec, OUT / "moments.html", DATA)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and (a[0] != "--refresh" or len(a) < 2): raise SystemExit(__doc__)
    for folder in a[1:]: refresh(folder)
    OUT.mkdir(parents=True, exist_ok=True); moments()
