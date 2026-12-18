#!/usr/bin/env python3
"""figures_blade.py [--refresh FOLDER]: every figure of tutorials/blade.html, from the data files in tools/specs/blade/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  python tools/figures_blade.py                    rebuilds tutorials/assets/blade/*.html and the drawing of the mesh (*.svg)
  python tools/figures_blade.py --refresh FOLDER   first copies the data again. FOLDER holds the thesis's figures and the stored runs; the
                                                   walkthrough's record and the mesh come from $PACKAGE (default beside the site)

The data files are in seconds, kilopascals, millimetres, kilonewtons and metres (the mesh)."""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from figures_tower import HAIR, INK, INK2, GREEN, arrow, text, view
from thin import pack, read_table, render

DATA, OUT = HERE / "specs/blade", HERE.parent / "tutorials/assets/blade"
PUSH = np.array([-0.9942, -0.097, 0.0454]); PUSH /= np.linalg.norm(PUSH)           # the direction of the pressure, flapwise
OWN = "full model's own error"
NAMES = {"linear full model": "linear model", "projected load": "load projected", "word series": "reduced model", "word series, one letter": "reduced model, one load",
         "word series, two letters": "reduced model, two loads", "words, one letter": "reduced model, one load", "words, two letters": "reduced model, two loads",
         "static condensation, 8 pairs": "static condensation, eight pairs", "static condensation, 4 pairs": "static condensation, four pairs"}
STYLE = {"linear model": dict(color="blue+50", marker="circle", open=True), "static condensation, eight pairs": dict(color="orange", marker="hexagon"),
         "static condensation, four pairs": dict(color="orange+20", marker="hexagon", open=True), "load projected": dict(color="blue", marker="square"),
         "reduced model, one load": dict(color="purple+45", marker="circle", open=True), "reduced model, two loads": dict(color="purple+12", marker="circle"),
         "reduced model": dict(color="purple+12", marker="circle"),
         "static condensation": dict(color="orange", marker="hexagon")}


def relative(y, ref): return np.linalg.norm(y - ref) / np.linalg.norm(ref)


# ---------------------------------------------------------------- the data files
def refresh(folder):
    package = Path(os.environ.get("PACKAGE", HERE.parent.parent)); folder = Path(folder).expanduser()
    thesis = folder / "one_2026-12-03/thesis/figures/ch06/src"; DATA.mkdir(parents=True, exist_ok=True); new = lambda n: NAMES.get(n, n); shown = lambda m: "alerkin" not in m   # a kind of model the tutorials leave out

    def write(name, info, head, rows, digits=6):
        with open(DATA / name, "w", encoding="utf8", newline="") as f:
            f.writelines(f"# {l}\n" for l in info); w = csv.writer(f, lineterminator="\n"); w.writerow(head)
            w.writerows([[v if isinstance(v, str) else f"{v:.{digits}g}" for v in r] for r in rows])
        print(DATA / name)

    # the walkthrough's record
    info, c = read_table(package / "examples/blade/out/walkthrough/blade.csv"); ren = make_history.NAMES
    write("walkthrough.csv", [f"{k} = {v}" for k, v in info.items()], ["time", *(f"{ren.get(m, m)}: {r}" for m, r in (n.split(": ") for n in list(c)[1:]))], zip(*c.values()), 7)
    period = float(info["period"])

    # the same pulse with more models, 100 samples a period
    f = folder / "docs/thesis_draft_2026-11-29/figures/review_0212/blade_pulse_0212.csv"; s = read_table(f)[1]; name = np.array(s["series"])
    late = re.search(r"t = ([\d.]+) T1", f.read_text().split("\n")[0]); get = lambda n: s["value"][name == n]; t = s["t_over_T1"][name == "input"]; tip = get("full response")
    assert np.allclose(tip, c["full model: tip"][::4], atol=1e-4) and np.allclose(t * period, c["time"][::4], atol=1e-4)
    assert np.allclose(get("wc response"), c["reduced model: tip"][::4], atol=1e-4) and np.allclose(get("morfe response"), c["load projected: tip"][::4], atol=1e-4)
    cols = {"full model": tip, "reduced model, three master pairs": get("wc response"), "reduced model, one master pair": get("wc1 response"),
            "load projected, three master pairs": get("morfe response"), "static condensation, eight pairs": get("sc8 response")}
    write("pulse_models.csv", ["pressure (kPa) and tip displacement (mm) under the one-period pulse", f"period = {period}", f"late_peak = {float(late[1]) * period:.6g}"],
          ["time", "pressure", *cols], zip(c["time"][::4], get("input"), *cols.values()))

    # the eight records, the turbulence runs, the cost
    t = read_table(thesis / "blade_error_per_record.csv")[1]
    write("error_per_record.csv", ["relative error of the tip over each record, against the full model extrapolated to a vanishing step"], ["record", "model", "error", "mark"],
          [[r.replace("random path", "random history"), OWN if m.startswith("reference's own") else new(m), v, k.replace("upper bound", "unresolved")] for r, m, v, k in zip(t["record"], t["model"], t["relative_error_vs_E"], t["mark"])])
    t = read_table(thesis / "blade_reference_runs.csv")[1]
    write("turbulence_runs.csv", ["errors against the peak tip displacement (mm); peak root shear, model against full model (kN)"], ["panel", "model", "x", "y"],
          [[p.split(",")[0], OWN if m.startswith("reference's own") else new(m), x, y] for p, m, x, y in zip(t["panel"], t["model"], t["x"], t["y"]) if shown(m)])
    t = read_table(thesis / "error_against_online_cost_by_family.csv")[1]; rows = []
    for s, m, n, x, y in zip(t["structure"], t["family"], t["member"], t["seconds_per_master_period"], t["relative_error"]):
        if not shown(m): continue
        full = m.startswith("full model"); order = "w}" in n; k = "" if full else re.search(r"(\d+)\$?$", n)[1]
        rows.append([s, "full model" if full else new(m), k, "" if full else "joint order" if order else "master pairs" if m == "load projected" else "mode pairs", x, "" if full else y])
    write("cost.csv", ["computing time of a run per period of the first mode (s), and the relative error over the record"], ["structure", "model", "number", "counts", "seconds", "error"], rows)

    # the measured wind, every second sample (200 a period)
    L = [l for l in open(folder / "pc_results_2026-12-12c/W/W2_hist_W_a.csv") if not l.startswith(("#", '"#'))]; h = L[0].strip().split(","); A = np.genfromtxt(L[1:], delimiter=",")
    d = {n: A[:, i] for i, n in enumerate(h)}; cols = {"full model": "E", OWN: "R800", "reduced model": "words", "load projected": "load projected", "static condensation, eight pairs": "condensation 8"}
    t = read_table(thesis / "blade_measured_wind.csv")[1]; printed = {new(m): v for p, m, v in zip(t["panel"], t["series"], t["y"]) if p == "whole-record relative error"}; printed[OWN] = printed.pop("FOM integration error")
    for m, k in list(cols.items())[1:]:
        e = relative(d[k + "|tip_mm"][::2], d["E|tip_mm"][::2]); assert abs(e / printed[m] - 1) < 5e-3, (m, e, printed[m])
    write("measured_wind.csv", ["pressure (kPa) of a measured wind and the tip displacement (mm); the full model is extrapolated from two steps, its own error is the finer run", f"period = {period}"],
          ["time", "pressure", *cols], zip(d["t_s"][::2], d["pressure_Pa"][::2] / 1e3, *(d[k + "|tip_mm"][::2] for k in cols.values())))

    # the mesh: corner nodes and outer faces, with the clamped root and the loaded face
    L = (package / "examples/blade/setup/blade/blade_2.mphtxt").read_text().splitlines(); at = lambda s, k=0: next(i for i in range(k, len(L)) if s in L[i])
    nv = int(L[at("# number of mesh vertices")].split()[0]); i = at("# Mesh vertex coordinates"); X = np.array([[float(v) for v in l.split()] for l in L[i + 1:i + 1 + nv]])

    def elements(name):
        k = at(name + " # type name"); n = int(L[k + 4].split()[0]); a, b = at("# Elements", k), at("# Geometric entity indices", k)
        return [[int(v) for v in l.split()] for l in L[a + 1:a + 1 + n]], [int(l.split()[0]) for l in L[b + 1:b + 1 + n]]
    P, _ = elements("prism2"); Q, entity = elements("quad2"); root = {i for q, e in zip(Q, entity) if e == 4 for i in q}; seen = {}      # entity 4: the clamped root
    for p in P:
        for f in ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)):
            ids = [p[i] for i in f]; x = X[ids]; n = np.cross(x[1] - x[0], x[2] - x[0]); n /= np.linalg.norm(n); out = n @ (x.mean(0) - X[p[:6]].mean(0)) > 0
            seen.setdefault(frozenset(ids), []).append((ids if out else ids[::-1], float(n @ PUSH) * (1 if out else -1)))      # seen from outside
    outer = [v[0] for v in seen.values() if len(v) == 1]; used = sorted({i for f, _ in outer for i in f}); no = {i: j for j, i in enumerate(used)}
    kind = lambda f, push: "root" if all(i in root for i in f) else "pressure" if push < -0.5 else "free"
    (DATA / "mesh.json").write_text(json.dumps({"unit": "m", "elements": len(P), "nodes": [[round(float(v), 6) for v in X[i]] for i in used],
        **{k: [[no[i] for i in f] for f, push in outer if kind(f, push) == k] for k in ("root", "pressure", "free")}}, separators=(",", ":"))); print(DATA / "mesh.json")


# ---------------------------------------------------------------- the viewers
def response():
    make_history.build({"csv": str(DATA / "walkthrough.csv"), "title": "Turbine blade: pressure pulse and tip displacement", "meta": "one-period pressure pulse", "load_factor": 1e-3,
                        "load_labels": {"pressure": "pressure (kPa)"}, "output_labels": {"tip": "tip displacement (mm)"}}, OUT / "blade_response.html")


def pulse():
    info, c = read_table(DATA / "pulse_models.csv"); T = float(info["period"]); late = float(info["late_peak"]); purple = {"color": "purple+12", "width": 1.6}
    spec = {"title": "Turbine blade: five models under the one-period pulse", "meta": "one-period pressure pulse", "t": c["time"], "period": T,
                        "zoom": [late - 0.06 * T, late + 0.06 * T], "zoom_name": "zoom on a late peak", "load_height": 0.5, "loads": [{"name": "pressure", "label": "pressure (kPa)", "y": c["pressure"]}],
                        "outputs": [{"name": "tip", "label": "tip displacement (mm)", "models": {m: y for m, y in c.items() if m not in ("time", "pressure")}}],
                        "styles": {"reduced model, three master pairs": purple, "reduced model, one master pair": {"color": "purple+45", "dash": "dashed", "width": 1.6}}}
    data = make_history.data_of(spec); data["panels"][1].pop("cap"); render(data, OUT / "blade_pulse_history.html", spec["title"])      # the limits hold every model


def wind():
    info, c = read_table(DATA / "measured_wind.csv"); T = float(info["period"]); t, F = c["time"], c["full model"]; peak = t[np.argmax(np.abs(F))]
    models = {m: y for m, y in c.items() if m not in ("time", "pressure")}; dotted = {"color": "ink3", "dash": "dotted", "width": 1.8}
    spec = {"title": "Turbine blade: a measured wind", "meta": "measured wind", "t": t, "period": T, "zoom": [peak - 0.5 * T, peak + 0.5 * T], "zoom_name": "zoom at the largest displacement",
            "loads": [{"name": "pressure", "label": "pressure (kPa)", "y": c["pressure"]}], "outputs": [{"name": "tip", "label": "tip displacement (mm)", "models": models}], "styles": {OWN: dotted}}
    data = make_history.data_of(spec); load, tip, err = data["panels"]; assert len(t) <= 4000      # nothing thinned: the panel added below has the same samples
    tip["curves"] = [q for q in tip["curves"] if q["name"] != OWN]                                  # it lies on the full model: shown as a difference only
    err["row"] += 1; tip["h"], err["h"] = 1.15, 1.15
    data["panels"].insert(2, {**{k: tip[k] for k in ("share", "xlabel", "windows")}, "row": err["row"] - 1, "h": 0.8, "ylabel": "difference from the full model (mm)",
                              "curves": [{"name": m, "x": 0, "y": pack(y - F)} for m, y in models.items() if m != "full model"]})
    render(data, OUT / "blade_measured_wind.html", spec["title"])


def records():
    c = {k: np.array(v) for k, v in read_table(DATA / "error_per_record.csv")[1].items()}
    labels = {"pulse, one period": "one\nperiod", "pulse, half load": "one period,\nhalf load", "pulse, quarter period": "quarter\nperiod", "quarter period, half impulse": "quarter,\nhalf load",
              "pulse, 1/16 period": "sixteenth\nperiod", **{f"random history {i}": f"random\nhistory {i}" for i in (1, 2, 3)}}
    order = ("linear model", "static condensation, eight pairs", "static condensation, four pairs", "load projected", "reduced model, one load", "reduced model, two loads"); curves = []
    for k, m in enumerate(order):
        on = c["model"] == m; curves.append({"name": m, "line": False, "stem": True, "size": 5.5, "width": 1.2, "shift": 0.15 * (k - 2.5), "x": c["record"][on].tolist(), "y": c["error"][on].tolist(),
                                            "names": ["within three times the full model's own error" if q == "unresolved" else "" for q in c["mark"][on]]})
    own = dict(zip(c["record"][c["model"] == OWN], c["error"][c["model"] == OWN]))
    make_plot.build({"title": "Turbine blade: error on eight records", "meta": "five pulses, three random histories", "styles": {m: STYLE[m] for m in order},
                     "panels": [{"ylabel": "relative error of the tip displacement", "yscale": "log", "ylim": [1.2e-4, 0.4], "categories": [{"key": k, "label": v} for k, v in labels.items()],
                                 "vlines": [{"x": i + 0.5, "color": "ink3-60", "dash": "solid"} for i in range(7)], "curves": curves, "bands": [{"name": OWN, "x": [i - 0.5 for i in range(9)], "hi": [float(own[k]) for k in labels], "color": "grey", "alpha": 0.3}]}]},
                    OUT / "blade_error_per_record.html")


def turbulence():
    f = DATA / "turbulence_runs.csv"; c = {k: np.array(v) for k, v in read_table(f)[1].items()}; panels = []
    order = ("static condensation, eight pairs", "static condensation, four pairs", "load projected", "reduced model")
    points = lambda p: [{"name": m, "line": False, "size": 5, "from": {"table": str(f), "where": {"panel": p, "model": m}, "x": "x", "y": "y"}} for m in order]
    for k, (p, title) in enumerate((("tip", "tip displacement"), ("root moment", "root moment"))):
        on = (c["panel"] == p) & (c["model"] == OWN); i = np.argsort(c["x"][on]); x, y = c["x"][on][i], c["y"][on][i]; lim = [x[0] / 1.15, x[-1] * 1.15]; edges = [lim[0], *np.sqrt(x[1:] * x[:-1]), lim[1]]
        panels.append({"row": 0, "col": k, "title": title, "xlabel": "peak tip displacement (mm)", "ylabel": "" if k else "relative error over the record", "xscale": "log", "yscale": "log", "xlim": lim, "ylim": [1.5e-4, 3],
                       "xticks": {"at": [30, 50, 100], "labels": ["30", "50", "100"]}, "curves": points(p), "bands": [{"name": OWN, "x": edges, "hi": y.tolist(), "color": "grey", "alpha": 0.3}]})
    on = c["panel"] == "peak root shear (kN)"; top = 1.06 * max(c["x"][on].max(), c["y"][on].max())
    panels.append({"row": 0, "col": 2, "title": "peak root shear", "xlabel": "full model (kN)", "ylabel": "each model (kN)", "xlim": [0, top], "ylim": [0, top],
                   "curves": [{"name": "equal to the full model", "color": "ink3", "width": 1.2, "legend": False, "x": [0, top], "y": [0, top]}, *points("peak root shear (kN)")]})
    make_plot.build({"title": "Turbine blade: turbulence-shaped pressure", "meta": "eight runs", "note": "Right panel: the diagonal marks agreement with the full model.", "cols": [1, 1, 1.15], "styles": {m: STYLE[m] for m in order[::-1]}, "panels": panels}, OUT / "blade_reference_runs.html")


def cost():
    c = {k: np.array(v) for k, v in read_table(DATA / "cost.csv")[1].items()}; tabs = []; lim = dict(x=[4e-5, 400], y=[4e-4, 3]); size = (560, 340)
    order = ("static condensation", "load projected", "reduced model, one load", "reduced model, two loads"); at = lambda v, a: size[a == "y"] * np.log(v / lim[a][0]) / np.log(lim[a][1] / lim[a][0])
    for key, name, load in (("blade", "turbine blade", "The tip under the one-period pulse."), ("tower", "television tower", "The tip drift under a recorded earthquake."), ("arch", "shallow arch", "The crown under a short pulse.")):
        here = c["structure"] == key; curves, texts = [], []; dots = [(at(x, "x"), at(y, "y")) for x, y in zip(c["seconds"][here], c["error"][here]) if np.isfinite(y)]; boxes = []; lines = []
        for m in order:                                         # points along the joining lines, for the numbers to keep clear of
            on = here & (c["model"] == m); p, q = at(c["seconds"][on], "x"), at(c["error"][on], "y"); k = np.linspace(0, len(p) - 1, 40 * len(p)); lines += zip(np.interp(k, range(len(p)), p), np.interp(k, range(len(p)), q))
        for m in order:
            on = here & (c["model"] == m); x, y = c["seconds"][on], c["error"][on]; number = [f"{float(v):.0f}" for v in c["number"][on]]
            unit = [u if n != "1" else u.removesuffix("s") for u, n in zip(c["counts"][on], number)]
            curves.append({"name": m, "width": 1.4, "size": 5, "x": x.tolist(), "y": y.tolist(), "names": [f"{u} {n}" if u == "joint order" else f"{n} {u}" for u, n in zip(unit, number)]})
            for a, b, n in zip(x, y, number):                   # the number beside its marker, where it covers no marker and no other number
                u, v = at(a, "x"), at(b, "y"); w = 4 * len(n) + 1; best = None
                for dx, dy in ((0, 15), (0, -15), (13, 0), (-13, 0), (11, 11), (-11, 11), (11, -11), (-11, -11), (-6, 15), (6, 15), (-6, -15), (6, -15)):
                    p, q = u + dx, v + dy; bad = sum(abs(p - s) < w + 6 and abs(q - r) < 11 for s, r in dots) + 2 * sum(abs(p - s) < w + z and abs(q - r) < 11 for s, r, z in boxes) + 0.7 * any(abs(p - s) < w - 1 and abs(q - r) < 5 for s, r in lines) + (abs(dx) + abs(dy)) / 400
                    if best is None or bad < best[0]: best = (bad, dx, dy, p, q)
                boxes.append((best[3], best[4], w)); texts.append({"x": float(a), "y": float(b), "text": n, "dx": best[1], "dy": -best[2], "align": "center", "name": m, "color": STYLE[m]["color"]})
        full = float(c["seconds"][here & (c["model"] == "full model")][0])
        tabs.append({"name": name, "note": load, "panels": [{"xlabel": "computing time per period of the first mode (s)", "ylabel": "relative error over the record", "xscale": "log", "yscale": "log", "xlim": lim["x"], "ylim": lim["y"],
                     "vlines": [{"x": full, "label": f"full model: {full:.0f} s", "color": "ink", "dash": "solid", "width": 1.6}], "curves": curves, "texts": texts}]})
    make_plot.build({"title": "Error against computing time", "meta": "one point per model", "styles": {m: STYLE[m] for m in order}, "tabs": tabs,
                     "note": "Number beside a marker: mode pairs (static condensation), master pairs (load projected; on the tower its joint order), joint order (reduced model)."}, OUT / "error_against_online_cost_by_family.html")


# ---------------------------------------------------------------- the drawing: mesh, clamp, pressure, sensors
def drawing(narrow):
    m = json.loads((DATA / "mesh.json").read_text()); X = np.array(m["nodes"]); r, u, d = view(20, -27); A, B = X @ r, X @ u
    W, T, left, top, right, fs = (420, 300, 88, 56, 30, 13) if narrow else (900, 410, 170, 44, 60, 15); s = (W - left - right) / np.ptp(A); n_ = lambda v: v / np.linalg.norm(v)
    put = lambda p: np.array([left + s * (p @ r - A.min()), top + s * (B.max() - p @ u)]); L = n_(np.array([-0.3, 0.25, 0.9])); L = L[0] * r + L[1] * u + L[2] * d; faces = []
    for kind, base in (("root", (106, 109, 121)), ("pressure", (98, 124, 104)), ("free", (106, 109, 121))):
        for ids in m[kind]:
            P = X[ids]; n = n_(np.cross(P[1] - P[0], P[2] - P[0]))
            if n @ d > 0: faces.append((P.mean(0) @ d, "M" + "L".join("%.1f %.1f" % tuple(put(q)) for q in P) + "Z", "#%02x%02x%02x" % tuple(int(min(255, v * (0.5 + 0.62 * max(n @ L, 0)))) for v in base)))
    out = []
    # the clamp, hatched, behind the root
    R = X[sorted({i for f in m["root"] for i in f})]; p, q = put(R[np.argmax(R @ u)]), put(R[np.argmin(R @ u)]); w = 18 if narrow else 24; x1 = min(p[0], q[0]) - 3; y0, y1 = p[1] - 14, q[1] + 14
    out += [f'<defs><pattern id="h" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0V7" stroke="{INK2}" stroke-width="2"/></pattern></defs>',
            f'<rect x="{x1 - w:.1f}" y="{y0:.1f}" width="{w}" height="{y1 - y0:.1f}" fill="url(#h)" stroke="{INK2}"/>']
    out.append('<g stroke="#a9b3ad" stroke-width="0.5" stroke-linejoin="round">' + "".join(f'<path d="{path}" fill="{c}"/>' for _, path, c in sorted(faces, key=lambda f: f[0])) + "</g>")
    # the pressure: arrows onto the loaded face, along the direction of the load
    C = np.array([X[f].mean(0) for f in m["pressure"]]); span = np.ptp(X[:, 1]); y = (C[:, 1] - X[:, 1].min()) / span; e = put(PUSH) - put(0 * PUSH); e = e / np.linalg.norm(e) * (24 if narrow else 36)
    for at in ((0.2, 0.45, 0.7) if narrow else (0.12, 0.26, 0.4, 0.54, 0.68, 0.82)):
        for part in (0.25, 0.75):
            near = np.abs(y - at) < 0.04; h = C @ u; goal = h[near].min() + part * np.ptp(h[near]); b = put(C[np.flatnonzero(near)[np.argmin(np.abs(h[near] - goal))]]); out.append(arrow(*(b - e), *b, "#6fd35a", width=1.8))
    # the sensors: the tip's displacement, the root shear and the root moment
    tip = put(X[np.argmax(X[:, 1])]); cx = x1 - w / 2; g = e / np.linalg.norm(e) * (34 if narrow else 44); foot = np.array([cx + 4, y1 + (34 if narrow else 42)])
    out += [f'<circle cx="{tip[0]:.1f}" cy="{tip[1]:.1f}" r="5" fill="{INK}" stroke="#07070b" stroke-width="1.5"/>', arrow(*tip, *(tip + g), INK, width=2),
            text(tip[0] + (30 if narrow else 14), tip[1] + (24 if narrow else 14), "tip displacement", size=fs, anchor="middle" if narrow else "start"), arrow(*(foot - 0.1 * g), *(foot + 0.9 * g), INK, width=2),
            text(foot[0] + 12, foot[1] + 5, "root shear", size=fs, anchor="start"),
            arrow(x1 - w - 10, (y0 + y1) / 2 - 36, x1 - w - 10, (y0 + y1) / 2 + 36, INK, bend=14 if narrow else 18),
            text(x1 - w - (6 if narrow else 14), y0 - 10 if narrow else (y0 + y1) / 2 - 46, "root moment" , size=fs, anchor="middle" if narrow else "end")]
    ly = T - 22; x = 14 if narrow else 250; step = 128 if narrow else 180
    out += [f'<rect x="{x}" y="{ly - 10}" width="22" height="13" fill="url(#h)" stroke="{INK2}"/>', text(x + 30, ly + 1, "clamped root", INK2, fs - 1, "start"),
            f'<rect x="{x + step}" y="{ly - 10}" width="22" height="13" fill="#6b8a72" stroke="#a9b3ad"/>', text(x + step + 30, ly + 1, "pressure face", INK2, fs - 1, "start"),
            arrow(x + 2 * step + 6, ly - 3, x + 2 * step + 34, ly - 3, "#6fd35a"), text(x + 2 * step + 42, ly + 1, "pressure", INK2, fs - 1, "start")]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {T}" width="{W}" height="{T}" font-family="-apple-system,\'Segoe UI\',Roboto,Helvetica,sans-serif">'
           f'<title>The mesh of the blade, its clamped root, the pressure on one face and the sensors</title><rect width="{W}" height="{T}" rx="6" fill="#07070b"/>' + "".join(out) + "</svg>\n")
    f = OUT / f"blade_mesh{'_narrow' if narrow else ''}.svg"; f.write_text(svg, encoding="utf8"); print(f"{f}  {len(svg) / 1000:.0f} KB")


if __name__ == "__main__":
    if "--refresh" in sys.argv: refresh(sys.argv[sys.argv.index("--refresh") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    response(); pulse(); records(); turbulence(); wind(); cost(); drawing(False); drawing(True)
