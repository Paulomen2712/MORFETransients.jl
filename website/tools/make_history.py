#!/usr/bin/env python3
"""make_history.py SPEC.json OUT.html: one interactive viewer of time histories (load, responses, running relative error).
Viewer code adapted from MORFE.jl's website (MIT licence). Format of the spec: TEMPLATE.md.

  build(spec, out)                          spec (dict) -> page
  from_walkthrough_csv(path, overrides)     a walkthrough's CSV (write_record of examples/common/Walkthrough.jl) -> spec
  data_of(spec)                             spec -> the viewer's data, for pages that swap several of them with V.setData"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thin import pack, pack_x, read_table, render, resolve, thin_with_window

ROLE = {"full model": dict(color="ink", width=3.2), "measured": dict(color="ink", width=3.2), "sampled": dict(color="ink", width=3.2),
        "load projected": dict(color="blue", width=1.5), "linear model": dict(color="blue", width=1.5),
        "static condensation": dict(color="orange", width=1.5), "reduced model": dict(color="purple+12", width=1.5),
        "identified model": dict(color="purple+12", width=1.5)}                # this is also the order of drawing: the reference first
NAMES = {"words": "reduced model", "fitted model": "identified model"}          # the walkthroughs' names -> the site's
REFERENCES = ("full model", "measured", "sampled")
LOADS = [dict(color="green"), dict(color="green+45"), dict(color="green+25", dash="dashed"), dict(color="green-25")]


def style_of(name):
    """A variant ("reduced model, joint order 1") takes its model's colour; give it a lighter one or a dash in spec["styles"]."""
    for k, s in ROLE.items():
        if name.startswith(k): return dict(s)
    return dict(color="grey", width=1.4)


def rank(name):
    return next((i for i, k in enumerate(ROLE) if name.startswith(k)), len(ROLE))


def rms(t, y):
    return float(np.sqrt(np.trapezoid(y ** 2, t) / (t[-1] - t[0])))


def relative_error(ref, y):
    """Over the whole record: norm of the difference over norm of the reference."""
    ok = np.isfinite(ref) & np.isfinite(y)
    return float(np.linalg.norm((y - ref)[ok]) / np.linalg.norm(ref[ok]))


def running_error(t, ref, y, period):
    """Root mean square of the difference over a window of one period centred at each time (cut at the record's ends), divided by the
    reference's root mean square over the whole record."""
    e2 = (y - ref) ** 2; s = np.concatenate([[0], np.cumsum(np.diff(t) * (e2[1:] + e2[:-1]) / 2)])
    a, b = np.maximum(t - period / 2, t[0]), np.minimum(t + period / 2, t[-1])
    return np.sqrt(np.maximum(np.interp(b, t, s) - np.interp(a, t, s), 0) / (b - a)) / rms(t, ref)


def percent(v):
    v *= 100
    return f"{v:.2g} %" if 0.001 <= v < 99.5 else (f"{v:.0f} %" if v >= 99.5 else f"{v:.1e} %".replace("e-0", "e-"))


def heading(name, label):
    """'tip drift' and 'tip drift (mm)' -> 'tip drift (mm)'; 'mass 1' and 'displacement' -> 'mass 1, displacement'"""
    if not label or label == name: return name
    return label if label.lower().startswith(name.lower()) else f"{name}, {label}"


def array(v, base):
    """numbers, {"start","step","n"}, or {"csv": path, "column": name, "factor": 1, "every": 1}"""
    if isinstance(v, dict):
        if "csv" in v:
            c = np.asarray(read_table(resolve(v["csv"], base))[1][v["column"]], float)
            return c[::v.get("every", 1)] * v.get("factor", 1) + v.get("offset", 0)
        return v["start"] + v["step"] * np.arange(v["n"])
    return np.array([np.nan if x is None else x for x in v], float) if isinstance(v, list) else np.asarray(v, float)


def from_walkthrough_csv(path, overrides=None):
    """overrides: any key of the spec, plus
      rename       {"old": "new"} for models, outputs and loads (the walkthroughs' "words" and "fitted model" are renamed already)
      drop         names of models, outputs or loads to leave out
      time_factor, load_factor, output_factor      a number, or {"name": number}: to change units (give the new labels too)
      output_labels {"tip drift": "tip drift (mm)"}, load_labels {"horizontal": "ground acceleration (m/s²)"}
      window       [a, b] part of the record to keep, in the CSV's time unit"""
    o = dict(overrides or {}); info, cols = read_table(path)
    ren = {**NAMES, **o.pop("rename", {})}; drop = set(o.pop("drop", [])); new = lambda n: ren.get(n, n)
    factor = lambda f, n: f.get(n, 1) if isinstance(f, dict) else (1 if f is None else f)
    tf, lf, of = o.pop("time_factor", 1), o.pop("load_factor", None), o.pop("output_factor", None)
    ol, ll, win = o.pop("output_labels", {}), o.pop("load_labels", {}), o.pop("window", None)
    t = cols["time"]; keep = slice(None) if win is None else slice(*np.searchsorted(t, [win[0], win[1] * (1 + 1e-12)]))
    loads, outputs, labels = [], {}, [s.strip() for s in info.get("response_label", "").split(" | ")]; order = []
    for c in list(cols)[1:]:
        m, r = c.split(": ", 1)
        if m == "load":
            n = new(r)
            if n not in drop and r not in drop:
                loads.append({"name": n, "label": ll.get(n, info.get("load_label", "load")), "y": cols[c][keep] * factor(lf, n)})
            continue
        if r not in order: order.append(r)
        n, m = new(r), new(m)
        if {r, n, m} & drop: continue
        if n not in outputs:
            outputs[n] = {"name": n, "label": ol.get(n, labels[min(order.index(r), len(labels) - 1)]), "models": {}}
        outputs[n]["models"][m] = cols[c][keep] * factor(of, n)
    spec = {"title": info.get("title", ""), "xlabel": info.get("time_label", "time (s)"), "t": t[keep] * tf, "loads": loads,
            "outputs": list(outputs.values()), "period": float(info["period"]) * tf if "period" in info else None}
    if "zoom" in info: spec["zoom"] = [float(v) * tf for v in info["zoom"].split()]
    spec.update(o)
    return spec


def expand(spec, base=None):
    """A spec with "csv": path is a walkthrough's CSV with the other keys as overrides; arrays given as objects become numbers."""
    if "csv" in spec:
        spec = dict(spec); return from_walkthrough_csv(resolve(spec.pop("csv"), base), spec)
    if not isinstance(spec["t"], np.ndarray):
        spec = {**spec, "t": array(spec["t"], base), "loads": [{**l, "y": array(l["y"], base)} for l in spec.get("loads", [])],
                "outputs": [{**q, "models": {m: array(y, base) for m, y in q["models"].items()}} for q in spec["outputs"]]}
    return spec


def errors_of(spec):
    """{output: {model: relative error over the whole record}} from the unthinned series"""
    out = {}
    for q in spec["outputs"]:
        ref = spec.get("reference") or next((m for m in q["models"] if m in REFERENCES), None)
        if ref in q["models"]:
            out[q["name"]] = {m: relative_error(q["models"][ref], y) for m, y in sorted(q["models"].items(), key=lambda p: -rank(p[0])) if m != ref}
    return out


def data_of(spec, base=None):
    spec = expand(spec, base); t = np.asarray(spec["t"], float); outs, loads = spec["outputs"], spec.get("loads", [])
    if not outs: raise SystemExit("no outputs in the spec")
    for what, y in [(l["name"], l["y"]) for l in loads] + [(f'{q["name"]}, {m}', y) for q in outs for m, y in q["models"].items()]:
        if len(y) != len(t): raise SystemExit(f"{what}: {len(y)} values for {len(t)} times")
    loads = [l for l in loads if np.any(l["y"])] or loads[:1]                    # a load that is zero all along is not drawn
    period, many = spec.get("period"), len(outs) > 2; zoom = spec.get("zoom", "auto"); err = errors_of(spec)
    refs = {q["name"]: spec.get("reference") or next((m for m in q["models"] if m in REFERENCES), None) for q in outs}
    if zoom == "auto":                                 # one period on each side of the largest response
        y = next(iter(outs[0]["models"].values())) if refs[outs[0]["name"]] is None else outs[0]["models"][refs[outs[0]["name"]]]
        c = t[np.nanargmax(np.abs(y))]; zoom = [max(t[0], c - period), min(t[-1], c + period)] if period else None
        if zoom and zoom[1] - zoom[0] > 0.6 * (t[-1] - t[0]): zoom = None
    idx = thin_with_window(t, [l["y"] for l in loads] + [y for q in outs for y in q["models"].values()], spec.get("max_points", 4000), zoom)
    arrays, panels, styles, stat = [pack_x(t, idx)], [], {}, spec.get("styles", {})
    named = len(loads) > 1
    look = {}
    for k, l in enumerate(loads):                      # loads with the same label share one panel
        n = l["name"] if named or l["name"].startswith("load") else f'load: {l["name"]}'
        look[n] = {"width": 1.5, **LOADS[k % len(LOADS)], **({"step": True} if l.get("step") else {}), **stat.get(l["name"], {})}
        c = {"name": n, "x": 0, "y": pack(l["y"][idx])}
        p = next((p for p in panels if p["ylabel"] == l.get("label", "load")), None)
        if p: p["curves"].append(c)
        else: panels.append({"row": len(panels), "h": spec.get("load_height", 0.7), "ylabel": l.get("label", "load"), "curves": [c]})
    row = len(panels); names = []
    for q in outs: names += [m for m in q["models"] if m not in names]
    for m in sorted(names, key=rank): styles[m] = {**style_of(m), **stat.get(m, {})}
    styles.update(look)
    for k, q in enumerate(outs):
        p = {"row": row + (0 if many else k), "h": 1.35 if len(outs) == 1 or many else 1.1, "ylabel": heading(q["name"], q.get("label", "")),
             "curves": [{"name": m, "x": 0, "y": pack(y[idx])} for m, y in sorted(q["models"].items(), key=lambda p: rank(p[0]))]}
        if refs[q["name"]] in q["models"]: p["cap"] = refs[q["name"]]           # a model that runs away must not flatten the reference
        if "ylim" in q: p["ylim"] = q["ylim"]
        if many: p["show"] = {"output": k}
        panels.append(p)
    row += 1 if many else len(outs)
    if spec.get("error", True) and period and any(err.values()):
        for group in ([[q] for q in outs] if many else [outs]):
            curves = []
            for k, q in enumerate(group):
                for m in err.get(q["name"], {}):
                    c = {"name": m, "x": 0, "y": pack(running_error(t, q["models"][refs[q["name"]]], q["models"][m], period)[idx], log=True)}
                    if len(group) > 1: c["tag"] = q["name"]; c["width"] = 1.4
                    if k: c["dash"] = "dashed" if k == 1 else "dotted"
                    c["legend"] = False; curves.append(c)
            label = "relative error, running over one period" if spec.get("period_name") is None else f'relative error, running over {spec["period_name"]}'
            if len(group) > 1: label = f'running error (solid: {group[0]["name"]}, dashed: {group[1]["name"]})'
            p = {"row": row, "h": 1.0, "ylabel": spec.get("error_label", label), "yscale": "log", "yformat": "percent", "decades": 4, "curves": curves, "optional": True}
            if "error_ylim" in spec: p["ylim"] = spec["error_ylim"]
            if many: p["show"] = {"output": outs.index(group[0])}
            panels.append(p)
    for p in panels: p["share"] = "t"; p["xlabel"] = spec.get("xlabel", "time (s)"); p["windows"] = [{"x0": zoom[0], "x1": zoom[1]}] if zoom else []
    full = spec.get("xlim", [float(t[0]), float(t[-1])])
    tabs = [{"id": "view", "items": [{"name": "full record", "xlim": full}, {"name": spec.get("zoom_name", "zoom"), "xlim": [float(v) for v in zoom]}]}] if zoom else \
           [{"id": "view", "items": [{"name": "full record", "xlim": full}]}]
    say = lambda e: ", ".join(f"{m} {percent(v)}" for m, v in e.items())
    if many: tabs.append({"id": "output", "items": [{"name": q["name"], **({"note": f'Relative error over the whole record: {say(err[q["name"]])}.'} if err.get(q["name"]) else {})} for q in outs]})
    note = spec.get("note", "")
    if not many and any(err.values()):
        auto = "Relative error over the whole record: " + ("; ".join(f"{q}: {say(e)}" for q, e in err.items()) if len(err) > 1 else say(next(iter(err.values())))) + "."
        if len(outs) > 1 and period and spec.get("error", True): auto += f' The running error is taken over {spec.get("period_name", "one period")}.'
        note = (auto + " " + note).strip()
    if not zoom: tabs = tabs[1:]
    if not zoom:
        for p in panels: p["xlim"] = full
    return {"title": spec.get("title", ""), "meta": spec.get("meta", spec.get("title", "")), "note": note, "labels": "top", "hover": "x",
            "xpad": 0, "arrays": arrays, "styles": styles, "tabs": tabs, "panels": panels, **({"hidden": spec["hidden"]} if "hidden" in spec else {})}


def build(spec, out, base=None, **page):
    data = data_of(spec, base)
    return render(data, out, spec.get("title") or data["title"], **page)


if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit(__doc__)
    f = Path(sys.argv[1])
    build({"csv": str(f.resolve())} if f.suffix == ".csv" else json.loads(f.read_text(encoding="utf8")), sys.argv[2], f.resolve().parent)
