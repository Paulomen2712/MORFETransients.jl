#!/usr/bin/env python3
"""make_plot.py SPEC.json OUT.html: one interactive viewer of x-y panels (errors, sweeps, spectra, phase plots, histories without a load).
Viewer code adapted from MORFE.jl's website (MIT licence). Format of the spec: TEMPLATE.md.

  build(spec, out)      spec (dict) -> page
  data_of(spec)         spec -> the viewer's data, for pages that swap several of them with V.setData"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from thin import pack, pack_x, read_table, render, resolve, thin_with_window
from make_history import style_of

MARKERS = ("circle", "square", "diamond", "triangle", "hexagon", "cross")


def rows_of(src, spec, base):
    """The rows of a table that a curve takes: {"table": name in spec["tables"] or a path, "where": {column: value}, "every": n}"""
    path = spec.get("tables", {}).get(src["table"], src["table"]); info, cols = read_table(resolve(path, base))
    n = len(next(iter(cols.values()))); keep = np.ones(n, bool)
    for k, v in src.get("where", {}).items():
        if k not in cols: raise SystemExit(f"{path} has no column {k!r}; it has {list(cols)}")
        want = v if isinstance(v, list) else [v]
        if isinstance(cols[k], np.ndarray): keep &= np.isin(cols[k], np.array(want, float))
        else: keep &= np.array([c in want for c in cols[k]])
    if not keep.any(): raise SystemExit(f"{path}: no row with {src.get('where')}")
    return cols, np.flatnonzero(keep)[::src.get("every", 1)], path


def column(cols, rows, what, path, keys=None):
    if isinstance(what, (int, float)): return np.full(len(rows), float(what))
    if what not in cols: raise SystemExit(f"{path} has no column {what!r}; it has {list(cols)}")
    c = cols[what]
    if isinstance(c, np.ndarray) and keys is None: return c[rows].astype(float)
    if keys is None: raise SystemExit(f"{path}: the column {what!r} holds text; give the panel categories")
    num = lambda k: float(k) if isinstance(c, np.ndarray) else k
    pos = {num(k): i for i, k in enumerate(keys)}
    missing = {str(c[r]) for r in rows if c[r] not in pos}
    if missing: raise SystemExit(f"{path}: {sorted(missing)} are not among the panel's categories")
    return np.array([pos[c[r]] for r in rows], float)


def series(c, panel, spec, base):
    """x, y (and lo, hi) of a curve or band as numbers"""
    c = dict(c); keys = [k.get("key", k.get("label")) if isinstance(k, dict) else k for k in panel.get("categories", [])] or None
    if "from" in c:
        src = c.pop("from"); cols, rows, path = rows_of(src, spec, base)
        for k in ("x", "y", "lo", "hi"):
            if k in src: c[k] = column(cols, rows, src[k], path, keys if k == "x" else None)
        if "names" in src: c["names"] = [str(cols[src["names"]][r]) for r in rows]
        if src.get("sort"):
            i = np.argsort(c["x"], kind="stable"); c.update({k: c[k][i] for k in ("x", "y", "lo", "hi") if k in src})
    num = lambda v: np.array([np.nan if u is None else u for u in v], float) if isinstance(v, list) else np.asarray(v, float)
    for k, f in (("x", "x_factor"), ("y", "y_factor"), ("lo", "y_factor"), ("hi", "y_factor")):
        if c.get(k) is not None:
            if k == "x" and keys and isinstance(c[k], list) and c[k] and isinstance(c[k][0], str): c[k] = [keys.index(u) for u in c[k]]
            c[k] = num(c[k]) * c.get(f, 1)
    c["x"] = c["x"] + c.pop("shift", 0)
    c.pop("x_factor", None); c.pop("y_factor", None)
    return c


def data_of(spec, base=None):
    arrays, known, styles = [], {}, {}

    def shared(x, idx):
        k = (x.tobytes(), idx.tobytes())
        if k not in known: known[k] = len(arrays); arrays.append(pack_x(x, idx))
        return known[k]
    for n, s in spec.get("styles", {}).items(): styles[n] = s
    items = spec.get("tabs"); panels = []; tabs = []
    if items:
        tabs = [{"id": "set", "items": [{k: t[k] for k in ("name", "note", "rows", "cols", "xlim") if k in t} for t in items]}]
        todo = [({**p, "show": {"set": k}}) for k, t in enumerate(items) for p in t.get("panels", [])]
        todo += [p for p in spec.get("panels", [])]                                # panels outside the tabs stay in every tab
    else: todo = spec["panels"]
    for p0 in todo:
        p = {k: v for k, v in p0.items() if k not in ("curves", "bands")}; log = p.get("yscale") == "log"; p["curves"], p["bands"] = [], []
        if spec.get("sharex") and "share" not in p: p["share"] = "x" if spec["sharex"] is True else f'{spec["sharex"]}{p.get("col", 0)}'
        for kind in ("curves", "bands"):
            for c in p0.get(kind, []):
                c = series(c, p, spec, base); ys = [c[k] for k in ("y", "lo", "hi") if c.get(k) is not None]; x = c["x"]; n = len(ys[0])
                if len(x) not in (n, n + 1) or any(len(y) != n for y in ys): raise SystemExit(f'{c.get("name")}: {len(x)} x values for {[len(y) for y in ys]} y values')
                up = len(x) == n and np.all(np.diff(x) >= 0); most = spec.get("max_points", 4000)
                if n > most and not up: raise SystemExit(f'{c.get("name")}: {n} points whose x does not grow; take every k-th row ("every")')
                idx = thin_with_window(x, ys, most, (p.get("windows") or [None])[0] and (p["windows"][0]["x0"], p["windows"][0]["x1"])) if n > most else None
                for k in ("y", "lo", "hi"):
                    if c.get(k) is not None: c[k] = pack(c[k] if idx is None else c[k][idx], log)
                c["x"] = shared(x, np.arange(len(x)) if idx is None else idx)
                if c.get("marker") and c["marker"] not in MARKERS: raise SystemExit(f'marker {c["marker"]!r}: use one of {MARKERS}')
                if kind == "curves" and "name" not in c: raise SystemExit("every curve needs a name")
                p[kind].append(c)
                if kind == "curves" and c["name"] not in styles and "color" not in c: styles[c["name"]] = style_of(c["name"])
        if not p["bands"]: del p["bands"]
        panels.append(p)
    keep = {k: spec[k] for k in ("title", "meta", "note", "rows", "cols", "labels", "hover", "xpad", "hidden", "stack", "aria") if k in spec}
    keep.setdefault("meta", spec.get("title", ""))
    return {**keep, "arrays": arrays, "styles": styles, "tabs": tabs, "panels": panels}


def build(spec, out, base=None, **page):
    return render(data_of(spec, base), out, spec.get("title"), **page)


if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit(__doc__)
    f = Path(sys.argv[1]); build(json.loads(f.read_text(encoding="utf8")), sys.argv[2], f.resolve().parent)
