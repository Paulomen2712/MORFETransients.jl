#!/usr/bin/env python3
"""figures_tower.py [--refresh FOLDER]: every figure of tutorials/tower.html, from the data files in tools/specs/tower/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  python tools/figures_tower.py                    rebuilds tutorials/assets/tower/*.html and the drawing of the mesh (*.svg)
  python tools/figures_tower.py --refresh FOLDER   first copies the data again. FOLDER holds the thesis's figures and the stored runs; the
                                                   walkthrough's record comes from $PACKAGE, the mesh from $DATA (defaults beside the site)

The data files are in the units of the small model the script runs: millimetres, milliseconds, newtons. They are converted here, once, to the
tower at full size: lengths and times times SIZE, forces times SIZE squared, accelerations divided by SIZE."""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from thin import read_table

SIZE = 624.0                                   # the full-size tower over the model
G = 9.80665                                    # m/s²
SECONDS = SIZE * 1e-3                          # ms -> s
METRES = SIZE * 1e-3                           # mm -> m
MEGANEWTONS = SIZE ** 2 * 1e-6                 # N  -> MN
IN_G = 1e3 / SIZE / G                          # mm/ms² -> g
DATA, OUT = HERE / "specs/tower", HERE.parent / "tutorials/assets/tower"


# ---------------------------------------------------------------- the data files
def refresh(folder):
    work = HERE.parent.parent; package = Path(os.environ.get("PACKAGE", work)); stored = Path(os.environ.get("DATA", work / "data"))
    folder = Path(folder).expanduser(); thesis = folder / "one_2026-12-03/thesis/figures/ch06/src"; runs = folder / "pc_results_2026-12-09/B"
    DATA.mkdir(parents=True, exist_ok=True)

    def write(name, info, head, rows):
        with open(DATA / name, "w", encoding="utf8", newline="") as f:
            f.writelines(f"# {l}\n" for l in info); w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
        print(DATA / name)
    (DATA / "walkthrough.csv").write_bytes((package / "examples/tower/out/walkthrough/tower.csv").read_bytes())

    # what the vertical motion adds to the tip drift: both motions minus the horizontal one alone, for every model
    tip = lambda f, column="tip_drift_mm": read_table(runs / f)[1][column]
    time = tip("fom/s1_HV_npt400/obs.csv", "time_ms"); d = {"full model": tip("fom/s1_HV_npt400/obs.csv") - tip("fom/s1_H_npt400/obs.csv")}
    for name, f in (("reduced model", "words"), ("load projected", "load_projected"), ("static condensation, four pairs", "condensation_4")):
        assert np.allclose(tip(f"histories/s1_HV_{f}.csv", "time_ms"), time, atol=1e-6)
        d[name] = tip(f"histories/s1_HV_{f}.csv") - tip(f"histories/s1_H_{f}.csv")
    record = read_table(DATA / "walkthrough.csv")[1]   # the same run of the full model as the walkthrough's
    assert np.allclose(record["full model: tip drift"], tip("fom/s1_HV_npt400/obs.csv"), atol=1e-6)
    write("vertical_increment.csv", ["increment of the tip drift (mm) due to the vertical motion, small model"], ["time (ms)", *d],
          [[f"{v:.7g}" for v in r] for r in zip(time, *d.values())])

    # the errors, from the table of the thesis's figure
    short = {"word series, total degree ": "reduced model, joint order ", "static condensation, 8 pairs": "static condensation, eight pairs"}
    t = read_table(thesis / "tower_error_by_joint_order.csv")[1]; rows = []
    for readout, series, s, v in zip(t["readout"], t["series"], t["size"], t["value"]):
        if "alerkin" in series: continue                                      # a kind of model the tutorials leave out
        kind = "extrapolated" if "against the extrapolated" in series else "stored step"
        name = re.sub(r", against the (full model at|extrapolated).*", "", series)
        if name.startswith("full model's own"): name = "full model's own error"
        if name.startswith("own error of the extra"): name, kind = "own error of the extrapolated reference", "extrapolated"
        for a, b in short.items(): name = name.replace(a, b)
        rows.append([readout, name, kind, f"{s:g}", f"{v:.6g}"])
    write("error_by_joint_order.csv", ["relative error over the record against a factor on both motions"], ["sensor", "model", "reference", "factor", "error"], rows)

    # the two bending shapes along the axis, with the frequencies of the small model
    f = {int(m): v for m, v in zip(*(read_table(folder / "investigations/night_2026-11-22/runs/b_tower/b1/b1_modes.csv")[1][k] for k in ("mode", "ball_Hz")))}
    t = read_table(thesis / "tower_mesh_shapes_readouts.csv")[1]; rows = []
    for s, z, v in zip(t["shape"], t["z_mm"], t["displacement_scaled"]):
        mode = 1 if s.startswith("first") else 3; assert s.endswith(f"{f[mode]:.0f} Hz"); rows.append([mode, f[mode], f"{z:g}", f"{v:.6g}"])
    write("shapes.csv", ["bending shapes along the axis, scaled to 1 at the largest displacement; frequency (Hz) and height (mm) of the small model"], ["mode", "frequency", "z", "shape"], rows)

    # the mesh: corner nodes, outer faces, and the faces in the plane through the ball's centre
    L = (stored / "tower/fixtures/investigations/night_2026-11-22/runs/b1_mesh/mesh/fsturm_3x3_nz25_ball_R2.5_b1.msh").read_text().split("\n"); X, cells = {}, []
    k = L.index("$Nodes") + 1; blocks = int(L[k].split()[0]); k += 1
    for _ in range(blocks):
        n = int(L[k].split()[3])
        for a, s in zip(L[k + 1:k + 1 + n], L[k + 1 + n:k + 1 + 2 * n]): X[int(a)] = [float(v) for v in s.split()[:3]]
        k += 1 + 2 * n
    k = L.index("$Elements") + 1; blocks = int(L[k].split()[0]); k += 1
    for _ in range(blocks):
        _, _, kind, n = map(int, L[k].split())
        if kind == 5: cells += [[int(v) for v in s.split()[1:9]] for s in L[k + 1:k + 1 + n]]
        k += 1 + n
    seen = {}
    for c in cells:
        mid = np.mean([X[i] for i in c], 0)
        for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
            ids = [c[i] for i in f]; P = np.array([X[i] for i in ids]); n = np.cross(P[2] - P[0], P[3] - P[1])
            seen.setdefault(frozenset(ids), []).append(ids if n @ (P.mean(0) - mid) > 0 else ids[::-1])      # seen from outside
    outer = [v[0] for v in seen.values() if len(v) == 1]; ball = [v[0] for v in seen.values() if all(abs(X[i][2] - 184) < 1e-6 for i in v[0])]
    used = sorted({i for f in outer + ball for i in f}); new = {i: j for j, i in enumerate(used)}
    (DATA / "mesh.json").write_text(json.dumps({"unit": "mm, small model", "nodes": [[round(v, 4) for v in X[i]] for i in used],
        "outer": [[new[i] for i in f] for f in outer], "section_through_ball": [[new[i] for i in f] for f in ball]}, separators=(",", ":")))
    print(DATA / "mesh.json")


# ---------------------------------------------------------------- the viewers
def response():
    spec = {"csv": str(DATA / "walkthrough.csv"), "title": "Television tower: earthquake, tip drift, base shear", "meta": "Hector Mine earthquake · full size",
            "xlabel": "time (s)", "time_factor": SECONDS, "load_factor": IN_G, "output_factor": {"tip drift": METRES, "base shear": MEGANEWTONS},
            "rename": {"horizontal": "horizontal ground motion", "vertical": "vertical ground motion"},
            "load_labels": {n: "ground acceleration (g)" for n in ("horizontal ground motion", "vertical ground motion")},
            "output_labels": {"tip drift": "tip drift (m)", "base shear": "base shear (MN)"}, "period_name": "one master period"}
    make_history.build(spec, OUT / "tower_response.html")


def increment():
    cols = read_table(DATA / "vertical_increment.csv")[1]; info, walk = read_table(DATA / "walkthrough.csv"); t = cols["time (ms)"]; period = float(info["period"])
    assert np.allclose(t, walk["time"], atol=1e-5)
    spec = {"title": "Television tower: increment due to the vertical motion", "meta": "Hector Mine earthquake · full size", "t": t * SECONDS, "period": period * SECONDS,
            "period_name": "one master period", "zoom": [5 * period * SECONDS, min(6 * period, t[-1]) * SECONDS],
            "loads": [{"name": f"{n} ground motion", "label": "ground acceleration (g)", "y": walk[f"load: {n}"] * IN_G} for n in ("horizontal", "vertical")],
            "outputs": [{"name": "increment of the tip drift", "label": "increment of the tip drift (m)", "models": {m: y * METRES for m, y in cols.items() if m != "time (ms)"}}],
            "styles": {"static condensation, four pairs": {"dash": "dotted", "width": 1.8}}}
    make_history.build(spec, OUT / "tower_vertical_increment.html")


def orders():
    f = DATA / "error_by_joint_order.csv"; t = read_table(f)[1]; col = {k: np.array(t[k]) for k in t}
    look = {"load projected": ("blue", None, "square"), "reduced model, joint order 1": ("purple+55", "dotted", "triangle"), "reduced model, joint order 2": ("purple+35", "dashed", "diamond"),
            "reduced model, joint order 3": ("purple+12", None, "circle"), "static condensation, eight pairs": ("orange", None, "hexagon")}
    pick = lambda sensor, model, kind: {"table": "t", "where": {"sensor": sensor, "model": model, "reference": kind}, "x": "factor", "y": "error"}
    panels = []
    for k, sensor in enumerate(("tip drift", "base shear")):
        curves = []
        for model, (c, dash, mark) in look.items():
            style = {"name": model, "color": c, "marker": mark, **({"dash": dash} if dash else {})}
            curves.append({**style, "open": True, "size": 4.5, "width": 2 if model.endswith("order 3") else 1.5, "from": pick(sensor, model, "stored step")})
            curves.append({**style, "line": False, "size": 5, "legend": False, "from": pick(sensor, model, "extrapolated")})
        curves.append({"name": "full model's own error", "color": "ink", "marker": "cross", "width": 1.6, "from": pick(sensor, "full model's own error", "stored step")})
        own = (col["sensor"] == sensor) & (col["model"] == "own error of the extrapolated reference")
        for s, v in zip(col["factor"][own], col["error"][own]):
            curves.append({"name": "own error of the extrapolated reference", "color": "ink2", "dash": "dotted", "width": 2, "legend": bool(s == 1), "x": [s / 1.14, s, s * 1.14], "y": [v] * 3})
        panels.append({"row": 0, "col": k, "xlabel": "factor s on both ground motions", "ylabel": f"relative error, {sensor}", "xscale": "log", "yscale": "log", "xlim": [0.21, 3.7],
                       "decades": 6, "xticks": {"at": [0.25, 0.5, 1, 1.5, 2, 3], "labels": ["0.25", "0.5", "1", "1.5", "2", "3"]}, "curves": curves})
    slope = []
    for order in "123":
        k = (col["sensor"] == "tip drift") & (col["model"] == f"reduced model, joint order {order}") & (col["reference"] == "stored step") & (col["factor"] >= 1)
        slope.append(f"{np.polyfit(np.log(col['factor'][k]), np.log(col['error'][k]), 1)[0]:.1f}")
    note = f"Tip drift, fitted slope from s = 1 on: {slope[0]}, {slope[1]} and {slope[2]} at joint orders 1, 2 and 3. Filled markers: against the extrapolated reference."
    make_plot.build({"title": "Television tower: error by joint order", "meta": "s = 1: the run of this page", "note": note, "tables": {"t": str(f)}, "panels": panels}, OUT / "tower_error_by_joint_order.html")


# ---------------------------------------------------------------- the drawing: mesh, two shapes, section
INK, INK2, HAIR, GREEN, GREEN2 = "#e8e8ee", "#a0a0b0", "#33333f", "#4fb33c", "#9bcb92"

def view(elev, azim):
    e, a = np.radians([elev, azim]); d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); r = np.array([-np.sin(a), np.cos(a), 0]); return r, np.cross(d, r), d

def polygons(X, faces, put, base, edge, width, opacity=1.0, see=(12, -62), light=(-0.3, 0.25, 0.9)):
    r, u, d = view(*see); L = np.array(light) / np.linalg.norm(light); L = L[0] * r + L[1] * u + L[2] * d; out = []; rgb = np.array([int(base[i:i + 2], 16) for i in (1, 3, 5)])
    for ids in faces:
        P = X[ids]; n = np.cross(P[2] - P[0], P[3] - P[1]); n /= np.linalg.norm(n)
        if n @ d <= 0: continue
        c = "#%02x%02x%02x" % tuple(int(v) for v in np.clip(rgb * (0.5 + 0.62 * max(n @ L, 0)), 0, 255))
        out.append((P.mean(0) @ d, f'<path d="M{"L".join("%.1f %.1f" % put(q @ r, q @ u) for q in P)}Z" fill="{c}"/>'))
    return f'<g stroke="{edge}" stroke-width="{width}" stroke-linejoin="round" opacity="{opacity}">' + "".join(p for _, p in sorted(out, key=lambda q: q[0])) + "</g>"

def text(x, y, s, colour=INK, size=15, anchor="middle"): return f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{size}" text-anchor="{anchor}">{s}</text>'

def arrow(x0, y0, x1, y1, colour, bend=0.0, width=1.8):
    """a line, or an arc that bulges by `bend`, with its head at the second point"""
    a, b = np.array([x0, y0], float), np.array([x1, y1], float); n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a); c = (a + b) / 2 + 2 * bend * n
    t = (b - c) / np.linalg.norm(b - c); w = np.array([-t[1], t[0]]); e = b - 8 * t; p, q = b - 10 * t + 4.2 * w, b - 10 * t - 4.2 * w
    return f'<path d="M{a[0]:.1f} {a[1]:.1f}Q{c[0]:.1f} {c[1]:.1f} {e[0]:.1f} {e[1]:.1f}" fill="none" stroke="{colour}" stroke-width="{width}"/><path d="M{b[0]:.1f} {b[1]:.1f}L{p[0]:.1f} {p[1]:.1f}L{q[0]:.1f} {q[1]:.1f}Z" fill="{colour}"/>'

def drawing(narrow):
    m = json.loads((DATA / "mesh.json").read_text()); X = np.array(m["nodes"]) * METRES; H = X[:, 2].max(); S = read_table(DATA / "shapes.csv")[1]
    W, T, foot, tall = (420, 820, 414, 330) if narrow else (900, 504, 434, 360); scale = tall / H; fs = 13 if narrow else 15
    at = [58, 180, 350] if narrow else [98, 298, 498]; out = []
    for k, x in enumerate(at):
        put = lambda a, b, x=x: (x + scale * a, foot - scale * b)
        out.append(polygons(X, m["outer"], put, "#6a6d79", "#b4b7c4" if k == 0 else "#9a9daa", 0.55 if k == 0 else 0.35, 1 if k == 0 else 0.4))
        if k == 0: out += [text(x, foot - tall - 34, "mesh", size=fs), text(x, foot - tall - 16, f"{H:.0f} m high", INK2, fs - 2)]; continue
        on = S["mode"] == (1, 3)[k - 1]; z, p = S["z"][on] * METRES, S["shape"][on]; f = S["frequency"][on][0] / SIZE; p = p * np.sign(p[-1]); amp = 0.085 * H
        w, s = np.interp(X[:, 2], z, p), np.interp(X[:, 2], z, np.gradient(p, z))               # every section moves as a rigid plate
        out.append(polygons(X + np.stack([amp * w, 0 * w, -amp * s * X[:, 0]], -1), m["outer"], put, "#9558b2", "#d0aee0", 0.5))
        out += [text(x + 6, foot - tall - 34, ("first", "second")[k - 1] + " bending", size=fs), text(x + 6, foot - tall - 16, f"{f:.3g} Hz", INK2, fs - 2)]
    # the sensors at the base, beside the first shape; the two ground motions, under the mesh
    x = at[1] + (20 if narrow else 24)
    out += [arrow(x, foot - 10, x + 30, foot - 10, INK), text(x + 36, foot - 5, "base shear", size=fs - 1, anchor="start"),
            arrow(x + 2, foot - 78, x + 2, foot - 38, INK, bend=-13), text(x + 24, foot - 53, "base moment", size=fs - 1, anchor="start")]
    x, y = at[0] - 40, foot + 52
    out += [arrow(x, y, x + 34, y, GREEN), text(x + 40, y + 5, "x, horizontal motion", GREEN, fs - 1, "start"), arrow(x, y, x, y - 34, GREEN2), text(x + 8, y - 22, "z, vertical motion", GREEN2, fs - 1, "start")]
    # the section through the ball's centre
    cx, cy, r = (222, 658, 10.2) if narrow else (758, 240, 11.4); put = lambda a, b: (cx + r * a, cy - r * b); edge = 9.8 * r
    for ids in m["section_through_ball"]: out.append(f'<path d="M{"L".join("%.1f %.1f" % put(*X[i][:2]) for i in ids)}Z" fill="#3a3c46" stroke="#b4b7c4" stroke-width="1"/>')
    out += [f'<path d="M{cx - edge:.1f} {cy - edge:.1f}V{cy + edge:.1f}H{cx + edge:.1f}" fill="none" stroke="{INK2}" stroke-width="1"/>', text(cx, cy - edge - (12 if narrow else 30), "section through the ball's centre" if narrow else "section through", size=fs)]
    if not narrow: out.append(text(cx, cy - edge - 12, "the ball's centre", size=fs))
    for v in (-5, 0, 5):
        n = str(v).replace("-", "−"); out += [f'<path d="M{cx + r * v:.1f} {cy + edge:.1f}v5M{cx - edge:.1f} {cy - r * v:.1f}h-5" stroke="{INK2}"/>', text(cx + r * v, cy + edge + 20, n, INK2, fs - 2), text(cx - edge - 9, cy - r * v + 4, n, INK2, fs - 2, "end")]
    out += [text(cx, cy + edge + 40, "x (m)", INK2, fs - 1), f'<g transform="translate({cx - edge - 34:.1f} {cy:.1f}) rotate(-90)">{text(0, 0, "y (m)", INK2, fs - 1)}</g>']
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {T}" width="{W}" height="{T}" font-family="-apple-system,\'Segoe UI\',Roboto,Helvetica,sans-serif">'
           f'<title>The tower\'s mesh, its two bending shapes and a section through the ball</title><rect width="{W}" height="{T}" rx="6" fill="#07070b"/>' + "".join(out) + "</svg>\n")
    f = OUT / f"tower_mesh_shapes{'_narrow' if narrow else ''}.svg"; f.write_text(svg, encoding="utf8"); print(f"{f}  {len(svg) / 1000:.0f} KB")


if __name__ == "__main__":
    if "--refresh" in sys.argv: refresh(sys.argv[sys.argv.index("--refresh") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    response(); increment(); orders(); drawing(False); drawing(True)
