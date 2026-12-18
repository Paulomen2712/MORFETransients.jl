#!/usr/bin/env python3
"""figures_swimmer.py [--refresh FOLDER]: every figure of tutorials/swimmer.html, from the data files in tools/specs/swimmer/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  response.html           a test record, measured and predicted: written by examples/swimmer/walkthrough.jl
  records.html            one training record with its noise, and one stroke period of all sixteen
  order_of_torques.html   two pulses in both orders and a loop in both senses: full model, identified model, products only
  setup.svg, setup_narrow.svg     the drawing of the swimmer (geometry of the thesis's sketch, no data)

--refresh copies the data again: FOLDER holds the thesis's figures and the simulator's settings; the walkthrough's record comes from $PACKAGE,
the stored records from $DATA (defaults beside the site).
Lengths are stored in metres and drawn in micrometres; time is in stroke periods T. The simulation has no unit of force, so every torque
is divided by the joints' stiffness, the same for both: it reads as the angle that the torque would hold at rest."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from thin import read_table

DATA, OUT = HERE / "specs/swimmer", HERE.parent / "tutorials/assets/swimmer"
UM = 1e6                                                                         # m -> µm
TORQUE = "torque / joint stiffness (rad)"
RUNS = {"pulses1_AB": "torque 1 first", "pulses1_BA": "torque 2 first", "loop01_circle_a": "loop, one sense", "loop01_circle_swap": "loop, other sense"}
PRODUCTS = "identified model, products only"
PERIOD = (6.0, 7.0)                                                              # the stroke period shown for all the training records


# ---------------------------------------------------------------- the data files
def refresh(folder):
    work = HERE.parent.parent; package = Path(os.environ.get("PACKAGE", work)); folder = Path(folder).expanduser()
    stored = Path(os.environ.get("DATA", work / "data")) / "swimmer/fixtures/investigations/identification_examples_2026-11-13/data/export_swimmer"
    twins = folder / "one_2026-12-03/thesis/figures/ch07/src"; DATA.mkdir(parents=True, exist_ok=True)
    k = json.loads((folder / "investigations/fitting_chapter_2026-10-23/data/swimmer/meta.json").read_text())["k"]
    manifest = list(csv.DictReader(open(stored / "manifest.csv", encoding="utf8"))); name_of = {r["name"]: r for r in manifest}

    def record(name):
        """time, the two impulses per reading, x measured, x without noise"""
        c = read_table(stored / name_of[name]["file"])[1]; return np.cumsum(c["d0"]), c["d1"], c["d2"], c["y1"], c["c1"]

    def torques(t, d1, d2):                                                      # the impulse between two readings over the step; the last one is held
        h = np.diff(t); return [np.append(d[1:] / h, d[-1] / h[-1]) for d in (d1, d2)]

    def write(name, info, head, rows):
        with open(DATA / name, "w", encoding="utf8", newline="") as f:
            f.writelines(f"# {l}\n" for l in info); w = csv.writer(f, lineterminator="\n"); w.writerow(head)
            w.writerows([[v if isinstance(v, str) else f"{v:.7g}" for v in r] for r in rows])
        print(f"{DATA / name}: {len(rows)} rows, {(DATA / name).stat().st_size / 1000:.0f} KB")

    # the test record of the walkthrough, with the displacement before the noise
    info, c = read_table(package / "examples/swimmer/out/walkthrough/swimmer.csv"); name = info["title"].split()[-1]; t, *_, y, clean = record(name)
    assert np.allclose(c["time"], t, atol=1e-9) and np.allclose(c["measured: net displacement"], y, atol=1e-12)
    (DATA / "walkthrough.csv").write_bytes((package / "examples/swimmer/out/walkthrough/swimmer.csv").read_bytes())
    write("without_noise.csv", [f"record = {name}", f"stiffness = {k!r}", "net displacement (m) of the walkthrough's test record, without noise"], ["time", "x"], zip_rows(t, clean))

    # the training records: the first one whole, of the others one stroke period
    rows = []
    for i, r in enumerate([r for r in manifest if r["split"] == "train"]):
        t, d1, d2, y, clean = record(r["name"]); on = np.ones(len(t), bool) if i == 0 else (t > PERIOD[0] - 1e-9) & (t < PERIOD[1] + 1e-9)
        rows += [[r["name"], *v] for v in zip_rows(*(u[on] for u in (t, np.cumsum(d1), np.cumsum(d2), y, clean)))]
    write("training_records.csv", [f"stiffness = {k!r}", "torques summed in time (model units), net displacement (m) measured and without noise; tr1 whole, the others over one stroke period"],
          ["record", "time", "sum of torque 1", "sum of torque 2", "measured", "without noise"], rows)

    # both orders of the pulses, both senses of the loop
    c = read_table(twins / "swimmer_products.csv")[1]; e = read_table(twins / "swimmer_products_errors.csv")[1]; which = np.array(c["record"]); rows = []
    for name in RUNS:
        t, d1, d2, _, clean = record(name); on = which == name; assert np.allclose(c["t"][on], t, atol=1e-9) and np.allclose(c["x_full"][on], clean, atol=1e-12)
        rows += [[name, *v] for v in zip_rows(t, *torques(t, d1, d2), clean, c["x_fit"][on], c["x_products"][on])]
    write("order_of_torques.csv", [f"stiffness = {k!r}", "torques (model units) and net displacement (m)"], ["record", "time", "torque 1", "torque 2", "full model", "identified model", "products only"], rows)
    pick = [e["record"].index(n) for n in (info["title"].split()[-1], *RUNS)]
    write("errors.csv", ["relative error of the net displacement over the record, against the full model without noise"], ["record", "identified model", "products only"],
          [[e["record"][i], e["error_fit"][i], e["error_products"][i]] for i in pick])


def zip_rows(*c): return [list(r) for r in zip(*c)]


def stored_error(name, column):
    e = read_table(DATA / "errors.csv")[1]; return float(e[column][e["record"].index(name)])


def same(a, b, what):
    if abs(a - b) > 1e-4 * b: raise SystemExit(f"{what}: {a} from the curves, {b} stored")
    return a


def write_spec(name, spec, maker):
    (DATA / f"{name}.spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf8"); maker.build(spec, OUT / f"{name}.html", DATA)


# ---------------------------------------------------------------- the viewers
def response():
    info, c = read_table(DATA / "walkthrough.csv"); i, clean = read_table(DATA / "without_noise.csv"); k = float(i["stiffness"])
    e = same(make_history.relative_error(clean["x"], c["identified model: net displacement"]), stored_error(i["record"], "identified model"), "test record")
    write_spec("response", {"csv": "walkthrough.csv", "title": "Swimmer: net displacement on a test record", "meta": "a test record of the kind “noise”",
        "xlabel": "time (stroke periods)", "rename": {"joint 1": "torque 1", "joint 2": "torque 2"}, "load_factor": 1 / k, "output_factor": UM,
        "load_labels": {"torque 1": TORQUE, "torque 2": TORQUE}, "output_labels": {"net displacement": "net displacement (µm)"}, "period_name": "one stroke period",
        "note": f"Against the displacement without noise: {make_history.percent(e)}."}, make_history)


def records():
    info, c = read_table(DATA / "training_records.csv"); k = float(info["stiffness"]); who = np.array(c["record"]); names = list(dict.fromkeys(c["record"])); first = names[0]
    col = {n: c[n] / k if n.startswith("sum") else c[n] * UM for n in ("sum of torque 1", "sum of torque 2", "measured", "without noise")}; col["time"] = c["time"]
    of = lambda name, n: col[n][who == name]; sums = ("sum of torque 1", "sum of torque 2")
    t, y, x = of(first, "time"), of(first, "measured"), of(first, "without noise"); sigma = float(np.std(y - x)); L = lambda a: [float(f"{v:.6g}") for v in a]
    look = {"sum of torque 1": {"color": "green", "width": 1.8}, "sum of torque 2": {"color": "green+45", "width": 1.8}, "without noise": {"color": "ink", "width": 2},
            "measured, noise × 10": {"color": "red+10"}, "measured": {"color": "ink", "width": 2.4}, "the other fifteen records": {"color": "grey", "width": 1.1}}
    one = [{"row": 0, "xlabel": "time (stroke periods)", "ylabel": "torque summed in time / k (rad · T)", "xlim": [0, 10],
            "windows": [{"x0": PERIOD[0], "x1": PERIOD[1]}], "curves": [{"name": n, "x": L(t), "y": L(of(first, n))} for n in sums]},
           {"row": 1, "xlabel": "time (stroke periods)", "ylabel": "net displacement (µm)", "xlim": [0, 10], "windows": [{"x0": PERIOD[0], "x1": PERIOD[1]}],
            "bands": [{"name": "± two standard deviations, × 10", "x": L(t), "lo": L(x - 20 * sigma), "hi": L(x + 20 * sigma), "color": "red", "alpha": 0.2}],
            "curves": [{"name": "without noise", "x": L(t), "y": L(x)},
                       {"name": "measured, noise × 10", "x": L(t), "y": L(x + 10 * (y - x)), "line": False, "marker": "circle", "size": 1.8}]}]
    top, low = [], []
    for name in [*names[1:], first]:                                             # the first record last, so that it lies on top
        s = of(name, "time"); on = (s > PERIOD[0] - 1e-9) & (s < PERIOD[1] + 1e-9); s = L(s[on]); bold = name == first; tag = [f"record {names.index(name) + 1}"] * len(s)
        for n in sums: v = of(name, n)[on]; top.append({"name": n, "x": s, "y": L(v - v[0]), "names": tag, "alpha": 1 if bold else 0.3, "width": 2.2 if bold else 1.1, "legend": bold})
        low.append({"name": "measured" if bold else "the other fifteen records", "x": s, "y": L(of(name, "measured")[on] - of(name, "without noise")[on][0]), "names": tag,
                    "alpha": 1 if bold else 0.6, "legend": bold or name == names[1]})
    every = [{"row": 0, "xlabel": "time (stroke periods)", "ylabel": "torque summed in time / k (rad · T)", "xlim": list(PERIOD), "curves": top},
             {"row": 1, "xlabel": "time (stroke periods)", "ylabel": "net displacement (µm)", "xlim": list(PERIOD), "curves": low}]
    write_spec("records", {"title": "Swimmer: the training records", "meta": f"{len(names)} training records", "labels": "top", "sharex": True, "rows": [1, 1.8], "styles": look,
        "tabs": [{"name": "one record", "note": f"Standard deviation of the noise: {sigma:.2g} µm. Band and points show the noise ten times larger. Lighter: the period of the other button. k: stiffness of the joints.", "panels": one},
                 {"name": "all sixteen, one period", "note": "Every curve starts from its value at the sixth stroke period. The bold record is the one of the other button. k: stiffness of the joints.", "panels": every}]}, make_plot)


def order():
    info, c = read_table(DATA / "order_of_torques.csv"); k = float(info["stiffness"]); who = np.array(c["record"]); L = lambda a: [float(f"{v:.6g}") for v in a]
    look = {"torque 1": {"color": "green", "width": 1.8}, "torque 2": {"color": "green+45", "width": 1.8}, "full model": {"color": "ink", "width": 3.4},
            "identified model": {"color": "purple+12", "width": 1.7}, PRODUCTS: {"color": "purple+50", "width": 1.6, "dash": "dashed"}}
    tabs = []
    for tab, pair, low in (("two pulses", list(RUNS)[:2], [-145, 285]), ("loop of the torques", list(RUNS)[2:], [-320, 320])):
        panels, loads, said = [], [], []
        for j, name in enumerate(pair):
            v = {n: c[n][who == name] for n in ("time", "torque 1", "torque 2", "full model", "identified model", "products only")}; t = L(v["time"])
            a, b = (same(make_history.relative_error(v["full model"], v[m]), stored_error(name, m), f"{name}, {m}") for m in ("identified model", "products only"))
            said.append(f"{RUNS[name]}: {make_history.percent(a)} and {make_history.percent(b)}")
            ends = [{"x": t[-1], "y": UM * float(v[m][-1]), "text": f"{UM * v[m][-1]:.1f}".replace("-", "−"), "dx": 6, "dy": 4, "color": col, "align": "left", "outside": True, "name": new}
                    for m, new, col in (("full model", "full model", "ink"), ("products only", PRODUCTS, "purple+50"))]
            short = RUNS[name].replace("loop, ", "")                             # the buttons of a phone, which shows one panel at a time, the displacements first
            panels.append({"row": 1, "col": j, "short": short, "xlabel": "time (stroke periods)", "ylabel": "net displacement (µm)", "xlim": [0, t[-1]], "ylim": low, "right": 52, "texts": ends,
                           "curves": [{"name": new, "x": t, "y": L(UM * v[m])} for m, new in (("full model", "full model"), ("products only", PRODUCTS), ("identified model", "identified model"))]})
            loads.append({"row": 0, "col": j, "title": short, "short": "torques, " + short.replace("torque ", ""), "xlabel": "time (stroke periods)", "ylabel": "torque / k (rad)", "xlim": [0, t[-1]],
                          "right": 52, "curves": [{"name": n, "x": t, "y": L(v[n] / k)} for n in ("torque 1", "torque 2")]})
        tabs.append({"name": tab, "note": "k: stiffness of the joints. Relative error of the identified model and of products only. " + "; ".join(s[0].upper() + s[1:] if i == 0 else s for i, s in enumerate(said)) + ".", "panels": panels + loads})
    write_spec("order_of_torques", {"title": "Swimmer: effect of the order of the torques", "meta": "four test records", "labels": "top", "sharex": "col", "hover": "x", "rows": [1, 2], "styles": look, "tabs": tabs}, make_plot)


# ---------------------------------------------------------------- the drawing
BG, INK, INK2, INK3, GREEN, GREEN2 = "#07070b", "#e8e8ee", "#a0a0b0", "#6e6e7e", "#4fb33c", "#9bcb92"
STEEL, EDGE = "#3a3c46", "#b4b7c4"
MATH = "'STIX Two Text','Latin Modern Math','Cambria Math','Times New Roman',Times,serif"
LINK, ARM, HALF, TH1, TH2 = 1.0, 0.82, 0.085, np.radians(42), np.radians(-36)     # the thesis's sketch, in units of the middle link

def setup(narrow):
    W, H, s, cx, cy, fs = (420, 262, 146, 208, 138, 13) if narrow else (900, 470, 310, 444, 246, 17); out = []
    P = lambda p: (cx + s * p[0], cy - s * p[1]); path = lambda Q, close=False: "M" + "L".join("%.1f %.1f" % P(q) for q in Q) + ("Z" if close else "")
    line = lambda Q, colour, w, extra="": out.append(f'<path d="{path(Q)}" fill="none" stroke="{colour}" stroke-width="{w}" {extra}/>')
    words = lambda p, t, colour, anchor="middle", size=fs: out.append('<text x="%.1f" y="%.1f" fill="%s" font-size="%s" text-anchor="%s">%s</text>' % (*P(p), colour, size, anchor, t))
    sym = lambda v, i="": f'<tspan font-family="{MATH}" font-style="italic" font-size="{fs + 4}">{v}</tspan>' + (f'<tspan font-family="{MATH}" font-size="{fs - 3}" dy="4">{i}</tspan>' if i else "")
    J1, J2 = np.array([-LINK / 2, 0]), np.array([LINK / 2, 0]); A1 = J1 + ARM * np.array([-np.cos(TH1), np.sin(TH1)]); A2 = J2 + ARM * np.array([np.cos(TH2), np.sin(TH2)])
    arc = lambda c, r, a, b, n=60: [c + r * np.array([np.cos(v), np.sin(v)]) for v in np.radians(np.linspace(a, b, n))]

    def link(p, q, at_p=True, at_q=False, gap=0.075):
        d = (q - p) / np.linalg.norm(q - p); n = HALF * np.array([-d[1], d[0]]); p = p + gap * d * at_p; q = q - gap * d * at_q
        out.append(f'<path d="{path([p + n, q + n, q - n, p - n], True)}" fill="{STEEL}" stroke="{EDGE}" stroke-width="1.2" stroke-linejoin="round"/>')

    def head(tip, d, colour, size):
        d = d / np.linalg.norm(d); n = np.array([-d[1], d[0]]); size /= s; out.append(f'<path d="{path([tip, tip - size * d + 0.42 * size * n, tip - size * d - 0.42 * size * n], True)}" fill="{colour}"/>')
    for J, d in ((J1, -1), (J2, 1)): line([J, J + [0.72 * d, 0]], INK3, 1, 'stroke-dasharray="5 4"')
    link(J1, J2, True, True); link(J1, A1); link(J2, A2)
    for J in (J1, J2):
        out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="%s" stroke-width="1.6"/>' % (*P(J), 0.068 * s, BG, INK2))
        u = np.linspace(0, 1, 80); r = 0.016 + 0.046 * u; line([J + q * np.array([np.cos(v), np.sin(v)]) for q, v in zip(r, 2 * np.pi * 2.2 * u)], INK2, 1)
    line(arc(J1, 0.42, 180 - np.degrees(TH1), 180), INK2, 1.2); line(arc(J2, 0.42, np.degrees(TH2), 0), INK2, 1.2)
    m = np.radians(180 - np.degrees(TH1) / 2); words(J1 + 0.51 * np.array([np.cos(m), np.sin(m)]) - [0, 0.02], sym("θ", 1), INK)
    m = TH2 / 2; words(J2 + 0.51 * np.array([np.cos(m), np.sin(m)]) - [0, 0.02], sym("θ", 2), INK)
    for J, a, b, colour, at, t, i in ((J1, 205, 335, GREEN, (J1[0] - 0.02, -0.33 if not narrow else -0.36), "torque ", 1), (J2, 25, 155, GREEN2, (J2[0] + 0.02, 0.28), "torque ", 2)):
        g = arc(J, 0.2, a, b); line(g[:-9], colour, 2.2); head(g[-1], g[-1] - g[-9], colour, 8 if narrow else 14); words(at, t + sym("u", i), colour)
    # the displacement of the middle link, and the two sensors
    y = -0.6; line([(0, y - 0.05), (0, y + 0.05)], INK, 1.4); line([(0, y), (0.46, y)], INK, 1.4); head(np.array([0.5, y]), np.array([1, 0]), INK, 8 if narrow else 13)
    words((0.54, y - 0.02), "net displacement " + sym("x"), INK, "start") if not narrow else words((-0.05, y - 0.03), "net displacement " + sym("x"), INK, "end")
    for p, q, at, t in ((np.zeros(2), (0, -0.2), (0.04, -0.29 if narrow else -0.27), "sensor of " + sym("x")), (J1, (-0.43, 0.27), (-0.36, 0.31), "sensor of " + sym("θ", 1))):
        line([p, q], INK, 1); a, b = P(p); h = 4 if narrow else 6.5
        out.append(f'<rect x="{a - h:.1f}" y="{b - h:.1f}" width="{2 * h}" height="{2 * h}" fill="{INK}" stroke="{BG}" stroke-width="1.2"/>'); words(at, t, INK)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="-apple-system,\'Segoe UI\',Roboto,Helvetica,sans-serif">'
           f'<title>The swimmer: three links, two elastic joints, two torques and two sensors</title><rect width="{W}" height="{H}" rx="6" fill="{BG}"/>' + "".join(out) + "</svg>\n")
    f = OUT / f"setup{'_narrow' if narrow else ''}.svg"; f.write_text(svg, encoding="utf8"); print(f"{f}  {len(svg) / 1000:.0f} KB")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and (a[0] != "--refresh" or len(a) != 2): raise SystemExit(__doc__)
    if a: refresh(a[1])
    OUT.mkdir(parents=True, exist_ok=True); response(); records(); order(); setup(False); setup(True)
