#!/usr/bin/env python3
"""make_landing_svg.py two_masses.csv: the landing page's picture, from the record that examples/two_masses/walkthrough.jl writes.
  assets/landing_two_masses.svg           wide
  assets/landing_two_masses_narrow.svg    phones
Above the two loads, below the displacement of mass 2 of the three models. It prints the relative errors over the record of both
displacements: they must be the two numbers of the caption in index.html.
Run: python3 make_landing_svg.py PATH/two_masses.csv   (numpy only)"""
import pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE.parent / "assets"
if len(sys.argv) < 2: raise SystemExit(__doc__)
CSV = pathlib.Path(sys.argv[1])
BG, GRID, AXIS, INK, INK2, INK3 = "#07070b", "#1f1f2c", "#2a2a3a", "#e8e8ee", "#b8b8c4", "#8a8a9a"
PURPLE, BLUE, GREEN, GREEN2 = "#9558b2", "#4063d8", "#389826", "#86cf76"
SANS = "'Space Grotesk','Helvetica Neue',Helvetica,Arial,sans-serif"; MONO = "'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"

lines = [l for l in CSV.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
names = lines[0].split(","); data = dict(zip(names, np.array([[float(x) for x in l.split(",")] for l in lines[1:]]).T)); t = data["time"]
pick = lambda model, mass: data[f"{model}: mass {mass}"]
def error(model):
    num = sum(np.sum((pick(model, m) - pick("full model", m)) ** 2) for m in (1, 2)); return np.sqrt(num / sum(np.sum(pick("full model", m) ** 2) for m in (1, 2)))
REDUCED = "reduced model" if "reduced model: mass 2" in data else "words"          # the record's own name of the reduced model
print(f"relative error over the record, both displacements: reduced model {error(REDUCED):.4f}, load projected {error('load projected'):.2f}")


def svg(name, W, H, left, right, size, tops, legend_y, legend_x, load_labels):
    o = []; text = lambda x, y, s, a="middle", c=INK2, f=SANS, z=size, e="": o.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{a}" font-family="{f}" font-size="{z}" fill="{c}"{e}>{s}</text>')
    (a0, a1), (b0, b1) = tops; x = lambda v: left + (W - left - right) * v / t[-1]
    def axes(y0, y1, lo, hi, ticks, fmt, label, numbers):
        y = lambda v: y1 - (y1 - y0) * (v - lo) / (hi - lo)
        for v in ticks:
            o.append(f'<path d="M{left} {y(v):.1f}H{W - right}" stroke="{AXIS if v == 0 else GRID}"/>'); text(left - 9, y(v) + size * 0.34, fmt(v), "end", INK3, MONO, size - 2)
        for v in range(0, int(t[-1]) + 1, 5):
            o.append(f'<path d="M{x(v):.1f} {y0}V{y1}" stroke="{GRID}" opacity=".6"/>')
            if numbers: text(x(v), y1 + size + 6, str(v), c=INK3, f=MONO, z=size - 2)
        o.append(f'<path d="M{left} {y0}V{y1}H{W - right}" stroke="{AXIS}" stroke-width="1.2"/>')
        yc = (y0 + y1) / 2; text(size + 2, yc, label, e=f' transform="rotate(-90 {size + 2} {yc:.1f})"')
        return y
    def curve(y, v, colour, width, dash=""):
        X, Y = x(t), y(v); keep = [0]                                              # drop the points that lie on the line through their neighbours
        for i in range(1, len(t) - 1):
            j = keep[-1]; s = (X[i + 1] - X[j]); mid = np.arange(j + 1, i + 1)
            if np.max(np.abs(Y[j] + (Y[i + 1] - Y[j]) * (X[mid] - X[j]) / s - Y[mid])) > 0.08: keep.append(i)
        d = "M" + "L".join(f"{X[i]:.1f} {Y[i]:.1f}" for i in keep + [len(t) - 1])
        o.append(f'<path d="{d}" stroke="{colour}" stroke-width="{width}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    y = axes(a0, a1, -0.15, 0.75, (0, 0.5), lambda v: f"{v:g}", "loads", False)
    curve(y, data["load: change of the ground spring"], GREEN2, 2, "7 4"); curve(y, data["load: force on mass 1"], GREEN, 2.4)
    for (lx, ly, s), c in zip(load_labels, (GREEN, GREEN2)):
        o.append(f'<path d="M{lx} {ly}h26" stroke="{c}" stroke-width="2.4"' + (' stroke-dasharray="7 4"' if c == GREEN2 else "") + "/>"); text(lx + 34, ly + size * 0.34, s, "start")
    top = 1.12 * max(np.abs(pick(m, 2)).max() for m in ("full model", REDUCED, "load projected"))
    y = axes(b0, b1, -top, top, (-0.05, 0, 0.05), lambda v: f"{v:g}".replace("-", "−"), "displacement of mass 2", True)
    curve(y, pick("full model", 2), INK, 6); curve(y, pick("load projected", 2), BLUE, 2.2); curve(y, pick(REDUCED, 2), PURPLE, 2.6)
    text((left + W - right) / 2, b1 + 2 * size + 12, "time")
    for lx, (s, c, w) in zip(legend_x, (("full model", INK, 6), ("reduced model", PURPLE, 2.6), ("load projected", BLUE, 2.2))):
        o.append(f'<path d="M{lx} {legend_y}h26" stroke="{c}" stroke-width="{w}"/>'); text(lx + 34, legend_y + size * 0.34, s, "start", INK)
    (OUT / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d" fill="none" stroke-linejoin="round">'
        '<title id="t">Two masses under two loads</title><desc id="d">The two loads against time, and the displacement of mass 2 of the full model, the reduced model and the '
        f'model with the load projected.</desc><rect width="{W}" height="{H}" fill="{BG}"/>' + "\n".join(o) + "</svg>\n", encoding="utf-8")
    print(name, (OUT / name).stat().st_size // 1024, "KB")


svg("landing_two_masses.svg", 900, 470, 78, 22, 15, ((20, 120), (172, 418)), 147, (410, 552, 722), ((600, 36, "force on mass 1"), (600, 60, "change of the ground spring")))
svg("landing_two_masses_narrow.svg", 420, 500, 62, 12, 14, ((16, 122), (186, 446)), 154, (14, 136, 284), ((176, 32, "force on mass 1"), (176, 54, "change of the ground spring")))
