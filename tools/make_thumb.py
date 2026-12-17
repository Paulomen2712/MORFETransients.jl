#!/usr/bin/env python3
"""make_thumb.py SPEC.json OUT.svg: the dark picture on a tutorial's card, 400 x 225 and without text, in the style of MORFE.jl's cards.
The spec:
  {"title": "...", "desc": "...",                      for screen readers
   "frames": {"a": {"x": [lo, hi], "y": [lo, hi], "box": [left, top, right, bottom], "axes": true}},   data window -> page
   "items": [ drawn in this order
     {"kind": "line",  "points": [[x, y], ...], "colour": "purple", "width": 2, "dash": "6 4", "opacity": 1, "frame": "a"},
     {"kind": "area",  "points": [...], "colour": "grey", "opacity": 0.3, "frame": "a"},                a filled outline
     {"kind": "mesh",  "polygons": [[[x, y], ...], ...], "fill": ["#rrggbb", ...] or one colour, "edge": "#...", "width": 0.4},
     {"kind": "dots",  "points": [...], "colour": "ink", "radius": 4, "edge": "bg"},
     {"kind": "arrow", "from": [x, y], "to": [x, y], "colour": "green", "width": 2}]}
Without "frame" the points are on the page. Colours: the names below, or #rrggbb. Long lines are thinned to the lowest and the
highest value in each pixel. Standard library only."""
import json, math, pathlib, sys

W, H = 400, 225
COLOURS = dict(bg="#07070b", grid="#14141d", axis="#4a4a58", ink="#e8e8ee", grey="#8a8a96", steel="#565963", purple="#9558b2", lilac="#c096d4",
               blue="#4063d8", sky="#89a6ff", green="#389826", leaf="#7cc46c", red="#cb3c33", orange="#d9903d")
colour = lambda c: COLOURS.get(c, c)
num = lambda v: f"{round(v, 1):g}"


def path(points, close=False):                          # relative steps on a grid of 0.1 px keep the file small
    P = [(round(x * 10), round(y * 10)) for x, y in points]; g = lambda v: f"{v / 10:g}"
    s = f"M{g(P[0][0])} {g(P[0][1])}"
    if len(P) > 1: s += "l" + " ".join(f"{g(b[0] - a[0])} {g(b[1] - a[1])}" for a, b in zip(P, P[1:]) if a != b or len(P) == 2)
    return s + ("z" if close else "")


def thin(points, step=0.8):                             # lowest and highest value of every column of pixels, in their order
    if len(points) < 600 or any(b[0] < a[0] for a, b in zip(points, points[1:])): return points
    out, column, key = [], [], None
    def flush():
        if column:
            lo = min(range(len(column)), key=lambda i: column[i][1]); hi = max(range(len(column)), key=lambda i: column[i][1])
            out.extend(column[i] for i in sorted({0, lo, hi}))
    for p in points:
        k = int(p[0] / step)
        if k != key: flush(); column, key = [], k
        column.append(p)
    flush(); return out + [points[-1]]


def draw(spec):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMid slice" role="img" aria-labelledby="title desc" '
         f'fill="none" stroke-linejoin="round" stroke-linecap="round"><title id="title">{spec["title"]}</title><desc id="desc">{spec["desc"]}</desc>',
         f'<rect width="{W}" height="{H}" fill="{COLOURS["bg"]}"/>',
         f'<path stroke="{COLOURS["grid"]}" stroke-width="1" d="' + "".join(f"M{x} 0V{H}" for x in range(20, W, 30)) + "".join(f"M0 {y}H{W}" for y in range(22, H, 30)) + '"/>']
    frames = spec.get("frames", {})
    for f in frames.values():
        if f.get("axes"):
            l, t, r, b = f["box"]; o.append(f'<path d="M{l} {t}V{b}H{r}" stroke="{COLOURS["axis"]}" stroke-width="1.2"/>')
    def place(points, name):
        if not name: return points
        f = frames[name]; (x0, x1), (y0, y1), (l, t, r, b) = f["x"], f["y"], f["box"]
        return [(l + (r - l) * (x - x0) / (x1 - x0), b - (b - t) * (y - y0) / (y1 - y0)) for x, y in points if x0 <= x <= x1]
    for q in spec["items"]:
        kind, alpha = q["kind"], f' opacity="{q["opacity"]}"' if q.get("opacity", 1) != 1 else ""
        if kind == "line":
            dash = f' stroke-dasharray="{q["dash"]}"' if q.get("dash") else ""
            o.append(f'<path d="{path(thin(place(q["points"], q.get("frame"))))}" stroke="{colour(q["colour"])}" stroke-width="{q.get("width", 2)}"{dash}{alpha}/>')
        elif kind == "area":
            o.append(f'<path d="{path(place(q["points"], q.get("frame")), True)}" fill="{colour(q["colour"])}"{alpha}/>')
        elif kind == "mesh":
            fills = q["fill"] if isinstance(q["fill"], list) else [q["fill"]] * len(q["polygons"]); last, d = None, ""
            o.append(f'<g stroke="{colour(q.get("edge", "none"))}" stroke-width="{q.get("width", 0.4)}"{alpha}>')
            for p, f in zip(q["polygons"], fills):       # neighbours in the drawing order with one colour share a path
                if f != last:
                    if d: o.append(f'<path fill="{colour(last)}" d="{d}"/>')
                    last, d = f, ""
                d += path(p, True)
            o.append(f'<path fill="{colour(last)}" d="{d}"/></g>')
        elif kind == "dots":
            edge = f' stroke="{colour(q["edge"])}" stroke-width="{q.get("width", 1.5)}"' if q.get("edge") else ""
            o.append(f'<g fill="{colour(q["colour"])}"{edge}{alpha}>' + "".join(f'<circle cx="{num(x)}" cy="{num(y)}" r="{q.get("radius", 4)}"/>' for x, y in place(q["points"], q.get("frame"))) + "</g>")
        elif kind == "arrow":
            (x0, y0), (x1, y1) = place([q["from"], q["to"]], q.get("frame")); c, w = colour(q["colour"]), q.get("width", 2); n = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / n, (y1 - y0) / n
            a = q.get("head", 3.2 * w + 2); bx, by = x1 - a * ux, y1 - a * uy; h = 0.42 * a
            o.append(f'<path d="M{num(x0)} {num(y0)}L{num(bx)} {num(by)}" stroke="{c}" stroke-width="{w}"{alpha}/><path d="{path([(x1, y1), (bx - h * uy, by + h * ux), (bx + h * uy, by - h * ux)], True)}" fill="{c}"{alpha}/>')
        else: raise SystemExit(f"unknown kind {kind}")
    return "\n".join(o) + "</svg>\n"


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[2]); out.parent.mkdir(parents=True, exist_ok=True)
    s = draw(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))); out.write_text(s, encoding="utf-8")
    print(out, f"{len(s) / 1024:.1f} KB" + ("  OVER 40 KB" if len(s) > 40960 else ""))
