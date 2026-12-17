#!/usr/bin/env python3
"""make_manifold_svg.py: the Method page's picture of the manifold without and under a load, as two SVG files.
  assets/time_dependent_manifold.svg          two panels side by side
  assets/time_dependent_manifold_narrow.svg   one above the other, for phones
A schematic: surfaces, trajectories, camera and the three instants follow the formulas of the thesis's figure
(chapter 4, time_dependent_manifold.py); no simulation. Colours are the site's: surfaces purple, load green, trajectory light.
Run: python3 make_manifold_svg.py   (numpy only)"""
import pathlib
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets"
BG, INK, INK2, INK3 = "#07070b", "#e8e8ee", "#b8b8c4", "#6e6e7e"
GREEN, EDGE = "#389826", "#c79be0"
DARK_TONE, LIGHT_TONE = np.array([62, 40, 92]), np.array([178, 120, 214])          # the surface, unlit and lit
SANS = "'Space Grotesk','Helvetica Neue',Helvetica,Arial,sans-serif"
MATH = "'STIX Two Text','Latin Modern Math','Cambria Math','Times New Roman',Times,serif"

# ---------------------------------------------------------------- the formulas of the thesis's figure
R = 1.08                                               # half width of a surface
T, N, TURNS = 34.0, 3401, 4.6
t = np.linspace(0.0, T, N); dt = t[1] - t[0]
z = 0.98 * np.exp((-1.2 / T + 2j * np.pi * TURNS / T) * t)        # the masters: an inward spiral
STRENGTH, GAPS = 1.3, np.array([0.24, 0.40]) * 0.58               # strength of the moving shape; distances between the surfaces

def pulse(c, w, a): return a * np.exp(-0.5 * ((t - c) / w) ** 2)
B = pulse(6.0, 1.6, 1.0) - pulse(14.5, 1.9, 0.9) + pulse(22.5, 1.5, 0.85) - pulse(28.8, 1.3, 0.6)
B = B * (1 - np.exp(-(t / 3.0) ** 4))

def filtered(mu):
    h = np.zeros(N, complex); e = np.exp(mu * dt)
    for k in range(1, N): h[k] = e * h[k - 1] + 0.5 * dt * (e * B[k - 1] + B[k])
    return h
h1 = filtered(-0.16).real; h23 = filtered(-0.12 + 0.42j); h2, h3 = h23.real, h23.imag
h1, h2, h3 = (h / np.max(np.abs(h)) for h in (h1, h2, h3))

def W0(u, v): return 0.17 * (u * u - 0.55 * v * v) + 0.04 * u ** 3
def shape(i):
    a, b, c, s = h1[i], h2[i], h3[i], STRENGTH
    return np.array([0.03 * a, s * 0.16 * b, -s * 0.12 * c, s * (0.13 * a + 0.10 * b), s * (0.13 * a - 0.10 * b), s * 0.16 * c])
def surface(u, v, c): return W0(u, v) + c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * v * v + c[5] * u * v

def instants(n=3):
    grid = np.linspace(0.0, 0.97 * T, n); chosen = [0]; angle = lambda i: (np.angle(z[i]) / (2 * np.pi)) % 1.0
    for k, g in enumerate(grid[1:], 1):
        target = (angle(0) + k / n) % 1.0
        cand = np.arange(max(1, int((g - 0.12 * T) / dt)), min(N - 1, int((g + 0.06 * T) / dt)))
        da = np.array([min(abs(angle(i) - target), 1 - abs(angle(i) - target)) for i in cand])
        chosen.append(int(cand[int(np.argmin(da + 0.02 * np.abs(cand - g / dt) / (0.1 * T / dt)))]))
    return chosen

# ---------------------------------------------------------------- camera
AZ, EL, ZS = np.radians(-60), np.radians(30), 1.15
D = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
RIGHT = np.array([-np.sin(AZ), np.cos(AZ), 0.0]); UP = np.cross(D, RIGHT)
def project(x, y, w):
    P = np.stack(np.broadcast_arrays(x, y, ZS * np.asarray(w)), -1); return P @ RIGHT, P @ UP, P @ D

def hidden(x, y, w, sheets, span=2.8, tol=0.025):      # how many surfaces lie between each point and the eye
    out = np.zeros(len(x), int); S = np.linspace(tol, span, 310)
    for c in sheets:
        px, py, pw = x[:, None] + S * D[0], y[:, None] + S * D[1], w[:, None] + S * D[2] / ZS
        g = pw - surface(px, py, c); inside = (np.abs(px) <= R) & (np.abs(py) <= R)
        out += ((g[:, :-1] * g[:, 1:] < 0) & inside[:, :-1]).sum(1)
    return out

# ---------------------------------------------------------------- SVG
class Panel:
    """maps the camera's plane to the page: scale in px per unit, origin (ox, oy) of the camera's (0, 0)"""
    def __init__(s, scale, ox, oy): s.k, s.ox, s.oy, s.out = scale, ox, oy, []
    def xy(s, x, y, w): a, b, _ = project(x, y, w); return s.ox + s.k * a, s.oy - s.k * b
    def path(s, X, Y, close=False):                    # relative steps on a grid of 0.1 px keep the file small
        P = np.round(np.stack([X, Y], -1) * 10).astype(int); g = lambda v: f"{v / 10:g}"
        return "M" + g(P[0, 0]) + " " + g(P[0, 1]) + "l" + " ".join(g(a) + " " + g(b) for a, b in np.diff(P, axis=0)) + ("z" if close else "")

    def sheet(s, c, opacity, n=20):
        q = np.linspace(-R, R, n + 1); U, V = np.meshgrid(q, q); W = surface(U, V, c); X, Y = s.xy(U, V, W); depth = project(U, V, W)[2]
        m = (q[:-1] + q[1:]) / 2; Um, Vm = np.meshgrid(m, m); e = 1e-3
        wx = (surface(Um + e, Vm, c) - surface(Um - e, Vm, c)) / (2 * e) * ZS; wy = (surface(Um, Vm + e, c) - surface(Um, Vm - e, c)) / (2 * e) * ZS
        nrm = np.stack([-wx, -wy, np.ones_like(wx)], -1); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        light = np.array([-0.55, -0.35, 0.76]); light /= np.linalg.norm(light); lam = np.clip(nrm @ light, 0, 1)
        f = np.clip((lam - 0.45) / 0.55, 0, 1) ** 1.3
        s.out.append(f'<g opacity="{opacity}" stroke-width=".8" stroke-linejoin="round">')
        for j, i in sorted(((j, i) for j in range(n) for i in range(n)), key=lambda ji: depth[ji[0]:ji[0] + 2, ji[1]:ji[1] + 2].mean()):
            col = DARK_TONE + round(float(f[j, i]) * 40) / 40 * (LIGHT_TONE - DARK_TONE); h = "#%02x%02x%02x" % tuple(int(round(v)) for v in col)
            k = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            s.out.append(f'<path d="{s.path([X[a] for a in k], [Y[a] for a in k], True)}" fill="{h}" stroke="{h}"/>')
        s.out.append("</g>")

    def line(s, x, y, w, sheets, colour, width, fades, halo=0.0):
        X, Y = s.xy(x, y, w); nh = np.minimum(hidden(x, y, w, sheets), len(fades) - 1)
        for r in np.split(np.arange(len(x)), np.nonzero(np.diff(nh))[0] + 1):
            r = np.r_[r, min(r[-1] + 1, len(x) - 1)]; f = fades[nh[r[0]]]; d = s.path(X[r], Y[r])
            if halo and nh[r[0]] == 0: s.out.append(f'<path d="{d}" stroke="{BG}" stroke-width="{width + halo}" opacity=".55"/>')
            s.out.append(f'<path d="{d}" stroke="{colour}" stroke-width="{width}" opacity="{f}"/>')

    def lines(s, sheets, fades_in, fades_border, n=9):
        q = np.linspace(-R, R, 61)
        for c in sheets:
            for p in np.linspace(-R, R, n):
                border = abs(abs(p) - R) < 1e-9; w, f = (1.5, fades_border) if border else (0.6, fades_in)
                for u, v in ((q, 0 * q + p), (0 * q + p, q)): s.line(u, v, surface(u, v, c), sheets, EDGE, w, f)

    def text(s, x, y, body, anchor="middle", size=17, fill=INK, family=SANS):
        s.out.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{family}" font-size="{size}" fill="{fill}" stroke="none">{body}</text>')

    def math(s, x, y, letter, sub="", after="", anchor="middle", size=21, fill=INK, plate=True):
        body = f'<tspan font-style="italic">{letter}</tspan>' + (f'<tspan dy="5" font-size="{size * 0.7:.1f}">{sub}</tspan>' if sub else "") + after
        if plate: s.out.append(f'<rect x="{x - 13:.1f}" y="{y - 17:.1f}" width="27" height="26" rx="4" fill="{BG}" opacity=".72"/>')
        s.text(x, y, body, anchor, size, fill, MATH)

    def dot(s, x, y, r=5, fill=BG, edge=INK): s.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{edge}" stroke-width="2"/>')


def without_load(k, ox, oy):
    p = Panel(k, ox, oy); c0 = np.zeros(6)
    corners = np.array([(-R, -R), (R, -R), (R, R), (-R, R)]); X, Y = p.xy(corners[:, 0], corners[:, 1], np.zeros(4))
    p.out.append(f'<path d="{p.path(X, Y, True)}" fill="#1b1b27" stroke="none"/>')
    q = np.linspace(-R, R, 121)
    p.sheet(c0, 0.8)
    for u, v in ((q, 0 * q - R), (0 * q + R, q), (q, 0 * q + R), (0 * q - R, q)): p.line(u, v, 0 * q, [c0], "#8a8a9a", 1.1, (0.95, 0.4))
    p.lines([c0], (0.5, 0.15), (1, 0.45))
    s = np.linspace(0, 32, 900); w = 0.95 * np.exp((-0.08 + 1j) * s)
    p.line(w.real, w.imag, W0(w.real, w.imag), [c0], INK, 2.1, (1, 0.5), halo=3)
    a, b = p.xy(0.0, 0.0, 0.0); e, f = p.xy(0.0, 0.0, 0.95)
    p.out.append(f'<path d="M{a:.1f} {b:.1f}L{e:.1f} {f + 8:.1f}" stroke="{INK2}" stroke-width="1.5"/><path d="M{e:.1f} {f:.1f}l-4.2 11h8.4z" fill="{INK2}" stroke="none"/>')
    p.text(e + 13, f + 9, "slaves", "start", fill=INK2)
    a, b = p.xy(R, -0.55 * R, 0.0); p.text(a + 10, b + 20, "masters", "start", fill=INK2)
    return p.out


def under_load(k, ox, oy, strip):
    p = Panel(k, ox, oy); idx = instants(); off = np.r_[0.0, np.cumsum(GAPS)]; offset = np.interp(t, t[idx], off)
    sheets = [shape(i) + np.r_[o, 0, 0, 0, 0, 0] for i, o in zip(idx, off)]
    lift = np.array([surface(z[i].real, z[i].imag, shape(i)) for i in range(N)]) + offset
    for c in sheets: p.sheet(c, 0.5)
    p.lines(sheets, (0.42, 0.2, 0.12, 0.08), (1, 0.55, 0.38, 0.28))
    n = np.arange(0, idx[-1] + 1, 4)
    p.line(z[n].real, z[n].imag, lift[n], sheets, INK, 2.1, (1.0, 0.72, 0.58, 0.48, 0.4), halo=3)
    cx, cy = p.xy(0.0, 0.0, lift[idx[-1]]); placed = []
    for m, i in enumerate(idx):
        a, b = p.xy(z[i].real, z[i].imag, lift[i]); d = np.array([a - cx, b - cy]); d /= np.linalg.norm(d)
        for rot in (0.0, 0.9, -0.9, 1.8, -1.8, np.pi):           # a label turns round its marker until it is free
            c_, s_ = np.cos(rot), np.sin(rot); pos = np.array([a + 24 * (c_ * d[0] - s_ * d[1]), b + 22 * (s_ * d[0] + c_ * d[1])])
            if all(np.hypot(*(pos - o)) > 34 for o in placed): break
        placed.append(pos); p.math(pos[0], pos[1] + 6, "t", str(m)); p.dot(a, b)
    # the load's driver B(t) below, with the three instants
    x0, x1, y0, h = strip; X = x0 + (x1 - x0) * t / T; Y = y0 - h * B; base = y0 + 1.15 * h
    p.out.append(f'<path d="M{x0} {y0}H{x1}" stroke="{INK3}" stroke-width=".8" opacity=".7"/>')
    for i in idx: p.out.append(f'<path d="M{X[i]:.1f} {Y[i]:.1f}V{base:.1f}" stroke="{INK3}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    p.out.append(f'<path d="{p.path(X[::17], Y[::17])}" stroke="{GREEN}" stroke-width="2.4" stroke-linejoin="round"/>')
    p.out.append(f'<path d="M{x0 - 4} {base:.1f}H{x1 + 8}" stroke="{INK2}" stroke-width="1.2"/><path d="M{x1 + 18} {base:.1f}l-11 -4.2v8.4z" fill="{INK2}" stroke="none"/>')
    for m, i in enumerate(idx):
        p.dot(X[i], Y[i], 4.6, edge=GREEN)
        if B[i] < -0.1: p.math(X[i] - 14, Y[i] + 2, "t", str(m), anchor="end", plate=False)
        else: p.math(X[i], min(Y[np.abs(t - t[i]) < 1.0].min(), y0) - 13, "t", str(m), plate=False)
    p.math(x0 - 14, y0 + 6, "B", after='(<tspan font-style="italic">t</tspan>)', anchor="end", fill=GREEN, plate=False)
    return p.out


def write(name, w, h, parts):
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d" fill="none" stroke-linecap="round">'
            '<title id="t">The manifold without and under a load</title><desc id="d">Without a load, a curved surface over the plane of the masters with a decaying '
            'trajectory on it. Under a load, the surface at three instants, the trajectory that moves with it, and the driver B(t) of the load with the same instants.</desc>'
            f'<rect width="{w}" height="{h}" fill="{BG}"/>')
    f = OUT / name; f.write_text(head + "\n".join(x for p in parts for x in p) + "</svg>\n", encoding="utf-8"); print(f.name, f.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    write("time_dependent_manifold.svg", 960, 350, [without_load(127, 208, 190), under_load(127, 716, 170, (592, 900, 312, 24))])
    write("time_dependent_manifold_narrow.svg", 420, 610, [without_load(127, 204, 148), under_load(127, 206, 414, (84, 386, 572, 24))])
