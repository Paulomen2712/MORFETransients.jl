#!/usr/bin/env python3
"""make_thumb_specs.py [page ...]: the specs of the pictures on the tutorials' cards, then the pictures themselves (make_thumb.py).
  tools/specs/<page>/thumb.json  ->  tutorials/assets/<page>/thumb.svg
Every curve is read from the record that the page's walkthrough writes (examples/<example>/out/walkthrough/*.csv), every mesh from the
examples' stored data; the chain's curves from the table of the thesis's figure. Nothing is typed by hand but the layout.
The folders come from the environment: PACKAGE (the package with its walkthrough outputs), DATA (the examples' stored data),
THESIS_FIGURES (the thesis's folder figures/). Needs numpy."""
import csv, json, os, pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import make_thumb, make_manifold_svg as manifold

HERE = pathlib.Path(__file__).resolve().parent; SITE = HERE.parent
try: PACKAGE, DATA, THESIS = (pathlib.Path(os.environ[k]) for k in ("PACKAGE", "DATA", "THESIS_FIGURES"))
except KeyError as e: raise SystemExit(f"set the environment variable {e} (see the top of this file)")


# ---------------------------------------------------------------- reading
def record(example, name):
    """a walkthrough's record: (time, {column: values}); the reduced model's columns are renamed if the record calls them otherwise"""
    f = PACKAGE / "examples" / example / "out/walkthrough" / name
    rows = list(csv.reader(l for l in open(f, encoding="utf-8") if not l.startswith("#"))); D = np.array([[float(v) for v in r] for r in rows[1:]])
    names = [n.replace("words: ", "reduced model: ").replace("fitted model: ", "identified model: ") for n in rows[0]]
    return D[:, 0], dict(zip(names, D.T))

def part(t, v, lo, hi): k = (t >= lo) & (t <= hi); return t[k], v[k]
def points(x, y): return [[float(f"{a:.5g}"), float(f"{b:.4g}")] for a, b in zip(x, y)]
def window(*values, pad=0.08): lo, hi = min(v.min() for v in values), max(v.max() for v in values); d = pad * (hi - lo); return [float(lo - d), float(hi + d)]
def line(x, y, colour, width, frame="a", **more): return dict(kind="line", points=points(x, y), colour=colour, width=width, frame=frame, **more)

# ---------------------------------------------------------------- meshes: outer faces, seen by a parallel projection
def view(elev, azim):
    e, a = np.radians([elev, azim]); d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); r = np.array([-np.sin(a), np.cos(a), 0]); return r, np.cross(d, r), d

def outer_faces(cells, faces_of):
    seen = {}
    for c in cells:
        for f in faces_of:
            if max(f) < len(c): ids = [c[i] for i in f]; seen.setdefault(frozenset(ids), []).append((ids, c))
    return [v[0] for v in seen.values() if len(v) == 1]

def mesh(X, faces, see, place, base, levels=14, light=(-0.3, 0.25, 0.9)):
    """the faces turned towards the eye, the far ones first: polygons on the page and their shades. base: one colour or face -> colour"""
    r, u, d = view(*see); L = np.array(light) / np.linalg.norm(light); L = L[0] * r + L[1] * u + L[2] * d; out = []
    for ids, cell in faces:
        P = X[ids]; n = np.cross(P[1] - P[0], P[2] - P[0])
        if len(P) > 3: n = n + np.cross(P[2] - P[0], P[3] - P[0])
        n /= np.linalg.norm(n)
        if n @ (P.mean(0) - X[cell].mean(0)) < 0: n = -n
        if n @ d <= 0: continue
        c = np.array([int((base(ids, n) if callable(base) else base)[i:i + 2], 16) for i in (1, 3, 5)]); s = 0.5 + 0.62 * round(max(n @ L, 0) * levels) / levels
        out.append((P.mean(0) @ d, [[round(v, 1) for v in place(q @ r, q @ u)] for q in P], "#%02x%02x%02x" % tuple(int(v) for v in np.clip(c * s, 0, 255))))
    out.sort(key=lambda q: q[0]); return [q[1] for q in out], [q[2] for q in out]

HEX = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
PRISM = ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))
STEEL, STEEL_EDGE, PURPLE, PURPLE_EDGE = "#6a6d79", "#9a9daa", "#9558b2", "#c096d4"


# ---------------------------------------------------------------- one function per card
def two_masses():
    t, c = record("two_masses", "two_masses.csv"); r = "mass 2"; F, M, P = (c[f"{m}: {r}"] for m in ("full model", "reduced model", "load projected"))
    return dict(title="Two masses under two loads", desc="Displacement of the second mass: the reduced model lies on the full model, the model with the load projected does not.",
        frames=dict(a=dict(x=[0, float(t[-1])], y=window(F, P), box=[24, 52, 384, 208], axes=True)),
        items=[line(t, F, "ink", 6.5), line(t, P, "blue", 2.4), line(t, M, "purple", 3)])

def car():
    t, c = record("car", "car.csv"); lo, hi = 30.0, 32.0; g = lambda n: part(t, c[n], lo, hi); x, road = g("load: road under the wheel")
    F, M = g("full model: wheel")[1], g("reduced model: wheel")[1]; y0, y1 = window(road, pad=0.02); low = y0 - 0.35 * (y1 - y0)
    return dict(title="A wheel on a rough road", desc="Below, the road under the wheel. Above, the displacement of the wheel: the reduced model lies on the full model.",
        frames=dict(a=dict(x=[lo, hi], y=window(F), box=[0, 46, 400, 148]), b=dict(x=[lo, hi], y=[low, y1], box=[0, 160, 400, 225])),
        items=[dict(kind="area", points=[[lo, low]] + points(x, road) + [[float(x[-1]), low]], colour="green", opacity=0.22, frame="b"), line(x, road, "green", 2, "b"),
               line(x, F, "ink", 6.5), line(x, M, "purple", 3)])

def tower():
    f = DATA / "tower/fixtures/investigations/night_2026-11-22/runs/b1_mesh/mesh/fsturm_3x3_nz25_ball_R2.5_b1.msh"; L = f.read_text().split("\n"); X, cells = {}, []
    k = L.index("$Nodes") + 1; blocks = int(L[k].split()[0]); k += 1
    for _ in range(blocks):
        n = int(L[k].split()[3]); tags = [int(v) for v in L[k + 1:k + 1 + n]]
        for a, s in zip(tags, L[k + 1 + n:k + 1 + 2 * n]): X[a] = [float(v) for v in s.split()[:3]]
        k += 1 + 2 * n
    k = L.index("$Elements") + 1; blocks = int(L[k].split()[0]); k += 1
    for _ in range(blocks):
        _, _, kind, n = map(int, L[k].split())
        if kind == 5: cells += [[int(v) for v in s.split()[1:9]] for s in L[k + 1:k + 1 + n]]
        k += 1 + n
    N = np.array([X.get(i, [0, 0, 0]) for i in range(max(X) + 1)]); faces = outer_faces(cells, HEX); H = N[:, 2].max()
    rows = list(csv.reader(l for l in open(THESIS / "ch06/src/tower_mesh_shapes_readouts.csv") if l[0] != "#"))[1:]; name = rows[0][0]
    z, p = np.array([[float(r[1]), float(r[2])] for r in rows if r[0] == name]).T; w = np.interp(N[:, 2], z, p); s = np.interp(N[:, 2], z, np.gradient(p, z)); amp = 34.0
    B = N + np.stack([amp * w, 0 * w, -amp * s * N[:, 0]], -1)                              # the first bending shape, enlarged
    scale = 168 / H; put = lambda a, b: (74 + scale * a, 214 - scale * b); see = (10, -62); steel = mesh(N, faces, see, put, STEEL); bent = mesh(B, faces, see, put, PURPLE)
    t, c = record("tower", "tower.csv"); n = next(k.split(": ", 1)[1] for k in c if k.startswith("full model: ") and "drift" in k); F, M = c[f"full model: {n}"], c[f"reduced model: {n}"]
    g = [k for k in c if k.startswith("load: ")][0]
    return dict(title="Television tower under an earthquake", desc="The mesh of the tower at rest and bent in its first shape, enlarged; beside it the ground motion and the drift of the tip, reduced model on full model.",
        frames=dict(b=dict(x=[0, float(t[-1])], y=window(c[g]), box=[160, 46, 388, 88]), a=dict(x=[0, float(t[-1])], y=window(F), box=[160, 98, 388, 212])),
        items=[dict(kind="mesh", polygons=steel[0], fill=steel[1], edge=STEEL_EDGE, width=0.3, opacity=0.55), dict(kind="mesh", polygons=bent[0], fill=bent[1], edge=PURPLE_EDGE, width=0.35),
               line(t, c[g], "green", 1.4, "b"), line(t, F, "ink", 4.5), line(t, M, "purple", 2)])

def arch():
    d = DATA / "arch/fixtures/investigations/mesh_chart_port_2026-11-13/data/arch"; rd = lambda n, k: np.fromfile(d / f"{n}.bin", dtype=k); n = int(rd("n", "<i8")[0])
    K = np.zeros((n, n)); np.add.at(K, (rd("K_i", "<i8") - 1, rd("K_j", "<i8") - 1), rd("K_v", "<f8")); u = np.linalg.solve(K, rd("b", "<f8")); del K      # 200 MB, seconds
    nx, ny, nz = 81, 7, 3; I, J, K = np.meshgrid(range(nx), range(ny), range(nz), indexing="ij"); node = lambda i, j, k: i + nx * (j + ny * k)      # the grid of examples/arch/model.jl
    x, y, zz = I / 80 * 1000.0, J / 6 * 10.0 - 5.0, K / 2 * 24.0; s = 30 * np.pi / 1000 * np.cos(np.pi * x / 1000); g = np.sqrt(1 + s * s)
    X = np.zeros((nx * ny * nz, 3)); X[node(I, J, K).ravel()] = np.stack([x - y * s / g, 30 * np.sin(np.pi * x / 1000) + y / g, zz], -1).reshape(-1, 3)
    free = np.array([i % nx not in (0, nx - 1) for i in range(len(X))]); U = np.zeros_like(X); U[free] = u.reshape(-1, 3); crown = np.argmax(np.abs(U[:, 1]))
    U *= -26 / U[crown, 1]                                                                  # the static answer to the arch's load, enlarged
    cells = [[node(i + a, j + b, k + e) for a, b, e in ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2))] for i in range(0, 80, 2) for j in range(0, 6, 2) for k in (0,)]
    faces = outer_faces(cells, HEX); up = np.array([1, 2.6, 1.0])                          # heights 2.6 times enlarged, so that the shallow arch is seen
    turn = lambda A: np.stack([-A[:, 2], A[:, 0], A[:, 1]], -1)                             # span to the right, height up
    put = lambda a, b: (22 + 0.356 * a, 186 - 0.9 * b); see = (24, 0)
    rest = mesh(turn(X * up), faces, see, put, STEEL); bent = mesh(turn((X + U) * up), faces, see, put, PURPLE)
    top = min(q[1] for p in rest[0] for q in p); mid = 22 + 0.356 * 500
    return dict(title="Shallow arch", desc="The mesh of the arch at rest, and pressed down by its load at the crown, deformation and heights enlarged.",
        items=[dict(kind="mesh", polygons=rest[0], fill=rest[1], edge=STEEL_EDGE, width=0.35, opacity=0.6), dict(kind="mesh", polygons=bent[0], fill=bent[1], edge=PURPLE_EDGE, width=0.45),
               dict(kind="arrow", **{"from": [mid, top - 50], "to": [mid, top - 5]}, colour="green", width=3.4)])

def blade():
    L = (PACKAGE / "examples/blade/setup/blade/blade_2.mphtxt").read_text().splitlines(); at = lambda s, k=0: next(i for i in range(k, len(L)) if s in L[i])
    nv = int(L[at("# number of mesh vertices")].split()[0]); i = at("# Mesh vertex coordinates"); X = np.array([[float(v) for v in l.split()] for l in L[i + 1:i + 1 + nv]])
    def elements(name):
        k = at(name + " # type name"); n = int(L[k + 4].split()[0]); a, b = at("# Elements", k), at("# Geometric entity indices", k)
        return [[int(v) for v in l.split()] for l in L[a + 1:a + 1 + n]], [int(l.split()[0]) for l in L[b + 1:b + 1 + n]]
    P, _ = elements("prism2"); Q, entity = elements("quad2"); root = {i for q, e in zip(Q, entity) if e == 4 for i in q}      # entity 4: the clamped root
    push = np.array([-0.9942, -0.097, 0.0454]); push /= np.linalg.norm(push)                                                 # the direction of the pressure
    faces = outer_faces([p[:6] for p in P], PRISM); see = (20, -27); r, u, _ = view(*see)
    XY = X[sorted({i for f, _ in faces for i in f})]; a0, a1 = (XY @ r).min(), (XY @ r).max(); b0, b1 = (XY @ u).min(), (XY @ u).max(); s = min(344 / (a1 - a0), 150 / (b1 - b0))
    put = lambda a, b: (200 + s * (a - (a0 + a1) / 2), 134 - s * (b - (b0 + b1) / 2))
    M = mesh(X, faces, see, put, STEEL); R = X[sorted(root)]; ends = [put(v @ r, v @ u) for v in (R[np.argmax(R @ u)], R[np.argmin(R @ u)])]
    (p0, q0), (p1, q1) = ends; n = np.hypot(p1 - p0, q1 - q0); p0, q0, p1, q1 = p0 - 9 * (p1 - p0) / n, q0 - 9 * (q1 - q0) / n, p1 + 9 * (p1 - p0) / n, q1 + 9 * (q1 - q0) / n
    items = [dict(kind="mesh", polygons=[[[round(float(v), 1) for v in w] for w in ((p0 - 9, q0), (p0, q0), (p1, q1), (p1 - 9, q1))]], fill=PURPLE, edge=PURPLE_EDGE, width=0.8)]      # the clamp behind the root
    items += [dict(kind="mesh", polygons=M[0], fill=M[1], edge=STEEL_EDGE, width=0.35)]
    loaded = np.array([X[f].mean(0) for f, c in faces if sum(i in root for i in f) < 2 and abs(np.cross(X[f[1]] - X[f[0]], X[f[2]] - X[f[0]]) @ push) > 0.5 * np.linalg.norm(np.cross(X[f[1]] - X[f[0]], X[f[2]] - X[f[0]]))])
    span = np.ptp(XY[:, 1]); start = XY[:, 1].min(); zm = np.median(XY[:, 2])
    for q in (0.14, 0.34, 0.54, 0.74, 0.92):
        p = loaded[np.argmin(np.abs(loaded[:, 1] - start - q * span) + 0.5 * np.abs(loaded[:, 2] - zm))]; a, b = (put(v @ r, v @ u) for v in (p - 0.15 * span * push, p))
        items.append(dict(kind="arrow", **{"from": [round(v, 1) for v in a], "to": [round(v, 1) for v in b]}, colour="green", width=2.4))
    return dict(title="Turbine blade under a pressure", desc="The mesh of the twisted blade; its clamped root is purple and the arrows show the direction of the pressure.", items=items)

def swimmer():
    files = sorted((PACKAGE / "examples/swimmer/out/walkthrough").glob("*.csv")); t, c = record("swimmer", files[0].name); n = next(k.split(": ", 1)[1] for k in c if k.startswith("measured: "))
    F, M = c[f"measured: {n}"], c[f"identified model: {n}"]; items = []
    def link(p, q, half, o):
        v = q - p; v = v / np.linalg.norm(v); m = np.array([-v[1], v[0]]) * half; a = np.arctan2(v[1], v[0]); cap = lambda c, b: [c + half * np.array([np.cos(b + e), np.sin(b + e)]) for e in np.linspace(-np.pi / 2, np.pi / 2, 9)]
        return [[round(float(x), 1) for x in w] for w in cap(q, a) + cap(p, a + np.pi)]
    mid, l0, l1 = np.array([228.0, 94.0]), 104.0, 85.0                                       # the geometry of the thesis's sketch: arms 0.82 of the middle link
    j1, j2 = mid - [l0 / 2, 0], mid + [l0 / 2, 0]
    for th1, th2, o in ((8, -42, 0.16), (27, -12, 0.3), (42, -36, 1)):                       # two earlier positions, faint, and the drawn one
        a, b = np.radians([th1, th2]); e1, e2 = j1 + l1 * np.array([-np.cos(a), -np.sin(a)]), j2 + l1 * np.array([np.cos(b), -np.sin(b)])
        items.append(dict(kind="mesh", polygons=[link(p, q, 8.5, o) for p, q in ((e1, j1), (j2, e2), (j1, j2))], fill=STEEL, edge=STEEL_EDGE, width=1, opacity=o))
    for j, a0, a1 in ((j1, 215, 325), (j2, 35, 145)):
        g = np.radians(np.linspace(a0, a1, 24)); arc = [[float(j[0] + 25 * np.cos(v)), float(j[1] - 25 * np.sin(v))] for v in g]
        items += [dict(kind="line", points=arc[:-3], colour="green", width=3), dict(kind="arrow", **{"from": arc[-5], "to": arc[-1]}, colour="green", width=3)]
    items.append(dict(kind="dots", points=[list(map(float, j1)), list(map(float, j2))], colour="bg", radius=5, edge="ink", width=2))
    return dict(title="Three-link swimmer", desc="Three links with a torque at each joint; below, the net displacement, identified model on measured.",
        frames=dict(a=dict(x=[float(t[0]), float(t[-1])], y=window(F), box=[0, 158, 400, 214])), items=items + [line(t, F, "ink", 5), line(t, M, "purple", 2.2)])

def identified(example, pattern, title, desc, colours_of_loads, sensors, span=None):
    f = next(iter(sorted((PACKAGE / "examples" / example / "out/walkthrough").glob(pattern)))); t, c = record(example, f.name); ref = "measured" if any(k.startswith("measured") for k in c) else "full model"
    names = [k.split(": ", 1)[1] for k in c if k.startswith(ref + ": ")][:sensors]; loads = [c[k] for k in c if k.startswith("load: ") and np.any(c[k])]; lo, hi = span or (float(t[0]), float(t[-1])); items = []; frames = {}
    cut = lambda v: part(t, v, lo, hi); rows = len(names); top, bottom, h = 88, 216, 0
    frames["load"] = dict(x=[lo, hi], y=window(*loads), box=[16, 44, 388, 80])
    for v, k in zip(loads, colours_of_loads): items.append(line(*cut(v), k, 1.8, "load"))
    h = (bottom - top) / rows
    for i, n in enumerate(names):
        F, M = cut(c[f"{ref}: {n}"]), cut(c[f"identified model: {n}"]); frames[f"s{i}"] = dict(x=[lo, hi], y=window(F[1], pad=0.04), box=[16, round(top + i * h + 4), 388, round(top + (i + 1) * h - 2)])
        items += [line(*F, "ink", 4.2 if rows < 3 else 3.4, f"s{i}"), line(*M, "purple", 1.8 if rows < 3 else 1.5, f"s{i}")]
    return dict(title=title, desc=desc, frames=frames, items=items)

def hammer_beam(): return identified("hammer_beam", "*.csv", "Hammer hits on a beam", "The hammer's force, and the velocity at two sensors of the beam: identified model on measured.", ["green", "leaf"], 2, (0.0, 42.0))
def tower_identification(): return identified("tower", "*identification*.csv", "The tower identified from records", "A ground motion, and the drift of the tower's tip: identified model on measured.", ["green"], 1)

def chain_moments():
    rows = list(csv.reader(l for l in open(THESIS / "appD/src/chain_moments.csv") if l[0] != "#")); c = dict(zip(rows[0], np.array([[float(v) for v in r] for r in rows[1:]]).T)); t = c["t_over_Tm"]
    v, e, m = c["mean_shift_mc_e3"], c["two_se_mean_e3"], c["mean_shift_cf_e3"]; items = []; y = 60; xs = [40 + 64 * i for i in range(6)]
    def spring(a, b, across, n=8, w=5):                                                       # zigzag from a to b, along x, or downwards at x = across[1]
        z = [[a, 0], [a + 4, 0]] + [[a + 4 + (b - a - 8) * (i + 0.5) / n, w if i % 2 else -w] for i in range(n)] + [[b - 4, 0], [b, 0]]
        return [[q[0], across[1] + q[1]] for q in z] if across[0] == "x" else [[across[1] + q[1], q[0]] for q in z]
    for p, q in zip(xs, xs[1:]): items.append(dict(kind="line", points=spring(p + 12, q - 12, ("x", y)), colour="grey", width=1.7))
    for i, x in enumerate(xs):                                                                # every mass has a ground spring; the white noise changes the first
        items += [dict(kind="line", points=spring(y + 12, y + 40, ("y", x), 6, 5), colour="green" if i == 0 else "grey", width=3 if i == 0 else 1.7),
                  dict(kind="line", points=[[x - 14, y + 40], [x + 14, y + 40]], colour="grey", width=2)]
    items.append(dict(kind="mesh", polygons=[[[x - 12, y - 12], [x + 12, y - 12], [x + 12, y + 12], [x - 12, y + 12]] for x in xs], fill=STEEL, edge=STEEL_EDGE, width=1.2))
    band = points(t, v + e) + points(t, v - e)[::-1]
    return dict(title="Mean and variance of a chain of six masses", desc="Six masses between springs, the ground spring of the first changed by white noise; below, the shift of the last mass's mean against time: the model's curve inside the band of sampled paths.",
        frames=dict(a=dict(x=[0, float(t[-1])], y=window(v + e, v - e, pad=0.02), box=[16, 116, 388, 214])),
        items=items + [dict(kind="area", points=band, colour="ink", opacity=0.38, frame="a"), line(t, m, "purple", 3)])

def installation():
    p = manifold.Panel(132, 200, 128); p.sheet(np.zeros(6), 0.85, 13); p.lines([np.zeros(6)], (0.4, 0.12), (1, 0.4), 7)
    s = np.linspace(0, 32, 500); w = 0.95 * np.exp((-0.08 + 1j) * s); p.line(w.real, w.imag, manifold.W0(w.real, w.imag), [np.zeros(6)], manifold.INK, 2.4, (1, 0.5), halo=3)
    return p.out                                                                            # the surface of the Method page


HEADER = make_thumb.draw(dict(title="{t}", desc="{d}", items=[])).replace("</svg>\n", "")
if __name__ == "__main__":
    pages = sys.argv[1:] or ["installation", "two_masses", "car", "tower", "hammer_beam", "arch", "blade", "swimmer", "tower_identification", "chain_moments"]
    for page in pages:
        out = SITE / "tutorials/assets" / page / "thumb.svg"; out.parent.mkdir(parents=True, exist_ok=True)
        try: spec = globals()[page]()
        except (FileNotFoundError, StopIteration, IndexError) as e: print(page, "skipped, no record yet:", e); continue
        if page == "installation":
            s = HEADER.replace("{t}", "The manifold of a reduced model").replace("{d}", "A curved surface with a decaying trajectory on it.") + "\n".join(spec) + "</svg>\n"
        else:
            j = HERE / "specs" / page / "thumb.json"; j.parent.mkdir(parents=True, exist_ok=True); j.write_text(json.dumps(spec, separators=(",", ":")), encoding="utf-8"); s = make_thumb.draw(spec)
        out.write_text(s, encoding="utf-8"); print(f"{page}: {len(s) / 1024:.1f} KB" + ("  OVER 40 KB" if len(s) > 40960 else ""))
