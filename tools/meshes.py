#!/usr/bin/env python3
"""meshes.py [NAME...]: the meshes one can turn, with their modes: tower, arch, blade, hammer_beam; and the runs played on them: tower_play,
hammer_beam_play. From specs/<page>/modes_mesh.json (export_mesh_*.jl) and the runs beside it."""
import json, sys
from pathlib import Path
import numpy as np
from explorers import columns
from figures_tower import IN_G, MEGANEWTONS, METRES, SECONDS, SIZE
from make_mesh import motion, render

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "tutorials/assets"
load = lambda name: json.loads((HERE / f"specs/{name}/modes_mesh.json").read_text(encoding="utf8"))
INK, PURPLE, BLUE, GREEN = "#e8e8ee", "#a56bc6", "#4063d8", "#52c13d"


def full_size(m):
    """the tower at full size: lengths times SIZE (in metres), frequencies divided by it"""
    scale = lambda p: [v * METRES for v in p]
    return {**m, "nodes": [scale(p) for p in m["nodes"]], "modes": [{**q, "frequency": q["frequency"] / SIZE} for q in m["modes"]],
            "loads": [{**q, "at": scale(q["at"])} for q in m["loads"]], "sensors": [{**q, "at": scale(q["at"])} for q in m["sensors"]]}


TOWER = dict(up=2, long=2, fill=.74, shift=[0, -.02], swing=.11)


def tower():
    render(full_size(load("tower")), ASSETS / "tower/mesh.html", "The tower's mesh and its modes", view=TOWER, note="drag to rotate")


def arch():
    render(load("arch"), ASSETS / "arch/mesh.html", "The arch's mesh and its modes", view=dict(up=1, fill=.84, swing=.07, home=dict(yaw=-1.25, elev=.28, zoom=1)), note="drag to rotate")


def blade():
    m = load("blade"); m["loads"] = [{**q, "name": "pressure" if k == len(m["loads"]) - 1 else ""} for k, q in enumerate(m["loads"])]
    render(m, ASSETS / "blade/mesh.html", "The blade's mesh and its modes", view=dict(up=2, fill=.8, swing=.09, home=dict(yaw=-1.2, elev=.3, zoom=1)), note="drag to rotate")


def hammer_beam():
    render(load("hammer_beam"), ASSETS / "hammer_beam/mesh.html", "The beam's mesh and its modes", view=dict(up=1, fill=.84, swing=.07, home=dict(yaw=-1.2, elev=.3, zoom=1), groups={"bending mode": "bending modes"}), note="drag to rotate")


def tower_play():
    """The reduced model's own displacement of the tower's axis at every height; every section is drawn plane and square to the axis."""
    m = load("tower"); X = np.array(m["nodes"]); _, c = columns(HERE / "specs/tower/axis_motion.csv"); t = c.pop("time (ms)")
    z = np.array([float(k) for k in c]); u = np.array(list(c.values())); z = np.r_[0.0, z] if z[0] > 1e-9 else z; u = np.vstack([0 * u[:1], u]) if len(z) > len(u) else u
    slope = np.gradient(u, z, axis=0); low = np.searchsorted(z, X[:, 2], "right").clip(1, len(z) - 1) - 1; w = ((X[:, 2] - z[low]) / (z[low + 1] - z[low]))[:, None]
    ux = u[low] * (1 - w) + u[low + 1] * w; th = slope[low] * (1 - w) + slope[low + 1] * w
    D = np.zeros((len(t), len(X), 3)); D[:, :, 0] = ux.T; D[:, :, 2] = -(th * X[:, :1]).T
    _, r = columns(HERE / "specs/tower/runs/hector_mine_both_motions_1.csv"); f = lambda k, s: r[k][::4] * s
    print("  largest tip drift: axis", np.abs(u[-1]).max(), "sensor", np.abs(r["tip reduced"]).max())
    play = motion(D.reshape(len(t), -1) * METRES, t * SECONDS, [("ground acceleration (g)", [(GREEN, 1.4, f("horizontal", IN_G)), ("#8fd482", 1.0, f("vertical", IN_G))]),
        ("tip drift (m)", [(INK, 2.8, f("tip full", METRES)), (PURPLE, 1.4, f("tip reduced", METRES))]), ("base shear (MN)", [(INK, 2.8, f("shear full", MEGANEWTONS)), (PURPLE, 1.4, f("shear reduced", MEGANEWTONS))])],
        [r["horizontal"][::4], r["vertical"][::4]], "time (s)", "s", "The mesh shows the displacement that the reduced model gives at every height of the axis, drawn @@M@@ times larger. Green arrows: the ground acceleration. Drag the mesh to rotate it, or the curves to move in time.",
        [[INK, "full model"], [PURPLE, "reduced model"], [GREEN, "ground motion"]], magnify=1.0, seconds=24, digits=1)
    top = np.abs(u).max() * METRES; play["magnify"] = k = max(1, round(.16 * X[:, 2].max() * METRES / top)); play["note"] = play["note"].replace(", drawn @@M@@ times larger", f", magnified {k} times" if k > 1 else ", to scale")
    render(full_size(m), ASSETS / "tower/playback.html", "The tower under the Hector Mine earthquake", view={**TOWER, "fill": .7, "outline": True}, play=play)


def hammer_beam_play():
    """The identified model gives three velocities. Their time integrals are three displacements, and the beam between the sensors is drawn from its
    first three bending shapes in the plane of the hammer, which those three values determine."""
    m = load("hammer_beam"); X = np.array(m["nodes"]); _, c = columns(HERE / "specs/hammer_beam/runs/test_mesh_m_pair_0.30_0.70_a0.2_d0.5.csv"); n = int(np.searchsorted(c["time (ms)"], 40.0)) + 1; c = {k: v[:n] for k, v in c.items()}; t = c["time (ms)"]; h = t[1] - t[0]      # the first 40 ms
    shapes = np.array([q["shape"] for q in sorted(m["modes"], key=lambda q: q["frequency"])[:3]]).reshape(3, -1, 3)
    at = [int(np.argmin(((X - np.array(s["at"])) ** 2).sum(1))) for s in m["sensors"]]
    for a, s in zip(at, m["sensors"]): print("  ", s["name"], "at", s["at"], "nearest vertex", X[a])
    total = lambda v: np.r_[0, np.cumsum(h * (v[1:] + v[:-1]) / 2)]                      # m/s times ms = mm
    d = np.array([total(c[f"identified {k}"]) for k in (1, 2, 3)]); q = np.linalg.solve(shapes[:, at, 1].T, d); print("   condition", np.linalg.cond(shapes[:, at, 1].T))
    every = max(1, len(t) // 900); D = np.einsum("jk,jvc->kvc", q[:, ::every], shapes); tt = t[::every]
    f = lambda k: c[k][::every]
    # a hit is shorter than the spacing of the kept frames: the arrow shows the largest force of the frames around it
    hold = lambda y: np.array([y[max(0, i - 6 * every):i + every][np.argmax(np.abs(y[max(0, i - 6 * every):i + every]))] for i in range(0, len(y), every)])
    top = np.abs(D).max(); k = max(1, round(.05 * np.ptp(X[:, 0]) / top))
    panels = [("force (N)", [(GREEN, 1.4, sum(f(f"force {j}") for j in (1, 2, 3)))])] + [(f"velocity at sensor {j} (m/s)", [(INK, 2.8, f(f"measured {j}")), (PURPLE, 1.4, f(f"identified {j}"))]) for j in (1, 2, 3)]
    play = motion(D.reshape(len(D), -1), tt, panels, [np.abs(hold(c[f"force {j}"])) for j in (1, 2, 3)], "time (ms)", "ms",
        f"The first 40 ms of the record. The beam is drawn from the first three bending shapes of its mesh, set so that they pass through the model's motion at the three sensors, magnified {k} times. Drag the beam to rotate it, or the curves to move in time.",
        [[INK, "measured"], [PURPLE, "identified model"], [GREEN, "hammer"]], magnify=k, seconds=24, digits=0)
    render(m, ASSETS / "hammer_beam/playback.html", "The beam under two hammer hits", view=dict(up=1, fill=.84, home=dict(yaw=-1.2, elev=.3, zoom=1)), play=play)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["tower", "arch", "blade", "hammer_beam", "tower_play", "hammer_beam_play"]: globals()[n]()
