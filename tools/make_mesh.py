"""make_mesh.py: one self-contained page with a mesh one can turn, its modes, the loads and the sensors, and optionally a run played on it.
Viewer code adapted from MORFE.jl's website (MIT licence).

  render(mesh, out, title, note=..., view={...}, play=None)
     mesh   the dictionary of specs/<example>/modes_mesh.json (export_mesh_*.jl): nodes, faces, modes, loads, sensors
     view   options of the drawing: up (the axis drawn upwards, 0, 1 or 2), home (yaw, elev, zoom), swing (largest drawn displacement over the
            size of the model), long, fill, groups (names of the buttons' groups)
     play   motion(...) below: the displacement of every vertex over time, compressed by a singular value decomposition, and the curves beside it
Coordinates and shapes are stored with 16 bits."""
import base64, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
pack = lambda a, t: base64.b64encode(np.asarray(a).astype(t).tobytes()).decode()


def shorts(v):
    """a history or a shape as 16-bit numbers and the size of one unit"""
    v = np.asarray(v, float); s = max(np.abs(v).max(), 1e-300) / 32767
    return pack(np.round(v / s), "<i2"), float(f"{s:.9g}")


def motion(displacement, times, panels, arrow, axis, unit, note, legend, energy=0.99999, magnify=1.0, seconds=20.0, digits=2, loop=False):
    """displacement: (frames, 3 vertices); panels: [(label, [(colour, width, values)...])...]; arrow: the load of every arrow over the frames"""
    U, s, V = np.linalg.svd(np.asarray(displacement, float), full_matrices=False)
    r = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), energy)) + 1
    shapes, amplitudes, scale = [], [], []
    for j in range(r):
        a, da = shorts(U[:, j] * s[j]); b, db = shorts(V[j]); amplitudes.append(a); shapes.append(b); scale.append(float(f"{da * db:.9g}"))
    left = (U[:, :r] * s[:r]) @ V[:r]; error = np.linalg.norm(left - displacement) / np.linalg.norm(displacement)
    print(f"  playback: {len(times)} frames, {r} shapes, relative error of the compression {error:.1e}")
    size = np.sqrt((np.asarray(displacement).reshape(len(times), -1, 3) ** 2).sum(2)).max()
    out = []
    for label, series in panels:
        row = []
        for colour, width, v in series:
            y, step = shorts(v); row.append(dict(color=colour, width=width, y=y, step=step))
        out.append(dict(label=label, series=row))
    peak = max(np.abs(a).max() for a in arrow)
    return dict(shapes=shapes, amplitudes=amplitudes, scale=scale, largest=float(size), magnify=magnify, panels=out, arrow=[dict(y=pack(np.round(np.asarray(a) / peak * 32767), "<i2")) for a in arrow],
                end=float(times[-1]), axis=axis, unit=unit, note=note, legend=legend, rate=(len(times) - 1) / seconds, digits=digits, loop=loop)


def render(mesh, out, title, note="", view=None, play=None, label=None):
    X = np.array(mesh["nodes"], float); low = X.min(0); step = np.maximum((X.max(0) - low) / 65535, 1e-300)
    faces = np.array([f if len(f) == 4 else [*f, f[-1]] for f in mesh["faces"]])
    assert len(X) < 65536
    nearest = lambda p: int(np.argmin(((X - np.array(p)) ** 2).sum(1)))
    size = (X.max(0) - low).max()
    def mark(m):
        """the vertices whose mean motion a load or a sensor follows: the nearest one, or for a point inside the body all the closest ones"""
        r = np.linalg.norm(X - np.array(m["at"]), axis=1); near = [nearest(m["at"])] if r.min() < .02 * size else np.flatnonzero(r < 1.05 * r.min()).tolist()
        return {**m, "vertices": near}
    d = dict(nodes=pack(np.round((X - low) / step), "<u2"), min=[float(f"{v:.9g}") for v in low], step=[float(f"{v:.9g}") for v in step], faces=pack(faces, "<u2"),
             loads=[mark(m) for m in mesh["loads"]], sensors=[mark(m) for m in mesh["sensors"]], note=note, **(view or {}))
    if play: d["play"] = play
    else: d["modes"] = [{**{k: m[k] for k in ("number", "role", "kind", "frequency", "damping")}, "shape": shorts(m["shape"])[0]} for m in mesh["modes"]]
    s = (HERE / "mesh_template.html").read_text(encoding="utf8")
    s = s.replace("@@TITLE@@", title).replace("@@LABEL@@", label or title + "; drag to rotate").replace("@@DATA@@", json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(s, encoding="utf8"); print(f"{out.name}  {len(s.encode()) // 1024} KB")
