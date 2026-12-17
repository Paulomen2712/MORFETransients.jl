#!/usr/bin/env python3
"""explorers.py [NAME...]: the figures on which the visitor chooses among stored runs: tower, arch, blade, car, hammer_beam, tower_identification.
The runs are in specs/<page>/runs/, written by export_mesh_*.jl and export_car_levels.jl."""
import json, re, sys
from pathlib import Path
import numpy as np
from make_explorer import explore
from make_history import relative_error
from figures_tower import SECONDS, METRES, MEGANEWTONS, IN_G

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "tutorials/assets"
MODELS = {"full": "full model", "reduced": "reduced model", "projected": "load projected"}


def period(name):
    """the lowest master's period, in the units of the stored mesh"""
    return json.loads((HERE / f"specs/{name}/modes_mesh.json").read_text(encoding="utf8"))["period"]


def columns(f):
    L = open(f, encoding="utf8").read().splitlines(); head = L[1].split(",")
    a = np.loadtxt(L[2:], delimiter=",", ndmin=2); return L[0][2:], {k: a[:, i] for i, k in enumerate(head)}


def models(c, name, factor=1.0):
    return {MODELS[m]: c[f"{name} {m}"] * factor for m in MODELS if f"{name} {m}" in c}


def against(outputs, every, reference="full model"):
    """errors over every step, then the samples that are kept; None without a reference"""
    e = {n: {m: relative_error(y[reference], v) for m, v in sorted(y.items(), reverse=True) if m != reference} for n, _, y in outputs if reference in y}
    return (e or None), [(n, l, {m: v[::every] for m, v in y.items()}) for n, l, y in outputs]


def tower():
    sizes = ["0.25", "0.5", "0.75", "1", "1.25", "1.5"]; runs = {}
    motions = [("Hector Mine, horizontal and vertical", "hector_mine_both_motions"), ("Hector Mine, horizontal", "hector_mine_horizontal_only"), ("Hector Mine, vertical", "hector_mine_vertical_only"),
               ("record GM10, horizontal", "gm10_horizontal_only"), ("record GM14, horizontal", "gm14_horizontal_only"), ("record GM15, horizontal", "gm15_horizontal_only"), ("record GM16, horizontal", "gm16_horizontal_only")]
    for i, (_, f) in enumerate(motions):
        for j, s in enumerate(sizes):
            p = HERE / f"specs/tower/runs/{f}_{s}.csv"
            if not p.exists(): continue
            _, c = columns(p)
            e, o = against([("tip drift", "tip drift (m)", models(c, "tip", METRES)), ("base shear", "base shear (MN)", models(c, "shear", MEGANEWTONS))], 4)
            runs[i, j] = dict(t=c["time (ms)"][::4] * SECONDS, loads=[("horizontal ground motion", "ground acceleration (g)", c["horizontal"][::4] * IN_G), ("vertical ground motion", "ground acceleration (g)", c["vertical"][::4] * IN_G)], outputs=o, errors=e)
    explore(ASSETS / "tower/explore.html", "Television tower: response to other ground motions", "select the ground motion and its scale", [
        dict(label="ground motion", kind="select", options=[m for m, _ in motions]), dict(label="scale factor", kind="slider", options=sizes, start=3, unit="× the record")], runs, period=period("tower") * SECONDS)


def arch():
    sizes = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"]; runs = {}
    for j, s in enumerate(sizes):
        _, c = columns(HERE / f"specs/arch/runs/pulse_{s}.csv"); t = c["time (ms)"]; after = t >= t[-1] / 20 * (1 - 1e-9)
        y = models(c, "crown"); e = {"crown displacement": {m: relative_error(y["full model"][after], v[after]) for m, v in (("reduced model", y["reduced model"]), ("load projected", y["load projected"]))}} if "full model" in y else None
        runs[(j,)] = dict(t=t[::5], loads=[("pulse", "force at the crown (kN)", c["force factor"][::5] / 1000)], outputs=[("crown displacement", "crown displacement (mm)", {m: v[::5] for m, v in y.items()})], errors=e)
    explore(ASSETS / "arch/explore.html", "Shallow arch: response to eight pulse amplitudes", "select the pulse amplitude", [dict(label="pulse amplitude", kind="slider", options=sizes, start=7, unit="h")], runs, xlabel="time (ms)", period=period("arch"))


def blade():
    sizes = ["0.125", "0.25", "0.375", "0.5", "0.625", "0.75", "0.875", "1.0"]; runs = {}
    kinds = [("pulse, one period", "one_period"), ("pulse, quarter period", "quarter_period"), ("pulse, sixteenth of a period", "sixteenth_period"), ("random pressure 1", "random_1"), ("random pressure 2", "random_2"), ("random pressure 3", "random_3")]
    for i, (_, f) in enumerate(kinds):
        for j, s in enumerate(sizes):
            p = HERE / f"specs/blade/runs/{f}_{s}.csv"
            if not p.exists(): continue
            _, c = columns(p); n = len(c["time (s)"]) - 1; k = max(1, n // 800)
            e, o = against([("tip", "tip displacement (mm)", models(c, "tip"))], k)
            runs[i, j] = dict(t=c["time (s)"][::k], loads=[("pressure", "pressure (kPa)", c["pressure (Pa)"][::k] / 1000)], outputs=o, errors=e)
    explore(ASSETS / "blade/explore.html", "Turbine blade: response to other pressure histories", "select the pressure history and its scale", [
        dict(label="pressure history", kind="buttons", options=[k for k, _ in kinds]), dict(label="scale factor", kind="slider", options=[s.rstrip("0").rstrip(".") for s in sizes], start=7, unit="× the largest pressure")], runs, period=period("blade"))


def car():
    levels = ["2.5", "5.0", "8.0"]; runs = {}
    for j, s in enumerate(levels):
        info, c = columns(HERE / f"specs/car/runs/level_{s}.csv"); err = [[float(v) for v in r.split()] for r in info.split("body projected: ")[1].split("; ")]
        t = c["time (s)"]; keep = np.linspace(0, len(t) - 1, 240); grid = np.interp(keep, np.arange(len(t)), t); at = lambda y: np.interp(grid, t, y) * 1000
        for k, e in enumerate(err, 1):
            runs[k - 1, j] = dict(t=grid, loads=[("road", "road elevation (mm)", at(c[f"road {k}"]))], outputs=[("wheel", "wheel displacement (mm)", {MODELS[m]: at(c[f"{m} {k}"]) for m in MODELS})],
                                  errors={"wheel": {"reduced model": e[0], "load projected": e[1]}})
    explore(ASSETS / "car/explore.html", "Quarter car: response on fifty roads", "select the road and its level", [
        dict(label="road", kind="slider", options=[str(k) for k in range(1, 51)]), dict(label="road level", kind="buttons", options=["2.5", "5", "8"], start=1)], runs, note="Two and a half seconds of each road are drawn; the errors are over the whole minute.")


def hammer_beam():
    names = [("two impacts, a = 0.1", "test_mesh_m_pair_0.30_0.70_a0.1_d1"), ("two impacts, a = 0.2", "test_mesh_m_pair_0.30_0.70_a0.2_d0.5"), ("one impact, a = 0.05", "test_mesh_m_single_0.50_a0.05"), ("one impact, a = 0.2", "test_mesh_m_single_0.50_a0.2")]
    runs = {}
    for i, (_, f) in enumerate(names):
        _, c = columns(HERE / f"specs/hammer_beam/runs/{f}.csv"); n = len(c["time (ms)"]); k = max(1, n // 900)
        e, o = against([(f"sensor {s}", f"velocity (m/s)", {"measured": c[f"measured {s}"], "identified model": c[f"identified {s}"]}) for s in (1, 2, 3)], k, "measured")
        runs[(i,)] = dict(t=c["time (ms)"][::k], loads=[(f"hammer {h}", "force (N)", c[f"force {h}"][::k]) for h in (1, 2, 3)], outputs=o, errors=e)
    explore(ASSETS / "hammer_beam/explore.html", "Hammer beam: the identified model on every test record", "select the test record", [dict(label="test record", kind="buttons", options=[n for n, _ in names], start=1)], runs, xlabel="time (ms)",
            period=period("hammer_beam"), reference="measured", line="One identified model serves every test record; none of these records was used in the identification.")


def tower_identification():
    rows = []; runs = {}
    for p in sorted((HERE / "specs/tower_identification/runs").glob("*.csv")):
        info, c = columns(p)
        if info.startswith("test"): rows.append((p.stem, c))
    label = lambda n: re.sub(r"^bw_te0(\d)$", r"random motion \1", re.sub(r"^bw_a0(\d)0_0(\d)$", lambda m: f"random motion at 0.{m[1]} of the size, {m[2]}", n)).replace("gm14_2T1", "GM14, two periods").replace("gm14_6T1", "GM14, six periods").replace(
        "gm10_6T1_x1.0", "GM10").replace("gm15_6T1", "GM15 at its own size").replace("gm16_6T1", "GM16 at its own size").replace("pulse_pulse", "pulse ").replace("shock_pulse2_x4.00", "shock").replace("fomA_sb_w0.90", "harmonic window")
    first = next(i for i, r in enumerate(rows) if r[0] == "gm14_6T1")
    for i, (_, c) in enumerate(rows):
        n = len(c["time (ms)"]); k = max(1, n // 800)
        e, o = against([("tip drift", "tip drift (m)", {"measured": c["measured"] * METRES, "identified model": c["identified"] * METRES})], k, "measured")
        runs[(i,)] = dict(t=c["time (ms)"][::k] * SECONDS, loads=[("horizontal ground motion", "ground acceleration (g)", c["acceleration"][::k] * IN_G)], outputs=o, errors=e)
    explore(ASSETS / "tower_identification/explore.html", "Television tower: the identified model on every test record", "select the test record", [dict(label="test record", kind="select", options=[label(n) for n, _ in rows], start=first)], runs,
            period=period("tower") * SECONDS, reference="measured", line="One identified model serves every test record; none of these records was used in the identification.")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["tower", "arch", "blade", "car", "hammer_beam", "tower_identification"]: globals()[n]()
