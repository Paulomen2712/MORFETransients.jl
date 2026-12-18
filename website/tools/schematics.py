#!/usr/bin/env python3
"""schematics.py [--refresh FOLDER] [PAGE...]: rebuilds tutorials/assets/<page>/mechanism.html, the moving drawings of the structures without a
mesh, from the series in tools/specs/<page>/. Viewer code adapted from MORFE.jl's website (MIT licence).

  two_masses      two_masses.csv, the record of examples/two_masses/walkthrough.jl
  car             car.csv.gz, the record of examples/car/walkthrough.jl; the two seconds that the history's zoom shows
  swimmer         walkthrough.csv (the identified model), without_noise.csv (the joints' stiffness) and motion.csv (torques, position, heading
                  and both joint angles of the full model on the same test record)
  chain_moments   chain_moments.csv: mean shift and variance of the last mass, sampled and computed

--refresh writes specs/swimmer/motion.csv again; FOLDER holds the simulator's records (investigations/fitting_chapter_2026-10-23/data/swimmer).
No model is run here. The factors by which a drawing exaggerates a motion are constants below; each page's note states its factor."""
import csv, gzip, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from make_schematic import COLOURS, build
from thin import read_table

SPECS, ASSETS = HERE / "specs", HERE.parent / "tutorials/assets"
GREEN, GREEN2 = "#389826", "#92c589"                                             # the site's green, and 45 % towards white
FULL, OTHER = COLOURS["full"], COLOURS["other"]
pair = lambda name: [("full" + name, FULL, 3.0), ("other" + name, OTHER, 1.6)]
peak = lambda *v: float(max(np.abs(a).max() for a in v))


def refresh(folder):
    folder = Path(folder).expanduser() / "investigations/fitting_chapter_2026-10-23/data/swimmer"; name = read_table(SPECS / "swimmer/without_noise.csv")[0]["record"]
    f = next(folder / r["file"] for r in csv.DictReader(open(folder / "manifest.csv", encoding="utf8")) if r["name"] == name); c = read_table(f)[1]
    x = read_table(SPECS / "swimmer/without_noise.csv")[1]; assert np.allclose(c["x"][::4], x["x"], atol=1e-11) and np.allclose(c["t"][::4], x["time"])
    keep = slice(None, None, 2); names = {"t": "time", "tau1": "torque 1", "tau2": "torque 2", "x": "x", "y": "y", "theta": "heading", "phi1": "angle 1", "phi2": "angle 2"}
    with open(SPECS / "swimmer/motion.csv", "w", encoding="utf8", newline="") as o:
        o.write(f"# record = {name}\n# full model of the swimmer: torques (model units), position of the middle link (m), heading and joint angles (rad), time in stroke periods\n")
        w = csv.writer(o, lineterminator="\n"); w.writerow(names.values()); w.writerows([[f"{v:.7g}" for v in r] for r in zip(*(c[k][keep] for k in names))])
    print("copied", f.name)


def two_masses():
    c = read_table(SPECS / "two_masses/two_masses.csv")[1]; t = c["time"]; m = {"full": "full model", "other": "reduced model"}
    s = {"force": c["load: force on mass 1"], "spring": c["load: change of the ground spring"], **{f"{k}{i}": c[f"{n}: mass {i}"] for k, n in m.items() for i in (1, 2)}}
    big = peak(s["full1"], s["full2"]); start = t[np.argmax(np.abs(s["spring"]))]   # the stiffest ground spring
    build(ASSETS / "two_masses/mechanism.html", "Two masses: the structure in motion", "Two masses on rollers between two walls, with their springs and dampers, moving under a force and a change of the first ground spring",
          dict(kind="masses", largest=big, force=peak(s["force"]), spring=peak(s["spring"])), (t[0], t[-1]), s,
          [("loads", [("force", GREEN, 2), ("spring", GREEN2, 2)], False), ("displacement of mass 1", pair("1"), False), ("displacement of mass 2", pair("2"), False)],
          dict(full="full model", other="reduced model"), [(GREEN, "force on mass 1"), (GREEN2, "change of the ground stiffness")],
          "All quantities are dimensionless; the scale bar gives the scale of the displacements. The ground spring is drawn thicker when it is stiffer. Playing time: 20 s.", start, 20, "time", "", 2)


SPEED, EXAGGERATE_CAR = 30.0, 3                                                  # m/s, the speed for which the roads are made (examples/car/loads.jl, vv)

def car():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "car.csv").write_bytes(gzip.decompress((SPECS / "car/car.csv.gz").read_bytes())); info, c = read_table(Path(tmp) / "car.csv")
    a, b = map(float, info["zoom"].split()); t = c["time"]; on = (t >= a) & (t <= b); near = (t >= a - .8) & (t <= b + .8); r = c["load: road under the wheel"]
    s = {"road": r[near], "load": 1e3 * r[on]}; m = {"full": "full model", "other": "reduced model"}
    for k, n in m.items(): s |= {k + "Wheel": c[f"{n}: wheel"][on], k + "Body": c[f"{n}: body"][on]}
    mm = {k + "mm": 1e3 * v for k, v in s.items() if k[0] in "fo"}; w = t[on]; start = w[np.argmax(s["fullBody"])]   # the body at its highest
    build(ASSETS / "car/mechanism.html", "Quarter car on a rough road", "A quarter car, body, suspension, wheel and tyre, driving over the recorded road profile",
          dict(kind="car", window=[float(w[0]), float(w[-1])], road=[float(t[near][0]), float(t[near][-1])], speed=SPEED, exaggerate=EXAGGERATE_CAR), (w[0], w[-1]), s | mm,
          [("road elevation under the wheel (mm)", [("load", GREEN, 2)], False), ("wheel displacement (mm)", pair("Wheelmm"), False), ("body displacement (mm)", pair("Bodymm"), True)],
          dict(full="full model", other="reduced model"), [(GREEN, "road")],
          f"Vertical scale {EXAGGERATE_CAR} times the horizontal scale; tick marks every metre. Two seconds, {2 * SPEED:.0f} m of road. Playing time: 16 s.", start, 16, "time (s)", "s", 2)


LINKS, EXAGGERATE_SWIMMER, EXAGGERATE_ANGLES = (0.01966, 0.0316, 0.0316), 200, 2                       # m, middle link and arms (the simulator's L0, L1, L2)

def swimmer():
    k = float(read_table(SPECS / "swimmer/without_noise.csv")[0]["stiffness"]); c = read_table(SPECS / "swimmer/motion.csv")[1]; fit = read_table(SPECS / "swimmer/walkthrough.csv")[1]; t = c["time"]
    assert t[-1] == fit["time"][-1]
    s = {"torque1": c["torque 1"] / k, "torque2": c["torque 2"] / k, "y": c["y"], "heading": c["heading"], "angle1": c["angle 1"], "angle2": c["angle 2"],
         "fullX": 1e6 * c["x"], "otherX": 1e6 * fit["identified model: net displacement"]}
    start = t[np.argmax(np.abs(c["angle 1"]) + np.abs(c["angle 2"]))]
    build(ASSETS / "swimmer/mechanism.html", "Swimmer: the three links in motion", "The three links of the swimmer bending under two torques, and the net displacement of the middle link",
          dict(kind="swimmer", links=LINKS, width=0.118, exaggerate=EXAGGERATE_SWIMMER, sideways=EXAGGERATE_ANGLES, largest=peak(s["fullX"]), torque=peak(s["torque1"], s["torque2"])), (t[0], t[-1]), s,
          [("torque / joint stiffness (rad)", [("torque1", GREEN, 2), ("torque2", GREEN2, 2)], False), ("joint angles, full model (rad): 1 white, 2 grey", [("angle1", FULL, 2), ("angle2", "#8a8a96", 2)], True),
           ("net displacement (µm)", pair("X"), False)],
          dict(full="full model", other="identified model"), [(GREEN, "torque 1"), (GREEN2, "torque 2")],
          f"Net displacement magnified {EXAGGERATE_SWIMMER} times, angles and lateral motion {EXAGGERATE_ANGLES} times; links to scale. The identified model predicts the net displacement only, so its swimmer is drawn with the full model's angles. "
          f"The {t[-1]:.0f} stroke periods; playing time: 30 s.", start, 30, "time (stroke periods)", "T", 2)


def chain_moments():
    c = read_table(SPECS / "chain_moments/chain_moments.csv")[1]; t = c["t_over_Tm"]
    s = {"fullMean": 1e-3 * c["mean_shift_mc_e3"], "otherMean": 1e-3 * c["mean_shift_cf_e3"], "fullSd": 1e-2 * np.sqrt(c["var_mc_e4"]), "otherSd": 1e-2 * np.sqrt(c["var_cf_total_e4"])}
    s |= {k + "Milli": 1e3 * v for k, v in s.items()}; big = peak(s["fullSd"]); share = peak(s["fullMean"]) / big
    build(ASSETS / "chain_moments/mechanism.html", "Chain of six masses: the spread of the last one", "A chain of six masses on ground springs, the first spring random, with a band of one standard deviation at the last mass",
          dict(kind="chain", largest=big), (t[0], t[-1]), s,
          [("standard deviation of the last mass (10⁻³)", pair("SdMilli"), False), ("shift of its mean (10⁻³)", pair("MeanMilli"), False)],
          dict(full="full model, 10 000 sampled paths", other="computed without sampling"), [(GREEN, "spring with random stiffness")],
          f"Mass 6 is drawn at its mean position, inside a band of one standard deviation on each side, both relative to the run without the load. The mean shifts by at most {100 * share:.0f} % of the largest standard deviation. The other masses are drawn at rest, since their moments are not stored.",
          t[np.argmax(s["fullSd"])], 20, "time (master periods)", "periods", 2)


PAGES = dict(two_masses=two_masses, car=car, swimmer=swimmer, chain_moments=chain_moments)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--refresh"]: refresh(a[1]); a = a[2:]
    for p in a or PAGES: PAGES[p]()
