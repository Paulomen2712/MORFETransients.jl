#!/usr/bin/env python3
"""figures_arch.py [--refresh FOLDER]: every figure of tutorials/arch.html, from the data files in tools/specs/arch/.
Viewer code adapted from MORFE.jl's website (MIT licence).

  arch_response.html        the pulse: crown force, crown displacement, running error           walkthrough.csv
  arch_setup.svg, _narrow   the drawing of the arch, its loads and the sensor                   (dimensions below, as in examples/arch/model.jl)
  arch_pulse_pairs.html     the same pulse with one and with three master pairs                 walkthrough.csv, pulse_other_models.csv
  arch_held_force.html      a held force over 239 master periods, damping proportional to mass  held_force.csv.gz, _zoom.csv, _error.csv
  arch_white_noise.html     the white-noise force: one path, twenty paths, spectrum             white_noise_path.csv.gz, _errors.csv, _spectrum.csv, _modes.csv

--refresh copies the data again: FOLDER holds the thesis's figures and the stored runs; the walkthrough's record comes from $PACKAGE
(default: the package that holds this website/ folder)."""
import csv, gzip, io, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from make_history import percent, relative_error, running_error
from thin import read_table, thin_indices

DATA, OUT = HERE / "specs/arch", HERE.parent / "tutorials/assets/arch"
CONDENSED4, CONDENSED8 = "static condensation, four pairs", "static condensation, eight pairs"
THREE3, THREE2, ONE3, PROJECTED = "reduced model, joint order 3, three pairs", "reduced model, joint order 2, three pairs", "reduced model, joint order 3, one pair", "load projected, joint order 3, three pairs"
OWN = "full model, half-step difference"
STEPS = 400                                                                      # steps per master period, all runs of this page


def write(name, info, cols, fmt="%.6g", **numbers):
    cols = {k: np.asarray(v) for k, v in cols.items()}; f = io.StringIO(newline="")
    f.write(f"# {info}\n" + "".join(f"# {k} = {v:.9g}\n" for k, v in numbers.items())); w = csv.writer(f, lineterminator="\n"); w.writerow(cols)
    cell = lambda k, v: v if isinstance(v, str) else "" if not np.isfinite(v) else ("%.9g" if k.startswith("time") else fmt) % v
    w.writerows([cell(k, v) for k, v in zip(cols, r)] for r in zip(*cols.values())); text = f.getvalue().encode()
    (DATA / name).write_bytes(gzip.compress(text, 9, mtime=0) if name.endswith(".gz") else text); print(f"{DATA / name}  {(DATA / name).stat().st_size / 1000:.0f} KB")


def table(name):
    """the columns of a data file; an empty cell is a missing value"""
    f = DATA / name
    if not name.endswith(".gz"): return read_table(f)[1]
    lines = gzip.decompress(f.read_bytes()).decode().splitlines(); names = next(csv.reader([lines[1]]))                       # line 0 is the comment
    a = np.array([[float(v) if v else np.nan for v in r.split(",")] for r in lines[2:]]); return {k: a[:, i] for i, k in enumerate(names)}


def number(name, key): return float(read_table(DATA / name)[0][key])


# ---------------------------------------------------------------- the data files
def refresh(folder):
    folder = Path(folder).expanduser(); thesis = folder / "one_2026-12-03/thesis/figures/ch06/src"; package = Path(os.environ.get("PACKAGE", HERE.parent.parent))
    DATA.mkdir(parents=True, exist_ok=True); (DATA / "walkthrough.csv").write_bytes((package / "examples/arch/out/walkthrough/arch.csv").read_bytes())
    info, walk = read_table(DATA / "walkthrough.csv"); period = float(info["period"])

    # the same pulse, the two other models of the thesis's figure; its full model and its three pairs are the walkthrough's
    t = read_table(folder / "docs/thesis_draft_2026-11-29/figures/review_0212e/arch_record_0212e_new.csv")[1]; crown = {}
    for m, what, v in zip(t["model"], t["what"], t["value"]):
        if what == "crown_mm": crown.setdefault(m, []).append(v)
    assert np.allclose(crown["full model"], walk["full model: crown"], atol=1e-6) and np.allclose(crown["words, three pairs"], walk["reduced model: crown"], atol=1e-5)
    write("pulse_other_models.csv", "crown displacement (mm) under the pulse of 0.8 h, Rayleigh damping", {"time (ms)": walk["time"], "reduced model, one pair": crown["words, one pair"], CONDENSED4: crown["static condensation, 4 pairs"]})

    # the held force. A model's curve ends where it has passed ten times the largest displacement of the full model
    t = read_table(thesis / "arch_long_record.csv")[1]; time, full = t["time_ms"], t["full_model_mm"]; top = np.abs(full).max(); y = {"full model": full}; e = {}
    names = {"word series total degree 3 one pair (mm)": ONE3, "word series total degree 3 three pairs (mm)": THREE3, "word series total degree 2 three pairs (mm)": THREE2, "load projected total degree 3 three pairs (mm)": PROJECTED}
    for k, n in names.items():
        v = t[k].copy(); away = np.flatnonzero(~(np.abs(v) <= 10 * top)); e[n] = np.abs(v - full) / top
        if len(away): v[away[0]:] = np.nan
        y[n] = v
    i = thin_indices(time, list(y.values()), 9000)
    write("held_force.csv.gz", "crown displacement (mm) under a force held at the crown, damping proportional to the mass; a curve ends at ten times the full model's largest displacement", {"time (ms)": time[i], "force (N)": t["load_N"][i], **{n: v[i] for n, v in y.items()}}, "%.5g")
    tmu = time[-1] / t["time_Tmu"][-1]; a = round(10.5 * tmu / (period / STEPS)); z = slice(a, a + 5 * STEPS + 1, 2)
    write("held_force_zoom.csv", "the same record, five master periods from 10.5 times the time scale T_mu", {"time (ms)": time[z], "force (N)": t["load_N"][z], **{n: v[z] for n, v in y.items() if n != ONE3}})
    e[OWN] = t["half_step_difference_over_largest"]; n = len(time) // 100; worst = lambda v: np.array([np.max(r) if np.isfinite(r).all() else np.nan for r in v[:n * 100].reshape(n, 100)])
    write("held_force_error.csv", "largest deviation from the full model in each quarter of a master period, over the full model's largest displacement; T_mu: time scale of the growth (ms)", {"time (ms)": time[99:n * 100:100], **{m: worst(v) for m, v in e.items()}}, "%.4g", T_mu=tmu)

    # the white-noise force: the path of the thesis's figure from the stored series, the errors of the twenty paths, the spectra
    runs = folder / "one_2026-12-03/runs/N3/T2/out"; cols = [l.strip() for l in open(runs / "series_columns.txt") if l.strip()]; s8 = "static condensation 8 {3 4 8 12 15 21 25 30}"
    label = {"full model T1/400": "full model", "words level 4 (all terms)": "reduced model", "words level 0 (load projected)": "load projected", s8: CONDENSED8}
    R = list(csv.DictReader(l for l in open(folder / "pc_results_2026-12-05/night3/T2_arch.csv") if not l.startswith(("#", '"#')))); R = [r for r in R if r["level_h"] == "0.1"]
    W = sorted((float(r["err_vs_full_T400"]), int(r["path"])) for r in R if r["model"] == "words level 4 (all terms)"); path = W[len(W) // 2][1]
    own = float(next(r for r in R if r["model"] == "full model T1/400")["full_own_error"]); sigma = float(R[0]["sigma"])                   # N ms^1/2
    S = np.fromfile(runs / f"series_L0p1_k{path}.bin", "<f8").reshape(len(cols), -1); dB = np.fromfile(runs / f"dB_L0p1_k{path}.bin", "<f8")
    Y = {n: S[cols.index(c)] for c, n in label.items()}; own_time = np.arange(S.shape[1]) * period / STEPS
    for r in R:                                                                  # the stored series are the ones of the stored errors
        if int(r["path"]) == path and label.get(r["model"]) in set(Y) - {"full model"}: assert abs(relative_error(Y["full model"], Y[label[r["model"]]]) / float(r["err_vs_full_T400"]) - 1) < 0.05
    write("white_noise_path.csv.gz", f"path {path} of 20: impulse of the force (N ms), the integral of the white noise; crown displacement (mm); every second step", {"time (ms)": own_time[::2], "impulse": (sigma * np.concatenate([[0], np.cumsum(dB)]))[::2], **{n: v[::2] for n, v in Y.items()}}, "%.7g")
    E = [(label[r["model"]], int(r["path"]), float(r["err_vs_full_T400"])) for r in R if r["model"] in label and label[r["model"]] != "full model"]
    write("white_noise_errors.csv", "relative error of the crown over 30 master periods against the full model at the same step, per path; own: the full model's own step error, path 1; drawn: the path of the histories", {"model": [a for a, _, _ in E], "path": [b for _, b, _ in E], "error": [c for _, _, c in E]}, own=own, drawn=path)
    T = read_table(thesis / "arch_brownian_driver.csv")[1]; P = {}; f = None; short = {"word series": "reduced model", "static condensation, 8 pairs": CONDENSED8}
    for p, s, x, v in zip(T["panel"], T["series"], T["x"], T["y"]):
        if p.startswith("PSD") and "alerkin" not in s: P.setdefault(("own step error" if "T1/800" in p else ("ratio: " if "ratio" in p else "") + short.get(s, s)), []).append((x, v))
    f = np.array(P["full model"])[:, 0]; assert all(np.allclose(np.array(v)[:, 0], f) for v in P.values())
    write("white_noise_spectrum.csv", "power spectral density of the crown displacement (mm^2/Hz), mean over twenty paths; error: distance from one of the median over the paths of the model's density over the full model's on the same path; own step error: the same for the full model against a step half as long, path 1",
          {"frequency (Hz)": f, **{k.replace("ratio: ", "error: "): (np.abs(np.array(v)[:, 1] - 1) if k.startswith(("ratio", "own")) else np.array(v)[:, 1]) for k, v in P.items()}})
    t = read_table(folder / "one_2026-12-03/examples/arch/out/rates/arch_rates_2811s.csv")[1]; kind = {3: "master", 4: "master", 8: "master", **{k: "kept slave" for k in (12, 15, 21, 25, 29, 30)}}; rows = []
    for d, w, a, b in zip(t["damping"], t["what"], t["real_per_ms"], t["imag_rad_per_ms"]):
        if d == "Rayleigh damping" and w.startswith("eigenvalue FE ") and int(w.split()[-1]) in kind: rows.append((int(w.split()[-1]), kind[int(w.split()[-1])], np.hypot(a, b) / (2 * np.pi) * 1e3))
    write("white_noise_modes.csv", "natural frequencies (Hz) of the masters and the kept slaves", {"mode": [r[0] for r in rows], "kind": [r[1] for r in rows], "frequency": [r[2] for r in rows]})


# ---------------------------------------------------------------- the viewers
FORCE, CROWN = "force at the crown (kN)", "crown displacement (mm)"

def response():
    make_history.build({"csv": str(DATA / "walkthrough.csv"), "title": "Shallow arch after a short pulse", "meta": "pulse of 0.8 h at the crown", "load_factor": 1e-3,
        "load_labels": {"pulse": FORCE}, "output_labels": {"crown": CROWN}, "period_name": "one master period", "error_ylim": [1e-4, 0.1]}, OUT / "arch_response.html")


def pairs():
    info, w = read_table(DATA / "walkthrough.csv"); o = table("pulse_other_models.csv"); one = "reduced model, one pair"; assert np.allclose(w["time"], o["time (ms)"])
    make_history.build({"title": "One master pair or three", "meta": "pulse of 0.8 h at the crown", "xlabel": "time (ms)", "t": w["time"], "period": float(info["period"]), "period_name": "one master period",
        "zoom": [float(v) for v in info["zoom"].split()], "loads": [{"name": "pulse", "label": FORCE, "y": w["load: pulse"] * 1e-3}],
        "outputs": [{"name": "crown", "label": CROWN, "models": {"full model": w["full model: crown"], "reduced model, three pairs": w["reduced model: crown"], one: o[one], CONDENSED4: o[CONDENSED4]}}],
        "styles": {one: {"color": "purple+30", "dash": "dashed", "width": 1.7}}, "error_ylim": [1e-4, 2]}, OUT / "arch_pulse_pairs.html")


def held():
    y, z, e = table("held_force.csv.gz"), table("held_force_zoom.csv"), table("held_force_error.csv"); tmu = number("held_force_error.csv", "T_mu"); period = number("walkthrough.csv", "period")
    t, te, limit = y["time (ms)"], e["time (ms)"], 0.01
    leaves = te[np.flatnonzero(e[THREE3] > limit)[0]]; stays = np.nanmax(e[THREE2]); half = te[np.isfinite(e[OWN])][-1]
    look = {"full model": {"color": "ink", "width": 2.6}, ONE3: {"color": "purple-30", "dash": "dashed", "width": 1.4}, PROJECTED: {"color": "blue", "width": 1.5}, THREE3: {"color": "purple+12", "width": 1.7},
            THREE2: {"color": "purple+35", "dash": "dotted", "width": 2.1}, OWN: {"color": "ink2", "dash": "dashed", "width": 1.2}, "held force": {"color": "green", "width": 1.6}}
    line = lambda d, n, **k: {"name": n, "x": d["time (ms)"], "y": d[n], **k}; order = [ONE3, "full model", PROJECTED, THREE3, THREE2]
    mark = lambda text=None: [{"x": leaves, "dash": "dotted", **({"label": text, "at": "bottom"} if text else {})}]
    win = [{"x0": z["time (ms)"][0], "x1": z["time (ms)"][-1]}]
    load = lambda d: {"row": 0, "ylabel": "force at the crown (N)", "ylim": [0, 300], "yticks": {"at": [0, 200], "labels": ["0", "200"]}, "curves": [{"name": "held force", "x": d["time (ms)"], "y": d["force (N)"]}]}
    error = {"row": 2, "ylabel": "error / largest displacement", "yscale": "log", "ylim": [3e-5, 10], "yformat": "percent", "xlabel": "time (ms)", "hlines": [{"y": limit}]}
    full = {"name": "full record", "xlim": [0, t[-1]], "rows": [0.45, 1.2, 1.2], "note": f"At joint order 3 the error stays below 1 % up to {leaves:.0f} ms, {leaves / tmu:.1f} times the time scale of the growth, {tmu:.1f} ms. At joint order 2 it never passes {percent(stays)}.",
        "panels": [{**load(y), "vlines": mark()}, {"row": 1, "ylabel": CROWN, "ylim": [-1.15, 0.35], "windows": win, "vlines": mark(), "curves": [line(y, n, **({"dash": ""} if n == ONE3 else {})) for n in order]},
                   {**error, "windows": win, "vlines": mark(f"{leaves:.0f} ms"), "curves": [line(e, n) for n in order if n in e] + [line(e, OWN)]}]}
    k = (te >= z["time (ms)"][0] - period / 2) & (te <= z["time (ms)"][-1] + period / 2); part = {n: v[k] for n, v in e.items()}; near = [n for n in order if n != ONE3]
    zoom = {"name": "zoom", "xlim": [z["time (ms)"][0], z["time (ms)"][-1]], "rows": [0.45, 1.2, 1.2], "note": "Five master periods. At joint order 3 the reduced model oscillates around the position on which the full model rests. With one pair the curve has left the figure.",
        "panels": [load(z), {"row": 1, "ylabel": CROWN, "ylim": [-0.62, -0.4], "curves": [line(z, n) for n in near]}, {**error, "curves": [line(part, n) for n in near if n in e]}]}
    make_plot.build({"title": "Shallow arch under a held force", "meta": "damping proportional to the mass", "sharex": True, "hover": "x", "labels": "top", "xpad": 0, "styles": look, "tabs": [full, zoom], "max_points": 9001}, OUT / "arch_held_force.html")
    print(f"  leaves 1 % at {leaves:.1f} ms = {leaves / tmu:.2f} T_mu; record {t[-1] / period:.0f} periods; half-step difference known to {half / period:.0f} periods")


def noise():
    y, s = table("white_noise_path.csv.gz"), table("white_noise_spectrum.csv"); e, m = table("white_noise_errors.csv"), table("white_noise_modes.csv")
    own, path = number("white_noise_errors.csv", "own"), int(number("white_noise_errors.csv", "drawn")); t = y["time (ms)"]; period = number("walkthrough.csv", "period")
    three = ["reduced model", "load projected", CONDENSED8]; drawn = ["load projected", CONDENSED8, "reduced model"]; model = np.array(e["model"]); err = {n: e["error"][model == n] for n in three}
    look = {"full model": {"color": "ink", "width": 3.0}, "load projected": {"color": "blue", "width": 1.5}, CONDENSED8: {"color": "orange", "width": 1.5}, "reduced model": {"color": "purple+12", "width": 1.6},
            "impulse of the force": {"color": "green", "width": 1.5}, "full model's own step error": {"color": "grey"}}
    c = t[np.argmax(np.abs(y["full model"]))]; win = [c - 1.5 * period, c + 1.5 * period]; shade = [{"x0": win[0], "x1": win[1]}]; k = (t >= win[0]) & (t <= win[1])
    line = lambda n, v, keep=slice(None), **q: {"name": n, "x": t[keep], "y": v[keep], **q}
    say = "; ".join(f"{n}: {percent(relative_error(y['full model'], y[n]))}" for n in drawn)
    tab1 = {"name": f"path {path}", "xlim": [0, t[-1]], "rows": [0.6, 1.2, 1], "note": f"Path {path} of 20. Relative error over the whole record: {say}.", "panels": [
        {"row": 0, "share": "t", "ylabel": "impulse of the force (N ms)", "windows": shade, "curves": [line("impulse of the force", y["impulse"])]},
        {"row": 1, "share": "t", "ylabel": CROWN, "windows": shade, "curves": [line(n, y[n]) for n in ("full model", *drawn)]},
        {"row": 2, "share": "t", "ylabel": "relative error, running over one master period", "xlabel": "time (ms)", "yscale": "log", "yformat": "percent", "ylim": [1e-4, 0.1], "windows": shade, "curves": [line(n, np.maximum(running_error(t, y["full model"], y[n], period), 1e-7)) for n in drawn]}]}
    tab2 = {"name": "zoom", "xlim": win, "rows": [0.6, 1.2, 1], "note": "Three master periods around the largest displacement. Bottom: each model minus the full model, in micrometres.", "panels": [
        {"row": 0, "share": "z", "ylabel": "impulse of the force (N ms)", "curves": [line("impulse of the force", y["impulse"], k)]},
        {"row": 1, "share": "z", "ylabel": CROWN, "curves": [line(n, y[n], k) for n in ("full model", *drawn)]},
        {"row": 2, "share": "z", "ylabel": "difference from the full model (µm)", "xlabel": "time (ms)", "hlines": [{"y": 0}], "curves": [line(n, 1e3 * (y[n] - y["full model"]), k) for n in drawn]}]}
    marks = {"reduced model": "circle", "load projected": "square", CONDENSED8: "hexagon"}; curves = []
    for i, n in enumerate(marks):
        p = e["path"][model == n].astype(int); x = i + np.linspace(-0.25, 0.25, len(p)); med = float(np.median(err[n]))
        curves += [{"name": n, "line": False, "marker": marks[n], "size": 4.5, "x": x, "y": err[n], "names": [f"path {q}" for q in p]}, {"name": n, "legend": False, "dash": None, "width": 2, "x": [i - 0.34, i + 0.34], "y": [med, med], "names": ["median"] * 2}]
    i = int(np.flatnonzero(e["path"][model == "reduced model"] == path)[0]); x0 = float(np.linspace(-0.25, 0.25, 20)[i]); v0 = float(err["reduced model"][i])
    curves.insert(0, {"name": f"path {path}", "line": False, "legend": False, "marker": "circle", "open": True, "size": 8, "color": "ink", "width": 1.2, "x": [x0], "y": [v0]})
    med = lambda n: percent(float(np.median(err[n])))
    tab3 = {"name": "twenty paths", "note": f"Lines: medians; {'; '.join(f'{n}: {med(n)}' for n in marks)}. Grey: the full model's own step error, {percent(own)}, on one path.", "panels": [
        {"row": 0, "ylabel": "relative error of the crown displacement", "yscale": "log", "yformat": "percent", "ylim": [5e-4, 0.05], "xlim": [-0.6, 2.6], "categories": [{"key": n, "label": n.replace(" ", "\n", 1) if "," not in n else n.replace(", ", "\n")} for n in marks],
         "bands": [{"name": "full model's own step error", "x": [-0.6, 2.6], "hi": [own, own]}], "texts": [{"x": x0, "y": v0, "text": f"path {path}", "color": "ink2", "align": "center", "dy": 24}], "curves": [{k: v for k, v in c.items() if v is not None} for c in curves]}]}
    f = s["frequency (Hz)"]; freq = m["frequency"]; kind = np.array(m["kind"])
    lines = lambda label: [{"x": float(v), "dash": "dotted", **({"label": {"master": "masters", "kept slave": "kept slaves"}[g], "at": "bottom"} if label and v == min(freq[kind == g]) else {})} for v, g in zip(freq, kind)]
    ticks = {"at": [100, 300, 1000, 3000, 10000], "labels": ["100", "300", "1000", "3000", "10 000"]}; names = drawn; low = f <= 1e4; worst = np.nanmax(s["error: reduced model"][low]); high = low & (f >= 5e3)
    power = lambda n: s[n][high].sum() / s["full model"][high].sum() - 1
    axis = {"xscale": "log", "xlim": [50, 20000], "xticks": ticks, "share": "f"}
    tab4 = {"name": "spectrum", "rows": [1.3, 1], "note": f"From 5 to 10 kHz the reduced model has {percent(power('reduced model'))} more power than the full model, the load projected {percent(-power('load projected'))} less. At a single frequency up to 10 kHz the reduced model's error reaches {percent(worst)}. Dotted: natural frequencies.", "panels": [
        {**axis, "row": 0, "ylabel": "power spectral density (mm²/Hz)", "yscale": "log", "ylim": [1e-10, 0.1], "vlines": lines(True), "curves": [{"name": n, "x": f, "y": s[n]} for n in ("full model", *names)]},
        {**axis, "row": 1, "ylabel": "relative error of the density, median", "xlabel": "frequency (Hz)", "yscale": "log", "yformat": "percent", "ylim": [1e-3, 10], "vlines": lines(False),
         "bands": [{"name": "full model's own step error", "x": f, "hi": s["own step error"], "alpha": 0.15}], "curves": [{"name": n, "x": f, "y": s["error: " + n]} for n in names]}]}
    make_plot.build({"title": "Shallow arch under a white-noise force", "meta": "white-noise force at the crown", "labels": "top", "styles": look, "tabs": [tab1, tab2, tab3, tab4], "max_points": 6001, "hover": "x"}, OUT / "arch_white_noise.html",
        js="V.onTab=(id,k)=>{V.data.hover=k===2?undefined:'x'};")                # the twenty paths: the nearest point instead of a cursor
    print(f"  medians {[(n, med(n)) for n in marks]}; own {own}")


# ---------------------------------------------------------------- the drawing: the arch, its loads, the sensor
INK, INK2, INK3, GREEN, GREEN2 = "#e8e8ee", "#a0a0b0", "#6a6a78", "#4fb33c", "#9bcb92"
SPAN, THICKNESS, RISE, CELLS, LAYERS = 1000.0, 10.0, 30.0, 40, 3                  # mm, and the mesh seen from the side (examples/arch/model.jl)


def text(x, y, s, colour=INK, size=15, anchor="middle"): return f'<text x="{x:.1f}" y="{y:.1f}" fill="{colour}" font-size="{size}" text-anchor="{anchor}">{s}</text>'

def arrow(x0, y0, x1, y1, colour, width=1.8, both=False):
    """a straight arrow with its head at the second point, or at both"""
    a, b = np.array([x0, y0], float), np.array([x1, y1], float); t = (b - a) / np.linalg.norm(b - a); w = np.array([-t[1], t[0]]); c = a + 7 * t if both else a; d = b - 7 * t
    head = lambda p, t: "M{:.1f} {:.1f}L{:.1f} {:.1f}L{:.1f} {:.1f}Z".format(*p, *(p - 9 * t + 3.8 * w), *(p - 9 * t - 3.8 * w))
    return f'<path d="M{c[0]:.1f} {c[1]:.1f}L{d[0]:.1f} {d[1]:.1f}" stroke="{colour}" stroke-width="{width}"/><path d="{head(b, t)}{head(a, -t) if both else ""}" fill="{colour}"/>'

def drawing(narrow):
    W, T, left, scale, base, up = (420, 330, 34, 0.352, 212, 6.0) if narrow else (900, 372, 90, 0.72, 236, 4.0); fs = 13 if narrow else 15; out = []
    def point(x, off):
        """a point of the side view: x along the span, off from the midline; heights drawn `up` times larger than lengths"""
        s = RISE * np.pi / SPAN * np.cos(np.pi * x / SPAN); g = np.hypot(1, s); return left + scale * (x - off * s / g), base - scale * up * (RISE * np.sin(np.pi * x / SPAN) + off / g)
    path = lambda P: "M" + "L".join("%.1f %.1f" % p for p in P); X = np.linspace(0, SPAN, 2 * CELLS + 1); h = THICKNESS
    right = left + scale * SPAN; wall, half = (12, 34) if narrow else (20, 52)
    for x0, side in ((left, -1), (right, 1)):                                    # the clamps
        a, b = sorted((x0, x0 + side * wall)); cut = "l" if side < 0 else "r"
        out.append(f'<clipPath id="{cut}"><rect x="{a:.1f}" y="{base - half}" width="{wall}" height="{2 * half}"/></clipPath><g clip-path="url(#{cut})" stroke="{INK3}" stroke-width="1.2">'
                   + "".join(f'<path d="M{a - 2:.1f} {y + wall + 4:.1f}L{b + 2:.1f} {y:.1f}"/>' for y in np.arange(base - half - wall, base + half, 8)) + f'</g><path d="M{x0:.1f} {base - half}V{base + half}" stroke="{INK}" stroke-width="2"/>')
    out.append(f'<path d="M{left:.1f} {base}H{right:.1f}" stroke="{INK3}" stroke-dasharray="3 5"/>')
    out.append(f'<path d="{path([point(x, h / 2) for x in X] + [point(x, -h / 2) for x in X[::-1]])}Z" fill="#4a4d58" stroke="{INK}" stroke-width="1.5"/>')
    out.append('<path d="' + "".join(path([point(x, h * (k / LAYERS - 0.5)) for x in X]) for k in range(1, LAYERS)) + "".join(path([point(x, -h / 2), point(x, h / 2)]) for x in X[2:-1:2]) + '" stroke="#b4b7c4" stroke-width="0.6" opacity="0.6"/>')
    # the loads: three arrows each, pressing on the top face or leaving it
    def load(x, down, colour, length, gap):
        for d in (-gap, 0, gap):
            px, py = point(x, h / 2); px += d; y = point(SPAN * (px - left) / (scale * SPAN), h / 2)[1] - 4
            out.append(arrow(px, y - length, px, y, colour, 2) if down else arrow(px, y, px, y - length, colour, 2))
        return point(x, h / 2)[1] - length
    long, short, gap = (34, 26, 8) if narrow else (52, 36, 12)
    y = load(SPAN / 2, True, GREEN, long, gap)
    if narrow: out += [text(left + scale * 500, y - 28, "crown force p(t): a pulse,", GREEN, fs), text(left + scale * 500, y - 12, "a held force or white noise", GREEN, fs)]
    else: out.append(text(left + scale * 500, y - 16, "crown force p(t): a pulse, a held force or white noise", GREEN, fs))
    for x, down, s in ((SPAN / 4, True, "antisymmetric load"), (3 * SPAN / 4, False, "opposite impact")):
        y = load(x, down, GREEN2, short, gap * 0.8); out.append(text(point(x, 0)[0], y - 13, s, GREEN2, fs - (1 if narrow else 0)))
    # the sensor: the middle of the crown's section
    cx, cy = point(SPAN / 2, 0); r = 3.5 if narrow else 5; tx, ty = (cx + 14, cy + 45) if narrow else (cx + 64, cy + 58)
    out += [f'<path d="M{cx:.1f} {cy:.1f}L{tx + (8 if narrow else -5):.1f} {ty - (13 if narrow else 8):.1f}" stroke="{INK}" stroke-width="1.2"/><circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{INK}" stroke="#07070b" stroke-width="1.5"/>', text(tx, ty, "displacement", INK, fs, "start"), text(tx, ty + fs + 3, "read here", INK, fs, "start")]
    # the dimensions
    bottom = base + half + (18 if narrow else 24); rx = cx - (22 if narrow else 40); ry = point(SPAN * (rx - left) / (scale * SPAN), 0)[1]
    out += [f'<path d="M{rx - 14:.1f} {cy:.1f}H{cx:.1f}" stroke="{INK3}" stroke-width="1" stroke-dasharray="3 3"/>', arrow(rx, base, rx, cy, INK2, 1.2, True), text(rx - 8, (base + cy) / 2 + 12, f"rise {RISE:.0f} mm", INK2, fs, "end"),
            arrow(left, bottom, right, bottom, INK2, 1.2, True), text((left + right) / 2, bottom + fs + 6, f"span {SPAN:,.0f} mm".replace(",", "\u00a0"), INK2, fs)]
    q = 0.885 * SPAN; a, b = np.array(point(q, h / 2)), np.array(point(q, -h / 2)); t = (a - b) / np.linalg.norm(a - b); v = 18 if narrow else 24
    out += [arrow(*(a + v * t), *a, INK2, 1.2), arrow(*(b - v * t), *b, INK2, 1.2), text(b[0] - v * t[0] - (2 if narrow else 4), b[1] - v * t[1] + fs + 1, f"thickness {h:.0f} mm", INK2, fs, "end" if narrow else "middle")]
    out.append(text((left + right) / 2, T - 14, f"side view, heights drawn {up:g} times larger", INK3, fs - 2))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {T}" width="{W}" height="{T}" fill="none" font-family="-apple-system,\'Segoe UI\',Roboto,Helvetica,sans-serif">'
           f'<title>The clamped shallow arch, its loads and the point where the displacement is read</title><rect width="{W}" height="{T}" rx="6" fill="#07070b"/>' + "".join(out) + "</svg>\n")
    f = OUT / f"arch_setup{'_narrow' if narrow else ''}.svg"; f.write_text(svg, encoding="utf8"); print(f"{f}  {len(svg) / 1000:.0f} KB")


if __name__ == "__main__":
    if "--refresh" in sys.argv: refresh(sys.argv[sys.argv.index("--refresh") + 1])
    OUT.mkdir(parents=True, exist_ok=True)
    response(); pairs(); held(); noise(); drawing(False); drawing(True)
