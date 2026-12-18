#!/usr/bin/env python3
"""figures_hammer_beam.py [--fit earlier|bounded] [--refresh FOLDER...]: rebuilds every plot of tutorials/hammer_beam.html from the files
in tools/specs/hammer_beam/. Viewer code adapted from MORFE.jl's website (MIT licence).

  response.html                        a test record, three sensors: written by examples/hammer_beam/walkthrough.jl
  test_record.html                     the same record at midspan with the linear model, ten milliseconds enlarged, spectrum
  error_by_masters.html                thirty draws: validation loss and test error against the number of masters
  masters_frequency_and_damping.html   frequency and damping of the first master against the amplitude (also used by tower_identification.html)

--fit names the identification that test_record and masters_frequency_and_damping show (the other two figures do not depend on it):
  bounded   thirty draws of a pool of 28 records, masters chosen on the validation records, damping bounded (the default)
  earlier   ten draws of a pool of fourteen records, no bound on the damping: the setting that the package's walkthrough runs
The captions of the page describe the fit "bounded"; with "earlier" the script prints which sentences to change.
--refresh copies the data again from the places in SOURCES, each looked for under every FOLDER given (the folder that holds the runs, the
package's folder). A file that no FOLDER holds stays as it is."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import make_history, make_plot
from thin import pack, pack_x, read_table, render

PAGE = "hammer_beam"; DATA = HERE / "specs" / PAGE; OUT = HERE.parent / "tutorials/assets" / PAGE

# ---- every source in one place: what --refresh reads
RUNS, TWINS = "pc_results_2026-12-05/night3", "one_2026-12-03/thesis/figures/ch08/src"
NEWER = "docs/workorders_2026-12-16/figures_8.2_and_8.4/data"
SOURCES = {
    "walkthrough": "examples/hammer_beam/out/walkthrough/hammer_beam.csv",
    "modes": "laptop_runs_2026-12-08/I0/identified_modes.csv",
    "error_by_masters": f"{TWINS}/hammer_beam_error_by_masters_30_draws.csv",
    "chosen_masters": "pc_results_2026-12-12/id_draws/D_cases.csv",
    "masters_frequency_and_damping": f"{TWINS}/masters_frequency_and_damping.csv",            # both structures, the ten earlier draws
    "earlier": {"test_record": f"{RUNS}/S3_hammer_beam_pair_0.30_0.70_a0.2_d0.5.csv", "noise": f"{RUNS}/S3_hammer_beam_training.csv"},
    "bounded": {"test_record": f"{NEWER}/beam_test_record_draw2.csv", "draws": f"{NEWER}/beam_backbones_30_draws.csv"}}
FITS = {"earlier": {"beam_draws": 10, "record": "the one of median error among ten draws"},
        "bounded": {"beam_draws": 30, "record": "the one of median error among thirty draws"}}
HAMMERS = ("0.31", "0.49", "0.69")                                              # positions along the span, of the load's three rows


# ---- the data files of the site
def refresh(folders):
    def find(rel):
        hit = next((Path(f).expanduser() / rel for f in folders if (Path(f).expanduser() / rel).exists()), None)
        if hit is None: print("not found, kept as it is:", rel)
        return hit
    rows = lambda p: list(csv.DictReader(l for l in open(p, encoding="utf8") if not l.startswith(("#", '"#'))))

    def save(name, head, names, data):
        with open(DATA / name, "w", newline="", encoding="utf8") as f:
            for h in head: f.write(f"# {h}\n")
            w = csv.writer(f, lineterminator="\n"); w.writerow(names)
            w.writerows([[f"{v:.8g}" if isinstance(v, float) else v for v in r] for r in data])
        print(f"{name}: {len(data)} rows, {(DATA / name).stat().st_size / 1000:.0f} KB")
    num = lambda s: 0.0 if s in ("", "NaN") else float(s)
    if p := find(SOURCES["walkthrough"]): (DATA / "hammer_beam.csv").write_bytes(p.read_bytes()); print("hammer_beam.csv copied")
    columns = ["time"] + [f"force at {h} L" for h in HAMMERS] + ["full model", "identified model", "linear model"]

    def record(name, sigma, R, loads, models):
        t = np.array([float(r["time"]) for r in R]); h = np.diff(t, append=2 * t[-1] - t[-2])     # force: impulse over the step
        save(name, [f"noise_std = {sigma:.9g}", "times in ms, forces in N, midspan velocities in m/s"], columns,
             [[float(t[i])] + [num(r[k]) / float(h[i]) for k in loads] + [float(r[k]) for k in models] for i, r in enumerate(R)])
    p, q = find(SOURCES["earlier"]["test_record"]), find(SOURCES["earlier"]["noise"])
    if p and q:
        T = [r for r in rows(q) if r["pool"].startswith("redrawn")]
        record("test_record_earlier.csv", float(np.std([float(r["noisy_A2"]) - float(r["full_model_clean_A2"]) for r in T])), rows(p),
               ["load_dX1_x0.3125", "load_dX2_x0.4875", "load_dX3_x0.6875"], ["full_model_clean_A2_x0.50", "ours_four_masters_A2", "linear_model_all_records_A2"])
    if p := find(SOURCES["bounded"]["test_record"]):
        with open(p, encoding="utf8") as f: sigma = float(f.readline().split("midspan")[1])
        record("test_record_bounded.csv", sigma, rows(p), ["path2", "path3", "path4"], ["full", "ours", "linear"])
    if p := find(SOURCES["modes"]):
        f = sorted({float(r["full_f_Hz"]) for r in rows(p) if r["structure"] == "beam" and r["matched"] == "1"})
        save("modes.csv", ["natural frequencies of the full model that the identified pairs match"], ["frequency_Hz"], [[v] for v in f])
    if p := find(SOURCES["error_by_masters"]):
        save("error_by_masters.csv", ["thirty draws; masters 0 is the linear model"], ["quantity", "draw", "masters", "value"],
             [[r["quantity"], r["draw"], r["m"], float(r["value"])] for r in rows(p) if r["draw"] != "median"])
    if p := find(SOURCES["chosen_masters"]):
        C = [r for r in rows(p) if float(r["noise"]) == 0.01 and r["case"] == "m*, bounded"]; assert len(C) == 30
        save("chosen_masters.csv", ["the number of masters that each draw's validation records choose"], ["draw", "masters"], [[r["draw"], r["m_used"]] for r in C])
    if p := find(SOURCES["masters_frequency_and_damping"]):
        R = rows(p); keep = lambda r: r["series"] != "median" and "rates of the reduced" not in r["series"]
        short = lambda s: "largest trained" if s.startswith("largest") else "full model" if s.startswith("full model") else s
        R = [[r["structure"], short(r["series"]), r["quantity"], float(r["amplitude"]), num(r["value"])] for r in R if keep(r)]
        names = ["structure", "series", "quantity", "amplitude", "value"]; beam = lambda r: r[0] == "beam" and (r[1].startswith("draw") or r[1] == "largest trained")
        head = ["amplitudes: beam in m/s at 0.25 of the span, tower in mm of tip drift of the model as computed"]
        save("masters_common.csv", head, names, [r for r in R if not beam(r)]); save("masters_beam_earlier.csv", head, names, [r for r in R if beam(r)])
    if p := find(SOURCES["bounded"]["draws"]):
        R = rows(p); atr = float(np.median([float(v) for v in {r["draw"]: r["a_train"] for r in R}.values()]))
        save("masters_beam_bounded.csv", ["as masters_beam_earlier.csv, thirty draws"], ["structure", "series", "quantity", "amplitude", "value"],
             [["beam", "largest trained", "amplitude", atr, 0.0]] + [["beam", f"draw {r['draw']}", q, float(r["a"]), float(r[q])] for q in ("fHz", "damping_ratio") for r in R])


def write(name, data):
    render(data, OUT / f"{name}.html", data["title"])


def short_spec(name, spec):
    (DATA / f"{name}.spec.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf8"); return spec


# ---- the figures
def response():
    info, c = read_table(DATA / "hammer_beam.csv"); T = float(info["period"]); n = [1, 2, 3]
    place = {1: "0.25", 2: "0.5", 3: "0.7"}; new = {f"sensor {i}": f"sensor at {place[i]} L" for i in n}
    joined = lambda m: np.concatenate([c[f"{m}: sensor {i}"] for i in n])
    joint = make_history.relative_error(joined("measured"), joined("identified model")); print(f"response, three sensors together, against the noisy readings: {joint:.4f}")
    spec = short_spec("response", {"csv": "hammer_beam.csv", "title": "Hammer beam: two impacts, test record", "meta": "",
        "rename": {**new, **{f"hammer {i}": f"hammer at {h} L" for i, h in enumerate(HAMMERS, 1)}}, "load_height": 0.5,
        "output_labels": {v: "velocity (m/s)" for v in new.values()}, "period_name": "one period of mode 1",
        "zoom": [0, round(2 * T, 2)], "zoom_name": "impacts",
        "note": f"The three sensors together: {make_history.percent(joint)}."})
    data = make_history.data_of(spec, DATA)
    for v in data["tabs"][1]["items"]: v["name"] = v["name"].replace("sensor at", "sensor")   # so that the buttons stay on one line
    write("response", data)


def psd(y, dt):
    """one-sided periodogram with a Hann window over the whole record; dt in ms, (m/s)²/Hz"""
    w = np.hanning(len(y)); Y = np.fft.rfft((y - y.mean()) * w); p = 2 * np.abs(Y) ** 2 * dt * 1e-3 / np.sum(w ** 2); p[0] /= 2
    return np.fft.rfftfreq(len(y), dt * 1e-3), p


def test_record(fit):
    info, c = read_table(DATA / f"test_record_{fit}.csv"); t = c["time"]; dt = t[1] - t[0]; T = float(read_table(DATA / "hammer_beam.csv")[0]["period"])
    names = ("full model", "identified model", "linear model")
    spec = {"title": "Hammer beam: midspan velocity on a test record", "meta": "test record, two impacts", "t": t, "xlabel": "time (ms)",
        "loads": [{"name": f"hammer at {h} L", "label": "force (N)", "y": c[f"force at {h} L"]} for h in HAMMERS],
        "outputs": [{"name": "midspan velocity", "label": "midspan velocity (m/s)", "models": {k: c[k] for k in names}}],
        "period": T, "period_name": "one period of mode 1", "zoom": [10, 20], "zoom_name": "10 to 20 ms", "load_height": 0.5,
        "styles": {"linear model": {"color": "blue", "dash": "dashed", "width": 1.5}},
        "note": f"The identified model has four masters. It is {FITS[fit]['record']}."}
    spec["loads"] = [l for l in spec["loads"] if np.any(l["y"])]
    data = make_history.data_of(spec); print(f"test_record ({fit}):", {k: f"{v:.4f}" for k, v in make_history.errors_of(spec)["midspan velocity"].items()})
    time_note = data.pop("note"); views = data["tabs"][0]["items"]
    for v in views: v["note"] = time_note
    for p in data["panels"]: p["show"] = {"view": [0, 1]}
    # the spectrum, in a tab of its own
    noise = float(info["noise_std"]) ** 2 * 2 * dt * 1e-3; top = 0; curves = []; F = 1400; bottom = noise / 300
    for k in names:
        f, p = psd(c[k], dt); on = (f > 0) & (f <= F)
        if not curves: data["arrays"].append(pack_x(f[on])); x = len(data["arrays"]) - 1
        curves.append({"name": k, "x": x, "y": pack(p[on], log=True)}); top = max(top, p[on].max())
        print(f"  first peak of the spectrum, {k}: {p[(f > 60) & (f < 110)].max():.3g}")
    views.append({"name": "spectrum", "note": "Power spectral density of the midspan velocity over the whole record. Grey: below the sensor noise of 1 % of the signal. "
                  "Dotted: natural frequencies of the beam at small amplitude."})
    data["panels"].append({"row": 0, "h": 1, "show": {"view": 2}, "xlabel": "frequency (Hz)", "ylabel": "power spectral density of the midspan velocity ((m/s)²/Hz)",
        "yscale": "log", "xlim": [0, F], "ylim": [bottom, top * 5], "curves": curves,
        "bands": [{"x": [0, F], "hi": [noise, noise], "color": "grey", "alpha": 0.2, "fit": False}],
        "texts": [{"fx": 0.012, "y": noise / 12, "text": "sensor noise, 1 %", "color": "ink2"}],
        "vlines": [{"x": float(v), "dash": "dotted", "color": "ink3"} for v in np.atleast_1d(read_table(DATA / "modes.csv")[1]["frequency_Hz"])]})
    write("test_record", data)


def error_by_masters():
    _, c = read_table(DATA / "error_by_masters.csv"); q, d, m, v = np.array(c["quantity"]), c["draw"], c["masters"], c["value"]
    chosen = read_table(DATA / "chosen_masters.csv")[1]["masters"]; count = {k: int(np.sum(chosen == k)) for k in (3, 4, 5, 6)}; assert sum(count.values()) == 30
    rng = np.random.default_rng(8); cols = [0, 3, 4, 5, 6]; panels = []
    for k, (key, title, short, label) in enumerate([("val_loss", "validation records", "validation", "loss"),
            ("median_i", "stored tests", "stored tests", "error"), ("median_ii", "pool records", "pool records", "error")]):
        one = {"linear": ([], [], []), "identified": ([], [], [])}; med = {}
        for i, j in enumerate(cols):
            on = np.flatnonzero((q == key) & (m == j)); w = one["identified" if j else "linear"]
            w[0].extend((i + rng.uniform(-0.25, 0.25, len(on))).round(3).tolist()); w[1].extend(v[on].tolist()); w[2].extend(f"draw {int(u)}" for u in d[on])
            if len(on) >= 15: med[i] = float(np.median(v[on]))                   # six masters exist in two draws only: no median
        print("error_by_masters,", title, "medians:", {cols[i]: f"{u:.3g}" for i, u in med.items()})
        cat = ["0"] + [f"{j}\n({count[j]})" if key == "val_loss" else str(j) for j in cols[1:]]
        ident = [i for i in med if i]
        panels.append({"row": 0, "col": k, "title": title, "short": short, "ylabel": label, "yscale": "log", "categories": cat, "ylim": [5e-5, 2] if k == 0 else [2e-3, 1.2],
            "xlabel": "number of masters (draws)" if key == "val_loss" else "number of masters",
            "hlines": [{"y": med[0], "color": "blue", "dash": "solid"}],
            "curves": [{"name": "linear model, one draw", "x": one["linear"][0], "y": one["linear"][1], "names": one["linear"][2], "line": False, "marker": "square", "open": True, "size": 3, "color": "blue+25"},
                       {"name": "identified model, one draw", "x": one["identified"][0], "y": one["identified"][1], "names": one["identified"][2], "line": False, "marker": "circle", "size": 2.6, "color": "purple+25"},
                       {"name": "linear model, median", "x": [0], "y": [med[0]], "marker": "square", "size": 7, "color": "blue", "width": 1.6},
                       {"name": "identified model, median", "x": ident, "y": [med[i] for i in ident], "marker": "circle", "size": 7, "color": "purple", "width": 2.2}]})
    data = make_plot.data_of(short_spec("error_by_masters", {"title": "Hammer beam: error against the number of masters", "meta": "thirty draws of the records", "labels": "top", "cols": [1.2, 1, 1],
        "note": "Number of masters 0: the linear model. Loss: the squared relative error on the validation records. Error: relative. Pool records: those of the pool that the draw neither trains nor validates on. One draw fixes the noise and which records train and which validate. Six masters exist in two draws only, so they have no median.", "panels": panels}))
    write("error_by_masters", data)


def masters_frequency_and_damping(fit):
    S = {}
    for name in ("masters_common.csv", f"masters_beam_{fit}.csv"):
        _, c = read_table(DATA / name)
        for st, s, q, a, v in zip(c["structure"], c["series"], c["quantity"], c["amplitude"], c["value"]): S.setdefault((st, s, q), []).append((a, v))
    S = {k: np.array(v) for k, v in S.items()}; largest = {st: float(S[st, "largest trained", "amplitude"][0, 0]) for st in ("beam", "tower")}
    computed = "computed from the equations"; draws = {"beam": FITS[fit]["beam_draws"], "tower": 10}; wide = fit == "earlier"; X = np.linspace(0, 1.2, 121)
    linear = {st: (lambda v: v[np.argmin(v[:, 0]), 1])(S[st, "computed from the model", "fHz"]) for st in ("beam", "tower")}
    both, alone = {}, {"beam": {}, "tower": {}}
    for st in ("beam", "tower"):
        dash = {} if st == "beam" else {"dash": "dashed"}
        for q in ("fHz", "damping_ratio"):
            value = lambda v: (v / linear[st] - 1) * 100 if q == "fHz" else v
            at = lambda s: (S[st, s, q][:, 0] / largest[st], value(S[st, s, q][:, 1]))
            N = draws[st]; D = np.array([np.interp(X, *at(f"draw {d}"), right=np.nan) for d in range(1, N + 1)]); n = np.sum(np.isfinite(D), axis=0)
            cut = N // 10; on = n >= 8 * cut; sort = np.sort(D, axis=0); lo, hi = sort[cut], np.array([sort[max(n[i] - 1 - cut, 0), i] for i in range(len(X))])
            mid = np.nanmedian(np.where(on, D, 0), axis=0)                      # the median of the draws that reach the amplitude
            if q == "damping_ratio":
                low = np.nanmin(D[:, X <= 1], axis=1); print(f"masters, {st} ({fit}, {N} draws): {np.sum(low < 0)} draws below zero damping in the trained range, lowest {low.min():.4f}")
            tag = {"tag": st}; x = X[on]
            band = {"name": "eight draws in ten", "x": x, "lo": lo[on], "hi": hi[on], "color": "purple", "alpha": 0.22, "fit": False}
            main = [{"name": computed, "x": at("computed from the model")[0], "y": at("computed from the model")[1], "color": "blue", "width": 1.8, **dash, **tag},
                    {"name": "full model, free decays", "x": at("full model")[0], "y": at("full model")[1], "line": False, "marker": "circle", "size": 3, "color": "ink", "open": st == "tower", **tag}]
            med = {"name": "identified model, median", "x": x, "y": mid[on], "color": "purple+12", "width": 2.6, **dash, **tag}
            single = [{"name": "identified model, one draw", "x": at(f"draw {d}")[0], "y": at(f"draw {d}")[1], "color": "purple+30", "width": 0.9, "alpha": 0.75, "tag": f"draw {d}"} for d in range(1, N + 1)]
            for c in [med] + main + single: c["names"] = [c.pop("tag")] * len(c["x"])      # beam, tower or the draw, for the hover
            both.setdefault(q, {"curves": [], "bands": []}); both[q]["bands"].append(band); both[q]["curves"] += [med] + main if st == "beam" else [main[1], med, main[0]]
            alone[st][q] = {"curves": single + [med] + main, "bands": [band]}
    vertical = {"x": 1, "dash": "dotted", "color": "ink3"}

    def two(content, texts, f_lim, z_lim):
        pan = []
        for k, (q, title, label, lim) in enumerate([("fHz", "frequency", "change of the frequency (%)", f_lim), ("damping_ratio", "damping", "damping ratio", z_lim)]):
            pan.append({"row": 0, "col": k, "short": title, "ylabel": label, "xlabel": "amplitude / largest trained amplitude", "xlim": [0, 1.2], "ylim": lim,
                        "xticks": {"at": [0, 0.25, 0.5, 0.75, 1], "labels": ["0", "0.25", "0.5", "0.75", "1"]}, "vlines": [vertical], "texts": texts[k], **content[q]})
        return pan
    say = lambda x, y, s, al="right": {"x": x, "y": y, "text": s, "color": "ink", "align": al}
    band = "The band leaves out the lowest and the highest tenth of the draws. Its steps are where single draws end."
    data = make_plot.data_of({"title": "What the first master learns: frequency and damping against the amplitude", "meta": "first master", "labels": "top",
        "styles": {"identified model, median": {"color": "purple+12", "width": 2.6}, "identified model, one draw": {"color": "purple+30", "width": 0.9}},
        "tabs": [{"name": "beam and tower", "note": f"Solid lines and filled points: the beam. Dashed lines and open points: the tower. {band}",
                  "panels": two(both, [[say(0.80, 4.6, "beam") if wide else say(1.12, 3.7, "beam"), say(1.15, -0.55, "tower")], [say(0.74, 0.037, "tower"), say(0.93, 0.0145, "beam")]], [-1.5, 7] if wide else [-1, 4.2], [-0.012, 0.062] if wide else [0, 0.062])},
                 {"name": "beam", "note": f"{draws['beam']} draws. {band}", "panels": two(alone["beam"], [[], []], [-3.5, 12] if wide else [-2, 5.5], [-0.035, 0.02] if wide else [0, 0.025])},
                 {"name": "tower", "note": f"{draws['tower']} draws; nine of them nearly coincide.", "panels": two(alone["tower"], [[], []], [-1.5, 1.5], [0, 0.062])}]})
    print(f"  largest trained amplitude: beam {largest['beam']:.3f} m/s, tower {largest['tower']:.2f} mm; linear frequencies {linear}")
    write("masters_frequency_and_damping", data)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--fit", choices=list(FITS), default="bounded"); a.add_argument("--refresh", nargs="+", metavar="FOLDER"); a = a.parse_args()
    DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    if a.refresh: refresh(a.refresh)
    response(); test_record(a.fit); error_by_masters(); masters_frequency_and_damping(a.fit)
    if a.fit == "earlier":
        print("Sentences to change in hammer_beam.html: the captions of test_record and masters_frequency_and_damping, the paragraph below the latter, "
              "and figures 4 and 7 in \"How many masters?\". In tower_identification.html: the caption of the same figure.")
