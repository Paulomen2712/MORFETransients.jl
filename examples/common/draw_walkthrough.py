"""draw_walkthrough.py <record.csv>: the plots of one walkthrough, from the CSV that Walkthrough.jl's write_record wrote.
Three PDFs (and PNGs to look at) beside the CSV, in the plot style of the thesis (thesis_style.py):
  <record>_load       the loads against time
  <record>_response   each readout of every model against time: the whole record, and beside it the zoom
  <record>_error      each model's largest error in every window of one period, over the rms of the reference
The reference is the full model, or the measured sensor in the identification examples. Colours: reference black, the reduced model
red, the load projected blue, the identified model red. A CSV written before the labels were made one vocabulary names the reduced
model "words" and the identified model "fitted model"; the legends show them as "reduced model" and "identified model" (SHOWN)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thesis_style import *

path = sys.argv[1]; stem = path[:-4]; info = {}
with open(path, encoding="utf8") as f:
    lines = f.read().splitlines()
while lines[0].startswith("#"):
    k, v = lines.pop(0)[1:].split("=", 1); info[k.strip()] = v.strip()
names = lines[0].split(","); data = np.array([[float(x) for x in l.split(",")] for l in lines[1:]])
t = data[:, 0]; loads = {n[6:]: data[:, i] for i, n in enumerate(names) if n.startswith("load: ")}
models = {}                                            # readout -> model -> history
for i, n in enumerate(names):
    if i and not n.startswith("load: "):
        m, r = n.split(": ", 1); models.setdefault(r, {})[m] = data[:, i]
LOOK = {"full model": dict(color=BLACK, lw=1.5), "measured": dict(color=BLACK, lw=1.5), "reduced model": dict(color=RED, lw=1.0),
        "identified model": dict(color=RED, lw=1.0), "load projected": dict(color=BLUE, lw=1.0),
        "words": dict(color=RED, lw=1.0), "fitted model": dict(color=RED, lw=1.0)}             # the last two: the older CSVs' names
SHOWN = {"words": "reduced model", "fitted model": "identified model"}     # legend text only
REF = "measured" if "measured" in next(iter(models.values())) else "full model"
ORDER = [REF, "load projected", "reduced model", "identified model", "words", "fitted model"]
period = float(info["period"]); T = info["time_label"]; units = info["response_label"].split(" | ")
if "zoom" in info:
    z0, z1 = map(float, info["zoom"].split())
else:                                                  # one period around the largest response of the first readout
    c = t[np.argmax(np.abs(next(iter(models.values()))[REF]))]; z0, z1 = max(t[0], c - period), min(t[-1], c + period)

def scaled(top, label):                                # small and large numbers: the power of ten goes into the axis label
    e = 0 if 1e-2 <= top < 1e4 else int(np.floor(np.log10(max(top, 1e-300))))
    return 10.0 ** -e, label if e == 0 else f"{label}\n($\\mathdefault{{10^{{{e}}}}}$)"

def done(fig, what):
    save(fig, f"{stem}_{what}.pdf"); fig.savefig(f"{stem}_{what}.png", dpi=200, facecolor="white"); plt.close(fig)

fig = figure(5.5); a = fig.add_axes([0.12, 0.2, 0.845, 0.64])
factor, label = scaled(max(np.abs(y).max() for y in loads.values()), info["load_label"])
for (n, y), c in zip(loads.items(), [GREY, ORANGE, PURPLE, GREEN]):
    a.plot(t, factor * y, color=c, lw=0.9, label=n)
a.set_xlim(t[0], t[-1]); a.set_xlabel(T); a.set_ylabel(label); a.set_title(info["title"], loc="left")
if len(loads) > 1: a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=4)
done(fig, "load")

n = len(models); fig = figure(2.2 + 4.6 * n); ax = fig.subplots(n, 2, squeeze=False, gridspec_kw=dict(width_ratios=[1.6, 1]))
fig.subplots_adjust(left=0.12, right=0.965, top=1 - 1.35 / (2.2 + 4.6 * n), bottom=1.2 / (2.2 + 4.6 * n), wspace=0.3, hspace=0.25)
for i, (r, M) in enumerate(models.items()):
    factor, label = scaled(np.abs(M[REF]).max(), units[min(i, len(units) - 1)])
    for j, (x0, x1) in enumerate([(t[0], t[-1]), (z0, z1)]):
        k = (t >= x0) & (t <= x1)
        for m in ORDER:
            if m in M: ax[i, j].plot(t[k], factor * M[m][k], label=SHOWN.get(m, m), **LOOK[m])
        ax[i, j].set_xlim(x0, x1); ax[i, j].tick_params(labelbottom=i == n - 1)
    top = max(factor * np.abs(M[REF]).max() * 1.15, 1e-300); ax[i, 0].set_ylim(-top, top)
    ax[i, 0].axvspan(z0, z1, color=BAND, zorder=0, lw=0); ax[i, 0].set_ylabel(label); ax[i, 0].set_title(r, loc="left")
    ax[i, 1].set_title("zoom", loc="left")
for j in (0, 1): ax[-1, j].set_xlabel(T)
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
done(fig, "response")

fig = figure(2.0 + 3.6 * n); ax = fig.subplots(n, 1, squeeze=False, sharex=True)[:, 0]
fig.subplots_adjust(left=0.12, right=0.965, top=1 - 1.35 / (2.0 + 3.6 * n), bottom=1.2 / (2.0 + 3.6 * n), hspace=0.3)
edges = np.arange(t[0], t[-1] + period, period); edges = edges[edges < t[-1] - 0.01 * period]
for a, (r, M) in zip(ax, models.items()):
    rms = np.sqrt(np.mean(M[REF] ** 2)); seen = []
    for m in ORDER[1:]:
        if m not in M: continue
        e = np.abs(M[m] - M[REF]) / rms; y = [np.nanmax(e[(t >= s) & (t < s + period)]) for s in edges]
        seen += [v for v in y if v > 0]
        a.stairs(y, np.append(edges, min(edges[-1] + period, t[-1])), baseline=None, label=SHOWN.get(m, m), color=LOOK[m]["color"], lw=1.2)
    a.set_yscale("log"); a.yaxis.set_minor_formatter(plt.NullFormatter())
    if seen: a.set_ylim(10.0 ** np.floor(np.log10(min(seen))), 10.0 ** np.ceil(np.log10(max(seen)) + 1e-9))      # whole decades
    a.set_title(r, loc="left"); a.set_ylabel("largest error\nin a period / rms"); a.set_xlim(t[0], t[-1])
ax[-1].set_xlabel(T); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
done(fig, "error")
