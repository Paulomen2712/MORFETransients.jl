"""make_schematic.py: one self-contained page with a structure that has no mesh, drawn and moving, beside its loads and its response over time.
Viewer code adapted from MORFE.jl's website (MIT licence).

  build(out, title, label, scene, time, series, panels, buttons, loads, note, start, seconds, axis, unit, digits)
     scene     {"kind": "masses", "car", "swimmer" or "chain", ...}: the drawing of schematic_template.html and its sizes
     time      [first, last] time of the record; every series is evenly spaced between the two
     series    {name: values}; the names of the full model's series start with "full", those of the other model with "other"
     panels    [(label, [(series, colour, width), ...], optional)]; an optional panel is left out on a phone
     buttons   {"full": name, "other": name}; loads [(colour, name), ...]
     start     the time shown before anybody presses play; seconds: how long the whole record plays
The numbers are stored with 16 bits. Nothing is computed here: the page shows the series it is given."""
import json
from pathlib import Path
import numpy as np
from make_mesh import shorts
from thin import LIMIT_KB, check_text

HERE = Path(__file__).resolve().parent
COLOURS = {"full": "#e8e8ee", "other": "#a26cbb"}                                # the site's ink, and its purple 12 % towards white


def build(out, title, label, scene, time, series, panels, buttons, loads, note, start, seconds, axis, unit, digits=2):
    stored = {}
    for k, v in series.items(): y, step = shorts(v); stored[k] = dict(y=y, step=step)
    named = [["full", buttons["full"], COLOURS["full"]], ["other", buttons["other"], COLOURS["other"]], ["both", "both", ""]]
    d = dict(scene=scene, time=[float(t) for t in time], series=stored, panels=[dict(label=l, curves=[list(c) for c in cs], optional=o) for l, cs, o in panels],
             buttons=named, loads=loads, note=note, start=float((start - time[0]) / (time[1] - time[0])), seconds=seconds, axis=axis, unit=unit, digits=digits)
    bad = check_text([title, label, note, axis, *buttons.values(), *(n for _, n in loads), *(p["label"] for p in d["panels"])])
    if bad: raise SystemExit(f"{out}: words that a figure must not use: {bad}")
    s = (HERE / "schematic_template.html").read_text(encoding="utf8")
    s = s.replace("@@TITLE@@", title).replace("@@LABEL@@", label).replace("@@DATA@@", json.dumps(d, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    kb = len(s.encode()) / 1000
    if kb > LIMIT_KB: raise SystemExit(f"{out}: {kb:.0f} KB is over the limit of {LIMIT_KB} KB")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(s, encoding="utf8"); print(f"{out}  {kb:.0f} KB")
