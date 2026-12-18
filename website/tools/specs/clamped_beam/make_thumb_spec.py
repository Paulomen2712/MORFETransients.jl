#!/usr/bin/env python3
"""make_thumb_spec.py CSV OUT.json: the card picture's spec of the clamped beam, from the walkthrough's CSV
(examples/clamped_beam/out/walkthrough/clamped_beam.csv). Above, the displacement at midspan: the full model wide and pale, the
reduced model on it; below, the hammer's force. Then: python make_thumb.py OUT.json ../tutorials/assets/clamped_beam/thumb.svg"""
import csv, json, sys

rows = [r for r in csv.reader(l for l in open(sys.argv[1]) if not l.startswith("#"))]
head, data = rows[0], [[float(x) for x in r] for r in rows[1:] if r]
col = lambda name: [r[head.index(name)] for r in data]
pick = lambda prefix: next(n for n in head if n.startswith(prefix))
t = col("time")
load, full = col(pick("load")), col(pick("full model"))
reduced = col(pick("reduced model") if any(n.startswith("reduced model") for n in head) else pick("words"))
n = len(t) * 2 // 5                                                    # the first two fifths of the record
pts = lambda y: [[t[i], y[i]] for i in range(n)]
lo, hi = min(min(full[:n]), min(reduced[:n])), max(max(full[:n]), max(reduced[:n]))
pad = 0.08 * (hi - lo)
spec = {"title": "A clamped beam struck by a hammer",
        "desc": "Below, the hammer's force. Above, the displacement at midspan: the reduced model lies on the full model.",
        "frames": {"a": {"x": [t[0], t[n - 1]], "y": [lo - pad, hi + pad], "box": [0, 46, 400, 148]},
                   "b": {"x": [t[0], t[n - 1]], "y": [0, 1.1 * max(load[:n])], "box": [0, 160, 400, 225]}},
        "items": [{"kind": "area", "points": [[t[0], 0]] + pts(load) + [[t[n - 1], 0]], "colour": "green", "opacity": 0.25, "frame": "b"},
                  {"kind": "line", "points": pts(load), "colour": "green", "width": 2, "frame": "b"},
                  {"kind": "line", "points": pts(full), "colour": "ink", "width": 6.5, "frame": "a"},
                  {"kind": "line", "points": pts(reduced), "colour": "purple", "width": 3, "frame": "a"}]}
json.dump(spec, open(sys.argv[2], "w"))
