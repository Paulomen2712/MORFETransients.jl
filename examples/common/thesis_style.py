"""thesis_style.py -- THE plot style of the thesis. Every plotting script loads it:

    import sys; sys.path.insert(0, "<thesis>/figures"); from thesis_style import *

It applies figures/thesis.mplstyle and gives the sizes, the colours with their fixed roles, the marker order and the line styles.
Rules (written out in figures/STYLE.md):
- A figure is drawn at its printed size: width TEXTWIDTH (measured: \\the\\textwidth = 455.24 pt = 160.0 mm, A4 with 2.5 cm
  margins), height free; it is included at its natural size (no width=, no \\resizebox). Text 10 pt as the body, ticks and
  legend 9 pt. Two plots that belong together are two panels of one figure.
- Colours in this order: black, red, blue, green; then orange and purple only if needed.
- The category with more members gets the colours, the other one the line styles (solid, dashed, dotted).
- Markers in this order: filled circle, open square, filled triangle, open diamond, cross.
- Fixed roles: full model black; words red; the same build with the load projected blue; reference methods green (static
  condensation solid, plain Galerkin dashed). Chapter 8 (Data-Driven Identification Results): full model black, fit red, its linear
  model blue, ARX green.
- Colour maps of error figures keep their one scale (light is better); the order above is for lines and markers.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
_STYLE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.style.use(os.path.join(_STYLE_DIR, "thesis.mplstyle"))
__all__ = [n for n in ("plt", "matplotlib", "os", "CM", "TEXTWIDTH_PT", "TEXTWIDTH", "TEXTWIDTH_CM", "BLACK", "RED", "BLUE", "GREEN", "ORANGE", "PURPLE", "COLOURS", "GREY", "BAND",
                       "SOLID", "DASHED", "DOTTED", "LINESTYLES", "MARKERS", "marker_kw", "ROLE", "role", "figure", "save")]

CM = 1 / 2.54
TEXTWIDTH_PT = float(os.environ.get("FIG_WIDTH_PT", "455.24"))   # FIG_WIDTH_PT: draw for a narrower box (the example box, see STYLE.md)
TEXTWIDTH = TEXTWIDTH_PT / 72.27          # inches: the figure width of every plot
TEXTWIDTH_CM = TEXTWIDTH / CM             # 16.0 cm

BLACK, RED, BLUE, GREEN, ORANGE, PURPLE = "#000000", "#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD"
COLOURS = [BLACK, RED, BLUE, GREEN, ORANGE, PURPLE]
GREY = "#7F7F7F"; BAND = "#E4E4E4"           # grey: inputs, notes; BAND: the half-step difference

SOLID, DASHED, DOTTED = "-", (0, (5, 2)), (0, (1, 1.5))
LINESTYLES = [SOLID, DASHED, DOTTED]

# markers in the order of how well they are told apart: (marker, filled?)
MARKERS = [("o", True), ("s", False), ("^", True), ("D", False), ("x", True)]
def marker_kw(i, colour, ms=5.0):
    m, filled = MARKERS[i % len(MARKERS)]
    return dict(marker=m, ms=ms, mec=colour, mfc=colour if filled else "white", mew=1.0 if not filled or m == "x" else 0.6)

# fixed roles: key -> (label, colour, line style, marker index)
ROLE = {
    "full":  ("full model", BLACK, SOLID, 0),
    "words": ("words", RED, SOLID, 0),
    "proj":  ("load projected", BLUE, SOLID, 1),
    "sc":    ("static condensation", GREEN, SOLID, 2),
    "gal":   ("plain Galerkin", GREEN, DASHED, 3),
    # Chapter 8 (Data-Driven Identification Results)
    "fit":   ("fitted model", RED, SOLID, 0),
    "lin":   ("its linear model", BLUE, SOLID, 1),
    "arx":   ("ARX", GREEN, SOLID, 2),
}
def role(key, **over):
    lb, c, ls, mi = ROLE[key]
    d = dict(color=c, ls=ls, label=lb); d.update(over); return d

def figure(height_cm, width=TEXTWIDTH):
    """A figure of the text width and the given height (cm)."""
    return plt.figure(figsize=(width, height_cm * CM))

def save(fig, path, header=None, columns=None, rows=None):
    """Write path (.pdf) at its natural size (bbox not tight, so the width stays the text width) and, if given, the CSV twin."""
    tmp = path + ".tmp.pdf"; fig.savefig(tmp, transparent=True, bbox_inches=None); os.replace(tmp, path)
    if columns is not None:
        import csv
        with open(path[:-4] + ".csv", "w", newline="") as fh:
            w = csv.writer(fh)
            if header: w.writerow(["# " + header])
            w.writerow(columns); w.writerows(rows or [])
    print("written", path)
