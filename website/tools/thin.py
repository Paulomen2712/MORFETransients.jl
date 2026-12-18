"""thin.py: what the figure generators share: thinning, compact storage, CSV reading and the page itself.
Viewer code adapted from MORFE.jl's website (MIT licence).

  thin_indices(x, ys, n)          indices of at most n samples: first, last, and the minimum and maximum of every curve in every bucket,
                                  so that peaks survive; the curves of `ys` share the indices, so their values at one time stay comparable
  pack(y, log=False)              one array for the page: a short list, a constant, or 16-bit steps in base64 (error < 1e-5 of the range)
  pack_x(x, idx)                  the abscissa; exact sample numbers if it is uniform, else 32-bit floats
  read_table(path)                a CSV with '#' comment lines -> (info, {column: numpy array or list of str})
  render(data, out, title, ...)   writes the self-contained page; fails if it is over the size limit
"""
from vocabulary import polish
import base64, csv, json, math, os, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LIMIT_KB = 500
BAD_WORDS = r"\b(words?|word series|letters?|kernels?|charts?|gates?)\b"


def _roots():
    """Places a spec may name: ${WORK} the folder that holds website_site, ${FIGURES} the thesis's figures folder, ${NAME} any environment
    variable. tools/paths.json (optional, a flat object) overrides them."""
    roots = {"WORK": str(HERE.parent.parent), "SITE": str(HERE.parent)}
    roots.update({k: v for k, v in os.environ.items() if k in ("FIGURES", "STORE", "DATA")})
    f = HERE / "paths.json"
    if f.exists():
        roots.update(json.loads(f.read_text(encoding="utf8")))
    roots.setdefault("STORE", roots["WORK"] + "/store")
    roots.setdefault("DATA", roots["WORK"] + "/data")
    return roots


def resolve(path, base=None):
    s = re.sub(r"\$\{(\w+)\}", lambda m: _roots()[m[1]] if m[1] in _roots() else _missing(m[1]), str(path))
    p = Path(s).expanduser()
    return p if p.is_absolute() else (Path(base) if base else Path.cwd()) / p


def _missing(name):
    raise SystemExit(f"the spec uses ${{{name}}}: set the environment variable {name} or put it in {HERE / 'paths.json'}")


# ---------------------------------------------------------------- thinning
def thin_indices(x, ys, n=4000):
    N = len(x)
    if N <= n:
        return np.arange(N)
    ys = [np.asarray(y, float) for y in ys]

    def pick(buckets):
        edges = np.unique(np.linspace(0, N, buckets + 1).astype(int))
        out = [np.array([0, N - 1])]
        for y in ys:
            lo, hi = np.where(np.isfinite(y), y, np.inf), np.where(np.isfinite(y), y, -np.inf)
            mn, mx = np.minimum.reduceat(lo, edges[:-1]), np.maximum.reduceat(hi, edges[:-1])
            w = np.repeat(np.arange(len(edges) - 1), np.diff(edges))
            for hit in (lo == mn[w], hi == mx[w]):      # the first sample of each bucket that reaches its extreme
                k = np.flatnonzero(hit)
                out.append(k[np.unique(w[k], return_index=True)[1]])
        return np.unique(np.concatenate(out))
    a, b = 1, n                                        # the largest number of buckets whose union of samples fits
    while a < b:
        m = (a + b + 1) // 2
        if len(pick(m)) <= n: a = m
        else: b = m - 1
    return pick(a)


def thin_with_window(x, ys, n=4000, window=None, share=0.4):
    """As thin_indices, but a zoom window gets its own share of the samples, so that the zoom is as sharp as the full record."""
    x = np.asarray(x, float)
    if len(x) <= n or window is None:
        return thin_indices(x, ys, n)
    a, b = np.searchsorted(x, window[0], "left"), np.searchsorted(x, window[1], "right")
    a, b = max(0, a - 1), min(len(x), b + 1)
    inside = b - a
    m = int(min(inside, max(share * n, n * inside / len(x))))
    zoom = a + thin_indices(x[a:b], [np.asarray(y)[a:b] for y in ys], m)
    out = np.unique(np.concatenate([thin_indices(x, ys, n - len(zoom)), zoom]))
    return out


# ---------------------------------------------------------------- storage
def _num(v, digits=7):
    if v is None or not math.isfinite(v):
        return None
    return int(v) if v == int(v) and abs(v) < 1e15 else float(f"{v:.{digits}g}")


def _b64(a):
    return base64.b64encode(a.tobytes()).decode()


def pack(y, log=False):
    """16-bit steps when that is smaller than the numbers; `log` for curves drawn on a log axis (the steps are then in log10)."""
    y = np.asarray(y, float)
    ok = np.isfinite(y) & ((y > 0) if log else True)
    if len(y) <= 60 or not ok.any():
        return [_num(v) for v in y]
    v = np.log10(y, where=ok, out=np.full(len(y), np.nan)) if log else y
    lo, hi = float(v[ok].min()), float(v[ok].max())
    if lo == hi and ok.all():
        return {"c": float(y[0]), "n": len(y)}
    if hi == lo: hi = lo + 1.0
    s = (hi - lo) / 65000
    u = np.full(len(y), 65535, dtype="<u2"); u[ok] = np.round((v[ok] - lo) / s).astype("<u2")
    o = lo
    if not log and lo < 0 < hi:                        # zero stays exactly zero
        o = -round(-lo / s) * s; u[ok] = np.clip(np.round((v[ok] - o) / s), 0, 65534).astype("<u2")
    back = o + s * u[ok].astype(float)
    worst = np.abs(back - v[ok]).max() / (hi - lo)
    if worst > 1e-4:
        raise SystemExit(f"16-bit storage loses {worst:.1e} of a curve's range")
    if log and np.abs(10 ** back - y[ok]).max() > 5e-5 * (y[ok].max() - y[ok].min()):
        return {"f": _b64(np.where(ok, y, np.nan).astype("<f4"))}      # many decades: 32-bit floats keep the large values exact
    out = {"q": _b64(u), "o": o, "s": s}
    if log: out["l"] = 1
    return out


def pack_x(x, idx=None):
    x = np.asarray(x, float); idx = np.arange(len(x)) if idx is None else np.asarray(idx)
    h = (x[-1] - x[0]) / max(1, len(x) - 1)
    if len(idx) > 60 and h > 0 and np.abs(x - (x[0] + h * np.arange(len(x)))).max() < 0.02 * h:
        step = np.diff(idx, prepend=0)
        if (step == 1).sum() >= len(step) - 1 and idx[0] == 0:
            return {"o": float(x[0]), "s": float(h), "n": len(idx)}
        if step.max() < 65536:
            return {"i": _b64(step.astype("<u2")), "o": float(x[0]), "s": float(h)}
    if len(idx) > 60:
        return {"f": _b64(x[idx].astype("<f4"))}
    return [_num(v, 9) for v in x[idx]]


# ---------------------------------------------------------------- tables
_cache = {}


OLDER_NAMES = {"words": "reduced model", "fitted model": "identified model"}   # the walkthroughs' CSVs written before one vocabulary


def current_name(name):
    """"words: tip" -> "reduced model: tip", "fitted model: x" -> "identified model: x"; any other column name unchanged"""
    model, sep, rest = name.partition(": ")
    return OLDER_NAMES[model] + sep + rest if sep and model in OLDER_NAMES else name


def read_table(path):
    path = str(path)
    if path in _cache: return _cache[path]
    info, n = {}, 0
    with open(path, encoding="utf8", newline="") as f:
        for l in f:
            if not l.lstrip('"').startswith("#"): break
            n += 1; k, e, v = l.strip().strip('"')[1:].partition("=")
            if e: info[k.strip()] = v.strip()
    with open(path, encoding="utf8", newline="") as f:
        for _ in range(n): f.readline()
        names = [current_name(n) for n in next(csv.reader(f))]; rest = f.read()
    try:                                               # all numbers: the fast way
        a = np.loadtxt(rest.splitlines(), delimiter=",", ndmin=2); cols = {k: a[:, i] for i, k in enumerate(names)}
    except ValueError:
        rows = [r for r in csv.reader(rest.splitlines()) if r and not r[0].startswith("#")]; cols = {}
        for i, k in enumerate(names):
            c = [r[i] if i < len(r) else "" for r in rows]
            try: cols[k] = np.array([float(v) if v.strip() else np.nan for v in c])
            except ValueError: cols[k] = c
    _cache[path] = (info, cols)
    return info, cols


# ---------------------------------------------------------------- the page
def check_text(data):
    """The words a figure must not use. Returns the offending texts."""
    bad = []

    def walk(v):
        if isinstance(v, dict):
            for k, w in v.items():
                if k not in ("q", "i", "f", "color", "share", "show", "id", "dash", "marker"): walk(w)
        elif isinstance(v, list):
            if len(v) < 200: [walk(w) for w in v]
        elif isinstance(v, str) and re.search(BAD_WORDS, v, re.I): bad.append(v)
    walk(data)
    return bad


def render(data, out, title=None, controls="", css="", js="", limit_kb=LIMIT_KB, template="plot_template.html"):
    """controls: HTML put between the buttons and the stage (it becomes <div class="controls">); css, js: added at the end of the
    page's style and script, where `V` is the viewer and `DATA` its data."""
    data = polish(data); bad = check_text(data)
    if bad:
        raise SystemExit(f"{out}: words that a figure must not use: {bad[:5]}")
    html = (HERE / template).read_text(encoding="utf8")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")
    html = html.replace("@@TITLE@@", esc(title or data.get("title") or data.get("meta") or "figure"))
    html = html.replace("@@CONTROLS@@", f'<div class="controls">{controls}</div>' if controls else "").replace("@@CSS@@", css)
    html = html.replace("/*DATA*/null/*END*/", text, 1)
    html = html.replace("/*JS*/", js)
    kb = len(html.encode("utf8")) / 1000
    if kb > limit_kb:
        raise SystemExit(f"{out}: {kb:.0f} KB is over the limit of {limit_kb} KB; lower max_points or drop a curve")
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(html, encoding="utf8")
    print(f"{out}  {kb:.0f} KB")
    return out
