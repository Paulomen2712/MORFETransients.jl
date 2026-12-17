#!/usr/bin/env python3
"""make_gifs.py [tower] [two_masses] [mesh]: the moving pictures for the README, where a page's scripts do not run. Each is taken from the
viewer itself in headless Firefox (playwright), one picture per frame, 800 px wide, at most 3 MB, and written to assets/readme/."""
import io, sys, urllib.parse
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
SITE = Path(__file__).resolve().parent.parent; ASSETS = SITE / "tutorials/assets"; OUT = SITE / "assets/readme"; OUT.mkdir(parents=True, exist_ok=True)


def record(viewer, name, size, frames, step, ms, hold=()):
    """step(page, k) sets frame k; hold: extra time (ms) per frame index"""
    with sync_playwright() as p:
        b = p.firefox.launch(); c = b.new_page(viewport=dict(width=size[0], height=size[1])); c.goto("file://" + urllib.parse.quote(str(ASSETS / viewer))); c.wait_for_timeout(900)
        pictures = []
        for k in range(frames):
            step(c, k); c.evaluate("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))"); pictures.append(Image.open(io.BytesIO(c.screenshot())).convert("RGB"))
        b.close()
    W, H = 800, round(size[1] * 800 / size[0]); pictures = [q.resize((W, H), Image.LANCZOS) if q.size != (W, H) else q for q in pictures]
    sample = Image.new("RGB", (W, H * 4)); [sample.paste(pictures[i * (frames - 1) // 3], (0, H * i)) for i in range(4)]
    site = ["#e8e8ee", "#a56bc6", "#4063d8", "#52c13d", "#8fd482", "#389826", "#9558b2", "#6f8ae8"]; sample.paste(Image.new("RGB", (W, H // 2), "#07070b"), (0, 0))
    for i, c in enumerate(site): sample.paste(c, (i * W // 8, 0, (i + 1) * W // 8, H // 2))      # the curves' own colours stay in the palette
    for colours in (96, 64, 48, 32):                      # one palette for all frames: smaller files, no flicker
        palette = sample.quantize(colours, method=Image.Quantize.MEDIANCUT); L = [q.quantize(palette=palette, dither=Image.Dither.NONE) for q in pictures]
        f = OUT / (name + ".gif"); L[0].save(f, save_all=True, append_images=L[1:], duration=[ms + dict(hold).get(k, 0) for k in range(frames)], loop=0, optimize=True, disposal=1)
        if f.stat().st_size <= 3e6: break
    print(f.relative_to(SITE), f"{f.stat().st_size / 1e6:.2f} MB, {frames} frames, {colours} colours, {W} x {H}")


def tower():
    n = 120
    record("tower/playback.html", "tower_earthquake", (800, 560), n, lambda c, k: c.evaluate(f"PLAY.k=(PLAY.n-1)*{k / (n - 1)};request()"), 90, {n - 1: 1500})


def two_masses():
    """the visitor's moves: a longer pulse, a change of the spring, an impact"""
    moves = [("D", round(2 + .1 * i, 1)) for i in range(1, 21)] + [None] * 6 + [("B", .02 * i) for i in range(1, 16)] + [None] * 6 + [("H", .4), "hit"] + [None] * 10
    def step(c, k):
        m = moves[k]
        if m == "hit": c.evaluate("hits.push({step:900,size:.4,load:0});compute()")
        elif m: c.evaluate(f"(()=>{{const e=document.getElementById('{m[0]}');e.value={m[1]};e.dispatchEvent(new Event('input'))}})()")
        c.wait_for_timeout(250 if m else 30)
    record("two_masses/live.html", "two_masses_live", (800, 680), len(moves), step, 120, {25: 400, 47: 400, len(moves) - 1: 2000})


def mesh():
    n = 72
    record("blade/mesh.html", "blade_mode", (800, 560), n, lambda c, k: c.evaluate(f"animate=false;D.swing=BASE_SWING*Math.sin({2 * 3.14159265 * 3 * k / n});view.yaw=HOME.yaw+{2 * 3.14159265 * k / n};request()") if k or c.evaluate("window.BASE_SWING=D.swing||.12") else None, 70)


for n in sys.argv[1:] or ["tower", "two_masses", "mesh"]: globals()[n]()
