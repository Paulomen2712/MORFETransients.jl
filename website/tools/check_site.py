#!/usr/bin/env python3
"""check_site.py [FOLDER]: checks a folder of HTML pages that is opened from disk. Standard library only.

Reports, each with file:line,
  MISSING   a local href or src whose file does not exist, also in the links that the scripts of assets/ write
  ANCHOR    a link to #id whose page has no such id
  LAPTOP    file://, /Users/..., /home/..., C:\\Users...
  WORD      a word of working notes in a page; read the line: whole words only, but a legitimate use is possible
  TAG       an unbalanced tag
  TODO      TODO, FILL n, DATASIZE, INSTALLTIME, EXAMPLE FROM
  NOALT     an <img> without a text in alt
  FOLDER    a link to a folder (it fails from disk)
Links to documentation.html are counted apart while that page does not exist.
Exit code 1 if anything is found besides those."""
import html.parser, pathlib, re, sys, urllib.parse
from collections import defaultdict

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent).resolve()
VOID = set("area base br col embed hr img input link meta source track wbr".split())
EXPECTED_LATER = {"documentation.html"}
WORDS = re.compile(r"tutorial checker|check_tutorials|\breview(?:s|ed|er|ers)?\b|\bgates?\b|\bgated\b|\brequest(?:s|ed)?\b|"
                   r"\bDec(?:ember)? 20\d\d\b|\b\d{1,2} (?:Nov|Dec)\w* 20\d\d\b|_rename|work ?order|REVIEW_|WORKLOG|"
                   r"code_(?:review|night|work)|\bcandidate\b|\bcoordinator\b|(?-i:\bWindows\b|\bMac(?:Book)?\b)|thesis process", re.I)
LAPTOP = re.compile(r"file://|/Users/|/home/[a-z]|C:\\Users", re.I)
LEFT = re.compile(r"\bTODO\b|\bFILL\b(?: \d+)?|DATASIZE|INSTALLTIME|EXAMPLE FROM|\bFIXME\b|\bTBD\b")
found = defaultdict(list)


class Page(html.parser.HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.path, self.ids, self.links, self.stack = path, {}, [], []
        self.svg = 0
        self.feed(path.read_text(encoding="utf-8")); self.close()
        for tag, line in self.stack:
            if tag not in ("p", "li", "html", "body"):
                note("TAG", path, line, f"<{tag}> is never closed")

    def start(self, tag, attrs, selfclosed):
        line, a = self.getpos()[0], dict(attrs)
        if a.get("id"):
            if a["id"] in self.ids: note("TAG", self.path, line, f"id {a['id']} used twice")
            self.ids[a["id"]] = line
        if a.get("name") and tag == "a": self.ids[a["name"]] = line
        for k in ("href", "src", "poster", "data"):
            if a.get(k) is not None and not (k == "data" and tag != "object"): self.links.append((line, a[k]))
        for part in (a.get("srcset") or "").split(","):
            if part.strip(): self.links.append((line, part.split()[0]))
        for u in re.findall(r"url\(['\"]?([^'\")]+)", a.get("style") or ""): self.links.append((line, u))
        if tag == "img" and not (a.get("alt") or "").strip() and "aria-hidden" not in a: note("NOALT", self.path, line, a.get("src", ""))
        if tag not in VOID and not selfclosed: self.stack.append((tag, line))

    def handle_starttag(self, tag, attrs): self.start(tag, attrs, False)
    def handle_startendtag(self, tag, attrs):
        if tag not in VOID and not any(t in ("svg", "math") for t, _ in self.stack) and tag != "svg":
            note("TAG", self.path, self.getpos()[0], f"<{tag}/> does not close in HTML")
        self.start(tag, attrs, True)

    def handle_endtag(self, tag):
        if tag in VOID: return
        names = [t for t, _ in self.stack]
        line = self.getpos()[0]
        if tag not in names: return note("TAG", self.path, line, f"</{tag}> without an opening tag")
        while True:
            t, l = self.stack.pop()
            if t == tag: return
            if t not in ("p", "li"): note("TAG", self.path, l, f"<{t}> not closed before </{tag}> of line {line}")


def note(kind, path, line, text): found[kind].append(f"{path.relative_to(ROOT)}:{line}: {text}")


pages = {p: Page(p) for p in sorted(ROOT.rglob("*.html"))}
external, later = defaultdict(set), defaultdict(int)


def check_link(source, line, url, base):
    url = url.strip()
    if url.startswith(("http://", "https://", "//")): external[url].add(str(source.relative_to(ROOT))); return
    if url.startswith(("mailto:", "data:", "javascript:")) or "${" in url: return
    path, _, anchor = url.partition("#")
    path = urllib.parse.unquote(path.split("?")[0])
    target = (base / path).resolve() if path else source
    if path.endswith("/") or target.is_dir(): return note("FOLDER", source, line, url)
    if not target.exists():
        if target.name in EXPECTED_LATER and target.parent == ROOT: later[str(source.relative_to(ROOT))] += 1
        else: note("MISSING", source, line, url)
        return
    if ROOT not in target.parents: note("MISSING", source, line, f"{url} leaves the folder")
    if anchor and target in pages and urllib.parse.unquote(anchor) not in pages[target].ids: note("ANCHOR", source, line, url)


for path, page in pages.items():
    for line, url in page.links: check_link(path, line, url, path.parent)
for js in sorted(ROOT.rglob("*.js")):
    base = js.parent if js.name == "tutorial-nav.js" else ROOT            # the folder of the pages that load the script
    if js.name == "tutorial-nav.js": base = js.parent.parent
    for n, text in enumerate(js.read_text(encoding="utf-8").splitlines(), 1):
        for url in re.findall(r"""(?:href|src)\s*[:=]\s*\\?["']([^"'+\\]+\.(?:html|svg|png|css|js)[^"'\\]*)["']""", text): check_link(js, n, url, base)
        for url in re.findall(r"""base \+ ['"]([^'"]+)['"]""", text): check_link(js, n, url, ROOT)
for css in sorted(ROOT.rglob("*.css")):
    for n, text in enumerate(css.read_text(encoding="utf-8").splitlines(), 1):
        for url in re.findall(r"url\(['\"]?([^'\")]+)", text): check_link(css, n, url, css.parent)

for path in sorted(p for p in ROOT.rglob("*") if p.suffix in (".html", ".js", ".css", ".svg", ".jl")):
    for n, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        short = " ".join(text.split())
        for kind, pattern in (("LAPTOP", LAPTOP), ("WORD", WORDS), ("TODO", LEFT)):
            m = pattern.search(text)
            if m: note(kind, path, n, f"[{m.group(0)}] {short[max(0, short.find(m.group(0)) - 60):][:160]}")

used = {((p.parent / urllib.parse.unquote(u.split('#')[0])).resolve()) for p, g in pages.items() for _, u in g.links if not u.startswith("http")}
unused = [str(f.relative_to(ROOT)) for f in sorted(ROOT.rglob("*")) if f.suffix in (".png", ".svg", ".jpg") and f not in used]
print(f"{ROOT}: {len(pages)} pages, {sum(len(g.links) for g in pages.values())} links, {len(external)} distinct outside addresses")
for kind in ("MISSING", "ANCHOR", "FOLDER", "LAPTOP", "WORD", "TAG", "TODO", "NOALT"):
    print(f"\n{kind}: {len(found[kind])}")
    for line in found[kind]: print("  " + line)
if later: print(f"\ndocumentation.html does not exist yet: {sum(later.values())} links from {len(later)} files")
print(f"\npictures no page names directly: {len(unused)}" + "".join("\n  " + u for u in unused))
if "--external" in sys.argv:
    print("\noutside addresses"); [print("  " + u) for u in sorted(external)]
sys.exit(1 if any(found.values()) else 0)
