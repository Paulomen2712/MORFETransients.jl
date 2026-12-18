#!/usr/bin/env python3
"""check_agreement.py [--logs DIR] [--morfe DIR]: the site and the package say the same. Run it from the repository's top folder.

  CODE     a line of a Julia code block of the site (<pre class="code julia">) that is in no Julia file of the package, no README and
           no docstring: the site shows code the package does not have (whitespace and line breaks apart)
  OUTPUT   a line of an output block of a tutorial (<pre class="code output">) that today's run of its walkthrough does not print
           (needs --logs: a folder with one log per walkthrough, named wt_<folder>.log or wt_<folder>_<script>.log)
  NAME     a function called in <code> on the site (name followed by "(") that is neither exported or defined by the package, nor on the
           documentation page, nor exported by MORFE.jl (--morfe: MORFE.jl's src folder) or Julia
  INSTALL  an install command of the site (Pkg.add, git clone, julia examples/setup.jl) that the README does not give word for word
  SITE     what website/tools/check_site.py reports (missing files and anchors, open tags, local paths), apart from its word list

Exit code 1 if anything is found. Standard library only."""
import html, pathlib, re, subprocess, sys

ROOT = pathlib.Path.cwd()
SITE = ROOT / "website"
args = sys.argv[1:]
opt = lambda k: pathlib.Path(args[args.index(k) + 1]) if k in args else None
LOGS, MORFE_SRC = opt("--logs"), opt("--morfe")
norm = lambda s: re.sub(r"\s+", " ", s).strip()
untag = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s))
pages = sorted(p for p in SITE.rglob("*.html") if "tools" not in p.relative_to(SITE).parts and "assets" not in p.relative_to(SITE).parts)
found = {k: [] for k in ("CODE", "OUTPUT", "NAME", "INSTALL", "SITE")}

# the package's text: Julia files, README files, Project files
corpus_files = [p for p in ROOT.rglob("*") if p.suffix in (".jl", ".md", ".toml") and p.is_file()
                and not any(part in ("website", ".git", "docs", "out") for part in p.relative_to(ROOT).parts)]


def code_part(line):
    """a line without its trailing comment (a '#' outside double quotes)"""
    q = False
    for i, c in enumerate(line):
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            q = not q
        elif c == "#" and not q:
            return line[:i]
    return line


corpus = norm("\n".join(code_part(l) for p in corpus_files for l in p.read_text(errors="replace").split("\n")))


def blocks(text, cls):
    return [untag(m) for m in re.findall(r'<pre class="code ' + cls + r'"[^>]*>(.*?)</pre>', text, re.S)]


# CODE
for page in pages:
    text = page.read_text(errors="replace")
    for b in blocks(text, "julia"):
        for line in b.split("\n"):
            s = norm(code_part(line))
            if not s or s in ("end", ")", "]"):
                continue
            if s not in corpus:
                found["CODE"].append(f"{page.relative_to(SITE)}: {s}")

# OUTPUT
if LOGS:
    logs = {p.stem: norm(p.read_text(errors="replace")) for p in LOGS.glob("wt_*.log")}
    page_log = {"two_masses": "wt_two_masses", "car": "wt_car", "arch": "wt_arch", "tower": "wt_tower", "blade": "wt_blade",
                "swimmer": "wt_swimmer", "hammer_beam": "wt_hammer_beam", "tower_identification": "wt_tower_walkthrough_identification",
                "chain_moments": "wt_chains", "clamped_beam": "wt_clamped_beam"}
    for page in pages:
        key = page_log.get(page.stem)
        if not key or page.parent.name != "tutorials":
            continue
        log = logs.get(key) or logs.get(key + "_walkthrough")
        if log is None:
            found["OUTPUT"].append(f"{page.relative_to(SITE)}: no log {key}.log in {LOGS}")
            continue
        for b in blocks(page.read_text(errors="replace"), "output"):
            for line in b.split("\n"):
                s = norm(line)
                if s and not s.startswith(("…", "...", "julia>")) and "…" not in s and s not in log:
                    found["OUTPUT"].append(f"{page.relative_to(SITE)}: {s}")

# NAME
exported = set()
for p in list((ROOT / "src").rglob("*.jl")) + list((ROOT / "lib").rglob("src/*.jl")) + (list(MORFE_SRC.rglob("*.jl")) if MORFE_SRC else []):
    lines = p.read_text(errors="replace").split("\n")
    for i, line in enumerate(lines):
        m = re.match(r"^\s*export\s+(.*)", line)
        if not m:
            continue
        text = m.group(1).split("#")[0]
        while text.rstrip().endswith(",") and i + 1 < len(lines):   # an export list that goes on over the next lines
            i += 1
            text += lines[i].split("#")[0]
        exported.update(x.strip().lstrip("@") for x in text.split(",") if x.strip())
# functions the examples and tests define for themselves (a walkthrough's own `fom`, `build`, ...) are the package's too
for p in ROOT.rglob("*.jl"):
    if any(part in ("website", ".git", "out") for part in p.relative_to(ROOT).parts):
        continue
    exported.update(re.findall(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_!]*)\([^)\n]*\)\s*(?:=[^=]|where|$)", p.read_text(errors="replace"), re.M))
documented = set(re.findall(r'id="([A-Za-z_][A-Za-z0-9_!.]*)"', (SITE / "documentation.html").read_text(errors="replace")))
documented |= {d.split(".")[-1] for d in documented}
julia = set("""println print display show round maximum minimum abs sum length size zeros ones collect range rand randn sqrt exp sin cos
 pi Matrix Vector Float64 ComplexF64 ones fill reshape vcat hcat isfile joinpath dirname readlines parse split include using
 deserialize serialize sparse spzeros eigen eigvals norm diagm Diagonal I mean std var get haskey push! map filter first last
 extrema eachrow eachcol count any all findall sort typeof keys values pairs time abspath basename mkpath open readdir""".split())
for page in pages:
    if page.name == "documentation.html":   # generated from the docstrings: its names are the package's by construction
        continue
    for c in re.findall(r"<code[^>]*>(.*?)</code>", page.read_text(errors="replace"), re.S):
        for name in re.findall(r"(?<![\w.])([A-Za-z_][A-Za-z0-9_!]*)\(", untag(c)):
            if name not in exported and name not in documented and name not in julia:
                found["NAME"].append(f"{page.relative_to(SITE)}: {name}")

# INSTALL
readme = norm((ROOT / "README.md").read_text(errors="replace"))
for page in pages:
    text = page.read_text(errors="replace")
    for b in blocks(text, "julia") + blocks(text, "shell"):
        for line in b.split("\n"):
            s = norm(line)
            if re.match(r"(Pkg\.add\(|git clone |julia examples/setup\.jl)", s) and s not in readme:
                found["INSTALL"].append(f"{page.relative_to(SITE)}: {s}")

# SITE
check = pathlib.Path(__file__).with_name("check_site.py")
if check.exists():
    out = subprocess.run([sys.executable, str(check), str(SITE)], capture_output=True, text=True).stdout
    section = None
    for line in out.split("\n"):
        m = re.match(r"^([A-Z]+): (\d+)", line)
        if m:
            section = m.group(1)
            continue
        if line and not line.startswith("  "):   # another heading (e.g. the pictures no page names): not a finding
            section = None
            continue
        if section and section != "WORD" and line.startswith("  ") and section in ("MISSING", "ANCHOR", "LAPTOP", "TAG", "TODO", "NOALT", "FOLDER"):
            found["SITE"].append(f"{section} {line.strip()}")
else:
    found["SITE"].append("check_site.py not found beside this script")

for k, v in found.items():
    print(f"{k}: {len(v)}")
    for line in sorted(set(v)):
        print("  " + line)
sys.exit(1 if any(found.values()) else 0)
