// node check_online_model.js [FOLDER]: the JavaScript runs against the stored Julia runs; exit 1 if a limit is passed
const fs = require("fs"), path = require("path"), {makeReduced, runFull} = require("./online_model.js");
const dir = process.argv[2] || path.join(__dirname, "specs", "two_masses"), read = f => JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
const m = read("online_model.json"), ck = read("online_check.json"), R = makeReduced(m.reduced, m.h), P = makeReduced(m.projected, m.h);
const rel = (a, ref) => a.map((x, q) => { let n = 0, d = 0; for (let k = 0; k < x.length; k++) { n += (x[k] - ref[2 * k + q]) ** 2; d += ref[2 * k + q] ** 2; } return Math.sqrt(n / d); });
const readme = t => t < 2 ? 0.2 * Math.sin(Math.PI * t / 2) ** 2 : 0, none = t => 0, spring = t => 0.5 < t && t < 4.5 ? 0.4 * Math.sin(Math.PI * (t - 0.5) / 4) ** 2 : 0;
const loads = [[readme, none], [readme, spring], [none, none]]; let bad = 0;
ck.runs.forEach((r, i) => {
  const n = r.n, f = loads[i], X = f.map(g => Float64Array.from({length: 2 * n + 1}, (_, j) => g(j * m.h / 2))), hits = r.hit.length ? [{step: r.hit[0], size: r.hit[1]}] : [];
  let dx = 0; for (let l = 0; l < 2; l++) for (let j = 0; j <= 2 * n; j++) dx = Math.max(dx, Math.abs(X[l][j] - r.X[l * (2 * n + 1) + j]));
  let t0 = performance.now(); const a = rel(R(X, n, hits).obs, r.reduced), t1 = performance.now(), b = rel(P(X, n, hits).obs, r.projected), t2 = performance.now(), c = rel(runFull(m, m.h, f[0], f[1], n, hits), r.full), t3 = performance.now();
  const ok = Math.max(...a) < 1e-8 && Math.max(...b) < 1e-8 && Math.max(...c) < 1e-6; bad += !ok; const e = v => v.map(x => x.toExponential(1)).join(", ");
  console.log(`${r.name}: load samples differ by ${dx.toExponential(1)}; mass 1, mass 2: reduced model ${e(a)}; load projected ${e(b)}; full model ${e(c)}  ${ok ? "PASS" : "FAIL"}   (${(t1 - t0).toFixed(0)}, ${(t2 - t1).toFixed(0)}, ${(t3 - t2).toFixed(0)} ms)`);
});
process.exit(bad ? 1 : 0);
