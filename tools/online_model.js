/* online_model.js: the online step of the reduced model and the full model of the two masses, in plain JavaScript.
   A port, stage by stage, of `integrate_product` (src/OnlineIntegration/ProductIntegration.jl): every convolution by the exact
   exponential of its rate with its load quadratic over the step, then one Runge-Kutta step of the master coordinates; impacts are jumps
   at the boundary of a step. Complex numbers are pairs of floats: entry k of an array is (a[2k], a[2k+1]).
   The arrays come from export_online_model.jl. `check_online_model.js` compares every run with Julia's. */
"use strict";
function makeReduced(c, h) {
  const {d, L, p, na, nm, nz} = c, F = n => new Float64Array(2 * n), T = a => Float64Array.from(a);
  const I = a => Int32Array.from(a);
  const sp = A => ({n: A.n, ptr: I(A.ptr), row: I(A.row), val: T(A.val)});
  const drive = c.drive.map(x => sp(x)), rows = sp(c.rows), obs = sp(c.obs), grows = c.grows.map(x => sp(x));
  const lm = T(c.lm), gM = T(c.gM), levels = c.levels.map(x => I(x)), mlev = c.mono_levels.map(x => I(x)), mpar = I(c.mono_parent), matom = I(c.mono_atom);
  const zpar = I(c.zmono_parent), zvar = I(c.zmono_var), sl = [];
  grows.forEach((A, l) => { if (A.val.length) sl.push(l); });
  const cols = A => { const r = []; for (let k = 0; k < A.n; k++) if (A.ptr[k + 1] > A.ptr[k]) r.push(k); return I(r); };
  const rc = cols(rows), oc = cols(obs), gc = grows.map(x => cols(x));
  // the weights of one step: e^x, e^(x/2), and phi-functions (series below |x| = 1)
  const phi = (xr, xi) => {
    if (Math.hypot(xr, xi) < 1) {
      const P = [0, 0, 0, 0, 0, 0]; let tr = 1, ti = 0, f1 = 1, f2 = 2, f3 = 6;
      for (let j = 0; j < 25; j++) {
        P[0] += tr / f1; P[1] += ti / f1; P[2] += tr / f2; P[3] += ti / f2; P[4] += tr / f3; P[5] += ti / f3;
        const q = tr * xr - ti * xi; ti = tr * xi + ti * xr; tr = q; f1 *= j + 2; f2 *= j + 3; f3 *= j + 4;
      }
      return P;
    }
    const e = Math.exp(xr), r2 = xr * xr + xi * xi, div = (a, b) => [(a * xr + b * xi) / r2, (b * xr - a * xi) / r2];
    const a = div(e * Math.cos(xi) - 1, e * Math.sin(xi)), b = div(a[0] - 1, a[1]), g = div(b[0] - 0.5, b[1]);
    return [a[0], a[1], b[0], b[1], g[0], g[1]];
  };
  const E = F(na), Eh = F(na), w = [F(na), F(na), F(na)], v = [F(na), F(na), F(na)];
  for (let a = 0; a < na; a++) {
    const xr = c.rates[2 * a] * h, xi = c.rates[2 * a + 1] * h, A = phi(xr, xi), B = phi(xr / 2, xi / 2), e = Math.exp(xr), eh = Math.exp(xr / 2);
    E[2 * a] = e * Math.cos(xi); E[2 * a + 1] = e * Math.sin(xi); Eh[2 * a] = eh * Math.cos(xi / 2); Eh[2 * a + 1] = eh * Math.sin(xi / 2);
    for (let q = 0; q < 2; q++) {
      const i = 2 * a + q, a1 = A[q], a2 = A[2 + q], a3 = A[4 + q], b1 = B[q], b2 = B[2 + q], b3 = B[4 + q];
      w[0][i] = h * (a1 - 3 * a2 + 4 * a3); w[1][i] = h * (4 * a2 - 8 * a3); w[2][i] = h * (4 * a3 - a2);
      v[0][i] = h / 2 * (b1 - 1.5 * b2 + b3); v[1][i] = h / 2 * (2 * b2 - 2 * b3); v[2][i] = h / 2 * (b3 - 0.5 * b2);
    }
  }
  const [w0, wm, w1] = w, [v0, vm, v1] = v;
  const S = () => ({Y: F(na), p: F(nm), f: F(na), R: F(d * nz), G: grows.map(() => F(d * nz))});
  let s0 = S(), sm = S(), s1 = S();
  const z = F(d), zt = F(d), k1 = F(d), k2 = F(d), k3 = F(d), k4 = F(d), zm = F(nz), y = new Float64Array(p);
  const X = [new Float64Array(L), new Float64Array(L), new Float64Array(L)];
  const force = (s, a, x) => {                                       // what drives convolution a
    let tr = 0, ti = 0;
    for (let l = 0; l < L; l++) {
      const D = drive[l]; let ar = 0, ai = 0;
      for (let q = D.ptr[a]; q < D.ptr[a + 1]; q++) {
        const m = 2 * D.row[q], r = D.val[2 * q], i = D.val[2 * q + 1], pr = s.p[m], pi = s.p[m + 1]; ar += r * pr - i * pi; ai += r * pi + i * pr;
      }
      tr += ar * x[l]; ti += ai * x[l];
    }
    s.f[2 * a] = tr; s.f[2 * a + 1] = ti;
  };
  const monomials = (s, lev) => {
    const list = mlev[lev];
    for (let n = 0; n < list.length; n++) {
      const i = 2 * list[n], a = 2 * mpar[list[n]], b = 2 * matom[list[n]], ar = s.p[a], ai = s.p[a + 1], br = s.Y[b], bi = s.Y[b + 1];
      s.p[i] = ar * br - ai * bi; s.p[i + 1] = ar * bi + ai * br;
    }
  };
  const times = (A, list, P, R) => {
    for (let n = 0; n < list.length; n++) {
      const col = list[n]; let ar = 0, ai = 0;
      for (let q = A.ptr[col]; q < A.ptr[col + 1]; q++) {
        const m = 2 * A.row[q], r = A.val[2 * q], i = A.val[2 * q + 1]; ar += r * P[m] - i * P[m + 1]; ai += r * P[m + 1] + i * P[m];
      }
      R[2 * col] = ar; R[2 * col + 1] = ai;
    }
  };
  const masterRows = s => { times(rows, rc, s.p, s.R); for (const l of sl) times(grows[l], gc[l], s.p, s.G[l]); };
  const zmonomials = Z => {
    for (let i = 0; i < nz; i++) {
      if (zpar[i] < 0) { zm[2 * i] = 1; zm[2 * i + 1] = 0; continue; }
      const a = 2 * zpar[i], b = 2 * zvar[i]; const r = zm[a] * Z[b] - zm[a + 1] * Z[b + 1];
      zm[2 * i + 1] = zm[a] * Z[b + 1] + zm[a + 1] * Z[b]; zm[2 * i] = r;
    }
  };
  const addRows = (out, list, R, x) => {
    for (let n = 0; n < list.length; n++) {
      const col = list[n], i = 2 * ((col / d) | 0), q = 2 * (col % d), a = R[2 * col], b = R[2 * col + 1];
      out[q] += (zm[i] * a - zm[i + 1] * b) * x; out[q + 1] += (zm[i] * b + zm[i + 1] * a) * x;
    }
  };
  const field = (out, Z, s, x) => {
    zmonomials(Z);
    for (let q = 0; q < d; q++) {
      out[2 * q] = lm[2 * q] * Z[2 * q] - lm[2 * q + 1] * Z[2 * q + 1]; out[2 * q + 1] = lm[2 * q] * Z[2 * q + 1] + lm[2 * q + 1] * Z[2 * q];
      for (let l = 0; l < L; l++) { out[2 * q] += gM[2 * (l * d + q)] * x[l]; out[2 * q + 1] += gM[2 * (l * d + q) + 1] * x[l]; }
    }
    addRows(out, rc, s.R, 1);
    for (const l of sl) if (x[l] !== 0) addRows(out, gc[l], s.G[l], x[l]);
  };
  const refresh = (s, x) => { for (let n = 0; n < mlev.length; n++) monomials(s, n); for (let a = 0; a < na; a++) force(s, a, x); masterRows(s); };
  const observe = (out, k) => {
    zmonomials(z); y.fill(0);
    for (let n = 0; n < oc.length; n++) {
      const col = oc[n], i = 2 * ((col / p) | 0); let ar = 0, ai = 0;
      for (let q = obs.ptr[col]; q < obs.ptr[col + 1]; q++) {
        const m = 2 * obs.row[q], r = obs.val[2 * q], g = obs.val[2 * q + 1]; ar += r * s0.p[m] - g * s0.p[m + 1]; ai += r * s0.p[m + 1] + g * s0.p[m];
      }
      y[col % p] += zm[i] * ar - zm[i + 1] * ai;
    }
    for (let q = 0; q < p; q++) out[q][k] = y[q];
  };
  // an impact of size D on load l: the master jumps by its share, each convolution by the exact flow of its drive, a polynomial in the impulse
  const Q = levels.length, ya = F(na * (Q + 1)), pa = F(nm * (Q + 1));
  const jump = (l, D) => {
    if (sl.includes(l)) throw new Error("impacts on a load that multiplies the state are not ported");
    for (let q = 0; q < d; q++) { z[2 * q] += gM[2 * (l * d + q)] * D; z[2 * q + 1] += gM[2 * (l * d + q) + 1] * D; }
    ya.fill(0); pa.fill(0); pa[0] = 1; const A = drive[l], W = Q + 1;
    for (let n = 0; n < Q; n++) {
      for (const a of levels[n]) {
        ya[2 * W * a] = s0.Y[2 * a]; ya[2 * W * a + 1] = s0.Y[2 * a + 1];
        for (let q = A.ptr[a]; q < A.ptr[a + 1]; q++) {
          const r = D * A.val[2 * q], g = D * A.val[2 * q + 1], m = A.row[q];
          for (let k = 1; k <= Q; k++) {
            const b = 2 * (W * m + k - 1), o = 2 * (W * a + k); ya[o] += (r * pa[b] - g * pa[b + 1]) / k; ya[o + 1] += (r * pa[b + 1] + g * pa[b]) / k;
          }
        }
      }
      for (const i of mlev[n]) for (let k = 0; k <= Q; k++) {
        let ar = 0, ai = 0;
        for (let j = 0; j <= k; j++) {
          const b = 2 * (W * mpar[i] + j), e = 2 * (W * matom[i] + k - j); ar += pa[b] * ya[e] - pa[b + 1] * ya[e + 1]; ai += pa[b] * ya[e + 1] + pa[b + 1] * ya[e];
        }
        pa[2 * (W * i + k)] = ar; pa[2 * (W * i + k) + 1] = ai;
      }
    }
    for (let a = 0; a < na; a++) { let r = 0, g = 0; for (let k = 0; k <= Q; k++) { r += ya[2 * (W * a + k)]; g += ya[2 * (W * a + k) + 1]; } s0.Y[2 * a] = r; s0.Y[2 * a + 1] = g; }
  };
  /* load: array of L arrays with 2N+1 samples (ends and middle of every step); hits: [{step, size, load}], sorted.
     Returns {obs: [p arrays of N+1], stop}; stop = -1, or the step at which the masters left `limit`. */
  return function run(load, N, hits = [], limit = 1e8) {
    const out = Array.from({length: p}, () => new Float64Array(N + 1).fill(NaN)), sample = (x, j) => { for (let l = 0; l < L; l++) x[l] = load[l][j]; };
    let x0 = X[0], xm = X[1], x1 = X[2], next = 0;
    z.fill(0); s0.Y.fill(0); s0.p.fill(0); s0.p[0] = sm.p[0] = s1.p[0] = 1;
    while (next < hits.length && hits[next].step === 0) { jump(hits[next].load || 0, hits[next].size); next++; }
    sample(x0, 0); refresh(s0, x0); observe(out, 0);
    for (let k = 1; k <= N; k++) {
      sample(xm, 2 * k - 1); sample(x1, 2 * k);
      for (let n = 0; n < Q; n++) {
        for (const a of levels[n]) {
          force(sm, a, xm); force(s1, a, x1);
          const i = 2 * a, j = i + 1, yr = s0.Y[i], yi = s0.Y[j], f0 = s0.f, fm = sm.f, f1 = s1.f;
          const g0 = f0[i], g1 = f0[j], m0 = fm[i], m1 = fm[j], n0 = f1[i], n1 = f1[j];
          sm.Y[i] = Eh[i] * yr - Eh[j] * yi + v0[i] * g0 - v0[j] * g1 + vm[i] * m0 - vm[j] * m1 + v1[i] * n0 - v1[j] * n1;
          sm.Y[j] = Eh[i] * yi + Eh[j] * yr + v0[i] * g1 + v0[j] * g0 + vm[i] * m1 + vm[j] * m0 + v1[i] * n1 + v1[j] * n0;
          s1.Y[i] = E[i] * yr - E[j] * yi + w0[i] * g0 - w0[j] * g1 + wm[i] * m0 - wm[j] * m1 + w1[i] * n0 - w1[j] * n1;
          s1.Y[j] = E[i] * yi + E[j] * yr + w0[i] * g1 + w0[j] * g0 + wm[i] * m1 + wm[j] * m0 + w1[i] * n1 + w1[j] * n0;
        }
        monomials(sm, n); monomials(s1, n);
      }
      masterRows(sm); masterRows(s1);
      field(k1, z, s0, x0); for (let i = 0; i < 2 * d; i++) zt[i] = z[i] + h / 2 * k1[i];
      field(k2, zt, sm, xm); for (let i = 0; i < 2 * d; i++) zt[i] = z[i] + h / 2 * k2[i];
      field(k3, zt, sm, xm); for (let i = 0; i < 2 * d; i++) zt[i] = z[i] + h * k3[i];
      field(k4, zt, s1, x1); let big = 0;
      for (let i = 0; i < 2 * d; i++) { z[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]); big = Math.max(big, Math.abs(z[i])); }
      [s0, s1] = [s1, s0]; [x0, x1] = [x1, x0];
      if (next < hits.length && hits[next].step === k) {
        while (next < hits.length && hits[next].step === k) { jump(hits[next].load || 0, hits[next].size); next++; }
        refresh(s0, x0);
      }
      observe(out, k);
      if (!(big < limit)) return {obs: out, stop: k};
    }
    return {obs: out, stop: -1};
  };
}

/* The full model: M x'' + C x' + K x + kappa x1^3 e1 = f1(t) e1 - kg x1 f2(t) e1, M the identity, by the classical Runge-Kutta rule
   with m substeps of every step; f1, f2 functions of time; a hit is a jump of the velocity of mass 1. */
function runFull(c, h, f1, f2, N, hits = [], m = 16) {
  const [c11, c21, c12, c22] = c.C, [k11, k21, k12, k22] = c.K, kap = c.kappa, kg = c.kg, hh = h / m, a = new Float64Array(N + 1), b = new Float64Array(N + 1);
  let x = 0, y = 0, u = 0, v = 0, next = 0;
  const hit = k => { while (next < hits.length && hits[next].step === k) u += hits[next++].size; };
  hit(0);
  for (let k = 0; k < N * m; k++) {
    const t = k * hh, t2 = t + hh / 2, t3 = t + hh, A = f1(t), B = f1(t2), D = f1(t3), P = kg * f2(t), Q = kg * f2(t2), R = kg * f2(t3);
    const au = (X, Y, U, V, f, g) => -(c11 * U + c12 * V) - (k11 * X + k12 * Y) - kap * X * X * X + f - g * X, av = (X, Y, U, V) => -(c21 * U + c22 * V) - (k21 * X + k22 * Y);
    const u1 = au(x, y, u, v, A, P), v1 = av(x, y, u, v);
    const x2 = x + hh / 2 * u, y2 = y + hh / 2 * v, p2 = u + hh / 2 * u1, q2 = v + hh / 2 * v1, u2 = au(x2, y2, p2, q2, B, Q), v2 = av(x2, y2, p2, q2);
    const x3 = x + hh / 2 * p2, y3 = y + hh / 2 * q2, p3 = u + hh / 2 * u2, q3 = v + hh / 2 * v2, u3 = au(x3, y3, p3, q3, B, Q), v3 = av(x3, y3, p3, q3);
    const x4 = x + hh * p3, y4 = y + hh * q3, p4 = u + hh * u3, q4 = v + hh * v3, u4 = au(x4, y4, p4, q4, D, R), v4 = av(x4, y4, p4, q4);
    x += hh / 6 * (u + 2 * p2 + 2 * p3 + p4); y += hh / 6 * (v + 2 * q2 + 2 * q3 + q4); u += hh / 6 * (u1 + 2 * u2 + 2 * u3 + u4); v += hh / 6 * (v1 + 2 * v2 + 2 * v3 + v4);
    if ((k + 1) % m === 0) { const s = (k + 1) / m; hit(s); a[s] = x; b[s] = y; }
  }
  return [a, b];
}
if (typeof module !== "undefined") module.exports = {makeReduced, runFull};
