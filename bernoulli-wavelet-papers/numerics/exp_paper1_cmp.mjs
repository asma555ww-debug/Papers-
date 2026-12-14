// exp_paper1_cmp.mjs — E5: comparisons and timing for Paper 1.
// (a) piecewise Legendre collocation on the same mesh/points/quadrature:
//     same discrete space => same exact solution; checks conditioning & roundoff.
// (b) same space but the singular weight integrated by plain GL (no exact
//     moments / Gauss-Jacobi): quantifies the loss caused by approximate
//     treatment of the weak singularity (the common "operational matrix" shortcut).
// (c) timing: assembly vs solve at M=6, K=7 (N=768).
// (d) alpha = 0.7 singular, uniform and graded (gamma alpha >= M).
import { gaussLegendre, solve } from './lib.mjs';
import { GAMMA, applyT, condEst1, errors, evalSol } from './solver.mjs';
import { writeFileSync } from 'fs';

const NQ = 24;
const k1 = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);

// orthonormal shifted Legendre polynomials, exact-rational recurrence then float
function legendreGS(M) {
  // shifted Legendre on [0,1]: (m+1)P_{m+1} = (2m+1)(2x-1)P_m - m P_{m-1}
  const coeffs = [];
  let P = null, Pm1 = null;
  for (let m = 0; m < M; m++) {
    if (m === 0) P = [1];
    else if (m === 1) P = [-1, 2];
    else {
      const n = m - 1;
      const c1 = n + 1, c2 = 2 * n + 1, c3 = n;
      const np = new Array(m + 1).fill(0);
      for (let i = 0; i < P.length; i++) { np[i + 1] += 2 * c2 * P[i]; np[i] -= c2 * P[i]; }
      for (let i = 0; i < Pm1.length; i++) np[i] -= c3 * Pm1[i];
      P = np.map((v) => v / c1);
    }
    if (m >= 1) Pm1 = coeffs[m - 1];
    coeffs.push(P.slice());
  }
  const norm2 = coeffs.map((_, m) => 1 / (2 * m + 1));
  const sqrtNorm = norm2.map((v) => Math.sqrt(v));
  return { vecs: coeffs, norm2, sqrtNorm };
}

class BasisAny {
  constructor(K, M, gs, gamma = null) {
    this.K = K; this.M = M; this.gs = gs;
    this.nel = 2 ** K; this.n = M * this.nel;
    this.gamma = gamma;
    this.edges = Array.from({ length: this.nel + 1 }, (_, j) =>
      gamma ? Math.pow(j / this.nel, gamma) : j / this.nel);
    this.theta = gamma ? (x) => Math.pow(x, 1 / gamma) : null;
    this.sqrtNorm = gs.sqrtNorm;
  }
  evalAll(x) {
    const out = new Array(this.n).fill(0);
    const t = this.theta ? this.theta(x) : x;
    let j = Math.min(this.nel - 1, Math.max(0, Math.floor(this.nel * t)));
    const s = this.nel * t - j;
    const amp = Math.sqrt(this.nel);
    for (let m = 0; m < this.M; m++) {
      let v = 0, p = 1;
      for (const c of this.gs.vecs[m]) { v += c * p; p *= s; }
      out[j * this.M + m] = amp * v / this.sqrtNorm[m];
    }
    return out;
  }
}

// collocation assembly with selectable diagonal treatment:
// diag = 'gj' (exact moments + Gauss-Jacobi, the paper's scheme)
//        'gl'  (plain Gauss-Legendre on [a,x], the approximate shortcut)
function collocateAny(bas, alpha, lam, mu, k1f, k2f, f, nGL = 16, nGJ = 16, diag = 'gj') {
  const nel = bas.nel, n = bas.n;
  const g = gaussLegendre(nGL);
  const gj = diag === 'gj' ? GJ(alpha, nGJ) : null;
  const gc = gaussLegendre(bas.M);
  const pts = [], rhs = [];
  for (let e = 0; e < nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < bas.M; i++) { pts.push(a + gc.x[i] * hb); rhs.push(0); }
  }
  const A = Array.from({ length: n }, () => new Float64Array(n));
  const Vq = [];
  for (let j = 0; j < nel; j++) {
    const a = bas.edges[j], b = bas.edges[j + 1], hb = b - a;
    const V = new Float64Array(nGL * n);
    for (let i = 0; i < nGL; i++) {
      const vals = bas.evalAll(a + g.x[i] * hb);
      for (let ix = 0; ix < n; ix++) V[i * n + ix] = vals[ix];
    }
    Vq.push(V);
  }
  for (let l = 0; l < n; l++) {
    const x = pts[l];
    const tx = bas.theta ? bas.theta(x) : x;
    const e = Math.min(nel - 1, Math.max(0, Math.floor(nel * tx)));
    for (let j = 0; j <= e; j++) {
      const a = bas.edges[j], b = bas.edges[j + 1], V = Vq[j];
      if (j < e) {
        for (let i = 0; i < nGL; i++) {
          const t = a + g.x[i] * (b - a);
          const c = -(lam / GAMMA(alpha)) * g.w[i] * (b - a) * Math.pow(x - t, alpha - 1) * k1f(x, t);
          const row = A[l], off = i * n;
          for (let ix = 0; ix < n; ix++) row[ix] += c * V[off + ix];
        }
      } else {
        const d1 = x - a;
        if (diag === 'gj') {
          if (d1 > 1e-14) for (let i = 0; i < nGJ; i++) {
            const t = x - d1 * gj.x[i];
            const c = -(lam / GAMMA(alpha)) * Math.pow(d1, alpha) * gj.w[i] * k1f(x, t);
            const vals = bas.evalAll(t), row = A[l];
            for (let ix = 0; ix < n; ix++) row[ix] += c * vals[ix];
          }
        } else {
          const nloc = Math.max(8, nGL);
          const gloc = gaussLegendre(nloc);
          for (let i = 0; i < nloc; i++) {
            const t = a + d1 * gloc.x[i];
            const c = -(lam / GAMMA(alpha)) * d1 * gloc.w[i] * Math.pow(x - t, alpha - 1) * k1f(x, t);
            const vals = bas.evalAll(t), row = A[l];
            for (let ix = 0; ix < n; ix++) row[ix] += c * vals[ix];
          }
        }
      }
    }
    if (mu !== 0) {
      for (let j = 0; j < nel; j++) {
        const a = bas.edges[j], b = bas.edges[j + 1], V = Vq[j];
        for (let i = 0; i < nGL; i++) {
          const t = a + g.x[i] * (b - a);
          const c = -mu * g.w[i] * (b - a) * k2f(x, t);
          const row = A[l], off = i * n;
          for (let ix = 0; ix < n; ix++) row[ix] += c * V[off + ix];
        }
      }
    }
    const Vx = bas.evalAll(x), row = A[l];
    for (let ix = 0; ix < n; ix++) row[ix] += Vx[ix];
    rhs[l] = f(x);
  }
  for (let l = 0; l < n; l++) for (let ix = 0; ix < n; ix++)
    if (!Number.isFinite(A[l][ix])) throw new Error(`NaN in A at (${l},${ix}) pts=${pts[l]}`);
  for (let l = 0; l < n; l++)
    if (!Number.isFinite(rhs[l])) throw new Error(`NaN in rhs at ${l}, x=${pts[l]}`);
  const c = solve(A, rhs);
  return { c, basis: bas, A, pts, rhs };
}

// Gauss-Jacobi (port from lib.mjs)
const gjCache = new Map();
function GJ(a, n) {
  const key = `${a.toFixed(6)}_${n}`;
  if (gjCache.has(key)) return gjCache.get(key);
  // reuse lib's implementation via dynamic import is awkward; port directly
  const A1 = a - 1, A = a - 1;
  const P = (k, x) => {
    if (k === 0) return 1;
    if (k === 1) return (-A1 + (A + 2) * x) / 2;
    let pm1 = 1, p = (-A1 + (A + 2) * x) / 2;
    for (let j = 2; j <= k; j++) {
      const c1 = 2 * j * (j + A) * (2 * j + A - 2);
      const c2 = (2 * j + A - 1) * ((2 * j + A) * (2 * j + A - 2) * x - A1 * A1);
      const c3 = 2 * (j - 1) * (j + A1 - 1) * (2 * j + A);
      const pn = (c2 * p - c3 * pm1) / c1;
      pm1 = p; p = pn;
    }
    return p;
  };
  const dPdx = (k, x) => {
    if (k === 0) return 0;
    const pn = P(k, x), pm1 = P(k - 1, x);
    return (k * (-A1 - (2 * k + A) * x) * pn + 2 * k * (k + A1) * pm1) / ((2 * k + A) * (1 - x * x));
  };
  const evalS = (k, s) => P(k, 2 * s - 1);
  const evaldS = (k, s) => 2 * dPdx(k, 2 * s - 1);
  const nodes = []; const NS = 20000;
  let prev = evalS(n, 0), prevz = 0;
  for (let i = 1; i <= NS; i++) {
    const z = i / NS, cur = evalS(n, z);
    if (prev === 0) nodes.push(prevz);
    else if (prev * cur < 0) {
      let lo = prevz, hi = z, flo = prev;
      for (let it = 0; it < 200; it++) {
        const mid = 0.5 * (lo + hi), fm = evalS(n, mid);
        if (flo * fm <= 0) hi = mid; else { lo = mid; flo = fm; }
        if (hi - lo < 1e-15) break;
      }
      let zr = 0.5 * (lo + hi);
      for (let it = 0; it < 80; it++) {
        const f = evalS(n, zr), fp = evaldS(n, zr);
        if (!isFinite(fp)) break;
        const dz = f / fp; zr -= dz;
        zr = Math.min(1, Math.max(0, zr));
        if (Math.abs(dz) < 1e-16) break;
      }
      nodes.push(zr);
    }
    prev = cur; prevz = z;
  }
  if (nodes.length !== n) throw new Error(`Jacobi roots: ${nodes.length}/${n}`);
  const weights = nodes.map((z) => {
    let s = 0;
    for (let k = 0; k < n; k++) { const v = Math.sqrt(2 * k + a) * evalS(k, z); s += v * v; }
    return 1 / s;
  });
  const r = { x: nodes, w: weights };
  gjCache.set(key, r);
  return r;
}

const results = {};

// ---- (a) Legendre vs Bernoulli, smooth and singular (same everything) ----
function cmpRun({ alpha, uStar, M, Ks, graded, label }) {
  const f = (x) => applyT(uStar, x, alpha, 1, -0.5, k1, k2, 2048, 12, 24);
  const lgs = legendreGS(M);
  const out = [];
  for (const K of Ks) {
    const basL = new BasisAny(K, M, lgs, graded);
    const solL = collocateAny(basL, alpha, 1, -0.5, k1, k2, f, NQ, NQ, 'gj');
    const errL = errors(solL, uStar);
    out.push({ K, N: basL.n, l2: errL.l2, linf: errL.linf, cond: condEst1(solL.A) });
  }
  return { label, alpha, M, graded, rows: out };
}

const uSmooth = (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x;
const uSing = (x) => Math.sqrt(x) + x * x;

results.E5a_legendre_smooth = cmpRun({ alpha: 0.5, uStar: uSmooth, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: null, label: 'Legendre piecewise collocation, smooth, M=4' });
results.E5a2_bernoulli_smooth = cmpRun({ alpha: 0.5, uStar: uSmooth, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: null, label: 'Bernoulli (paper scheme), smooth, M=4' });
results.E5b_legendre_sing = cmpRun({ alpha: 0.5, uStar: uSing, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: 6, label: 'Legendre piecewise collocation, singular graded g=6, M=4' });
results.E5b2_bernoulli_sing = cmpRun({ alpha: 0.5, uStar: uSing, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: 6, label: 'Bernoulli (paper scheme), singular graded g=6, M=4' });

// ---- (b) approximate singular quadrature (plain GL on [a,x]) ----
function approxRun({ alpha, uStar, M, Ks, graded, label }) {
  const f = (x) => applyT(uStar, x, alpha, 1, -0.5, k1, k2, 2048, 12, 24);
  const gs = legendreGS(M); // space is the same; the difference is the quadrature
  const out = [];
  for (const K of Ks) {
    const bas = new BasisAny(K, M, gs, graded);
    const sol = collocateAny(bas, alpha, 1, -0.5, k1, k2, f, NQ, NQ, 'gl');
    const err = errors(sol, uStar);
    out.push({ K, N: bas.n, l2: err.l2, linf: err.linf, cond: condEst1(sol.A) });
  }
  return { label, alpha, M, graded, rows: out };
}
results.E5c_glquad_sing = approxRun({ alpha: 0.5, uStar: uSing, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: 6, label: 'plain GL treatment of the singular weight, graded g=6, M=4' });
results.E5c2_glquad_smooth = approxRun({ alpha: 0.5, uStar: uSmooth, M: 4, Ks: [1, 2, 3, 4, 5, 6], graded: null, label: 'plain GL treatment of the singular weight, smooth, M=4' });

// ---- (d) alpha = 0.7 ----
const uS07 = (x) => Math.pow(x, 0.7) + x * x;
results.E2c_sing_a07 = (() => {
  const f = (x) => applyT(uS07, x, 0.7, 1, -0.5, k1, k2, 2048, 12, 24);
  const out = { label: 'singular u*=x^0.7+x^2, uniform', alpha: 0.7, rows: [] };
  for (const M of [4, 6]) {
    const gs = legendreGS(M); let prev = null;
    for (const K of [1, 2, 3, 4, 5, 6, 7]) {
      const bas = new BasisAny(K, M, gs, null);
      const sol = collocateAny(bas, 0.7, 1, -0.5, k1, k2, f, NQ, NQ, 'gj');
      const err = errors(sol, uS07);
      out.rows.push({ M, K, N: bas.n, l2: err.l2, linf: err.linf, rate: prev ? Math.log2(prev / err.l2) : null, cond: condEst1(sol.A) });
      prev = err.l2;
    }
  }
  return out;
})();
results.E3c_graded_a07 = (() => {
  const f = (x) => applyT(uS07, x, 0.7, 1, -0.5, k1, k2, 2048, 12, 24);
  const out = { label: 'singular u*=x^0.7+x^2, graded gamma=9', alpha: 0.7, rows: [] };
  for (const M of [4, 6]) {
    const gs = legendreGS(M); let prev = null;
    for (const K of [1, 2, 3, 4, 5, 6, 7]) {
      const bas = new BasisAny(K, M, gs, 9);
      const sol = collocateAny(bas, 0.7, 1, -0.5, k1, k2, f, NQ, NQ, 'gj');
      const err = errors(sol, uS07);
      out.rows.push({ M, K, N: bas.n, l2: err.l2, linf: err.linf, rate: prev ? Math.log2(prev / err.l2) : null, cond: condEst1(sol.A) });
      prev = err.l2;
    }
  }
  return out;
})();

// ---- (c) timing at M=6, K=7 ----
(function timing() {
  const alpha = 0.5, M = 6, K = 7;
  const f = (x) => applyT(uSing, x, alpha, 1, -0.5, k1, k2, 2048, 12, 24);
  const gs = legendreGS(M);
  const bas = new BasisAny(K, M, gs, 12);
  const nel = bas.nel, n = bas.n;
  const t0 = performance.now();
  const fvals = [];
  const gc = gaussLegendre(M);
  for (let e = 0; e < nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < M; i++) fvals.push(f(a + gc.x[i] * hb));
  }
  const t1 = performance.now();
  const sol = collocateAny(bas, alpha, 1, -0.5, k1, k2, (x) => fvals[0] && f(x), NQ, NQ, 'gj');
  const t2 = performance.now();
  const err = errors(sol, uSing);
  results.timing = { M, K, N: n, fSeconds: (t1 - t0) / 1000, assembleSolveSeconds: (t2 - t1) / 1000, l2: err.l2 };
})();

writeFileSync('results/paper1_cmp.json', JSON.stringify(results, null, 1));
for (const [k, v] of Object.entries(results)) {
  if (k === 'timing') { console.log('timing', JSON.stringify(v)); continue; }
  console.log('===', k, '|', v.label);
  for (const r of v.rows) console.log(`  K=${r.K} N=${r.N} l2=${r.l2.toExponential(3)} cond=${r.cond.toExponential(2)}`);
}
