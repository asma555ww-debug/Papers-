// ============================================================
// exp_paper2_adaptive.mjs — REAL adaptive loop for Paper 2:
//   - AdaptiveBasis on arbitrary (bisected) partitions
//   - damped Newton with per-iteration halving counts, c0 option
//   - per-element residual indicators eta_e (exact-operator residual)
//   - Doerfler marking, mapped/plain bisection, full solve-estimate-
//     mark-refine history: #elements, N, eta, true L2 error, effectivity,
//     Newton iterations, halvings, time
//   - Newton multi-start experiment (several c0, halving counts)
// ============================================================
import { gsBernoulli, gaussLegendre, gaussJacobi, solve, polyEval } from './lib.mjs';
import { GAMMA } from './solver.mjs';
import { writeFileSync } from 'fs';

const alpha = 0.5, lam = 1, mu = -0.5, betaNL = 0.1;
const k1f = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2f = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);
const g = (u) => u + betaNL * u * u * u;
const gp = (u) => 1 + 3 * betaNL * u * u;
const GAI = 1 / GAMMA(alpha);

const glCache = new Map();
function GL(n) { if (!glCache.has(n)) glCache.set(n, gaussLegendre(n)); return glCache.get(n); }
const gjCache = new Map();
function GJ(a, n) { const key = a.toFixed(6) + '_' + n; if (!gjCache.has(key)) gjCache.set(key, gaussJacobi(a, n)); return gjCache.get(key); }

// ---------- basis on an ARBITRARY partition ----------
class AdaptiveBasis {
  constructor(edges, M, gs) {
    this.edges = edges; this.M = M; this.gs = gs;
    this.nel = edges.length - 1; this.n = M * this.nel;
    this.theta = null;
    this.sqrtNorm = gs.norm2.map((v) => Math.sqrt(v.num));
  }
  elemOf(x) { // binary search
    let lo = 0, hi = this.nel - 1;
    const E = this.edges;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (E[mid] <= x) lo = mid; else hi = mid - 1; }
    return Math.min(this.nel - 1, Math.max(0, lo));
  }
  evalAll(x) {
    const out = new Array(this.n).fill(0);
    const e = this.elemOf(x);
    const a = this.edges[e], hb = this.edges[e + 1] - a;
    const s = (x - a) / hb;
    const amp = 1 / Math.sqrt(hb);
    for (let m = 0; m < this.M; m++) out[e * this.M + m] = amp * polyEval(this.gs.vecs[m], s) / this.sqrtNorm[m];
    return out;
  }
  evalU(c, x) {
    const e = this.elemOf(x);
    const a = this.edges[e], hb = this.edges[e + 1] - a;
    const s = (x - a) / hb, amp = 1 / Math.sqrt(hb);
    let sum = 0;
    for (let m = 0; m < this.M; m++) sum += c[e * this.M + m] * amp * polyEval(this.gs.vecs[m], s) / this.sqrtNorm[m];
    return sum;
  }
}

// ---------- exact nonlinear operator, high order (first-panel refined) ----------
function applyTnl_hp(phi, u, x, panels = 2048, nGL = 12, nGJ = 24, refineFirst = 0) {
  const gl = GL(nGL), gj = GJ(alpha, nGJ);
  const h = 1 / panels;
  let nel = Math.min(panels - 1, Math.floor(x / h));
  let rem = x - nel * h;
  if (rem < 0.3 * h && nel > 0) { nel -= 1; rem += h; }
  let vol = 0;
  for (let p = 0; p < nel; p++) {
    const a = p * h;
    if (p === 0 && refineFirst > 0) {
      const edges = [0]; for (let i = refineFirst; i >= 1; i--) edges.push(h * Math.pow(2, -(i - 1)));
      for (let q = 0; q < edges.length - 1; q++) {
        const aa = edges[q], L = edges[q + 1] - aa;
        for (let i = 0; i < nGL; i++) {
          const t = aa + gl.x[i] * L, w = gl.w[i] * L;
          vol += w * Math.pow(x - t, alpha - 1) * k1f(x, t) * phi(t);
        }
      }
    } else {
      for (let i = 0; i < nGL; i++) {
        const t = a + gl.x[i] * h, w = gl.w[i] * h;
        vol += w * Math.pow(x - t, alpha - 1) * k1f(x, t) * phi(t);
      }
    }
  }
  if (rem > 1e-14) {
    for (let i = 0; i < nGJ; i++) {
      const s = rem * gj.x[i], w = Math.pow(rem, alpha) * gj.w[i];
      const t = x - s;
      vol += w * k1f(x, t) * phi(t);
    }
  }
  vol *= GAI;
  let fred = 0;
  for (let p = 0; p < panels; p++) {
    const a = p * h;
    if (p === 0 && refineFirst > 0) {
      const edges = [0]; for (let i = refineFirst; i >= 1; i--) edges.push(h * Math.pow(2, -(i - 1)));
      for (let q = 0; q < edges.length - 1; q++) {
        const aa = edges[q], L = edges[q + 1] - aa;
        for (let i = 0; i < nGL; i++) {
          const t = aa + gl.x[i] * L, w = gl.w[i] * L;
          fred += w * k2f(x, t) * u(t);
        }
      }
    } else {
      for (let i = 0; i < nGL; i++) {
        const t = a + gl.x[i] * h, w = gl.w[i] * h;
        fred += w * k2f(x, t) * u(t);
      }
    }
  }
  return { vol, fred };
}

// ---------- damped Newton on an arbitrary partition ----------
function newtonSolveAd({ basis, gs, alpha: a, lam, mu, gp: gpf, g: gf, f, c0 = null, nGL = 24, nGJ = 24, tol = 1e-12, maxit = 30 }) {
  const bas = basis, nel = bas.nel, n = bas.n, M = bas.M;
  const gl = GL(nGL), gj = GJ(a, nGJ), gc = GL(M);
  const pts = [];
  for (let e = 0; e < nel; e++) {
    const A = bas.edges[e], hb = bas.edges[e + 1] - A;
    for (let i = 0; i < M; i++) pts.push(A + gc.x[i] * hb);
  }
  // per-element quadrature values of all basis functions
  const Vq = [];
  for (let j = 0; j < nel; j++) {
    const A = bas.edges[j], B = bas.edges[j + 1], hb = B - A;
    const V = new Float64Array(nGL * n);
    for (let i = 0; i < nGL; i++) {
      const t = A + gl.x[i] * hb;
      const vals = bas.evalAll(t);
      for (let ix = 0; ix < n; ix++) V[i * n + ix] = vals[ix];
    }
    Vq.push({ a: A, hb, V });
  }
  const c = c0 ? Float64Array.from(c0) : new Float64Array(n);
  const uAt = (t) => { const V = bas.evalAll(t); let s = 0; for (let i = 0; i < n; i++) s += c[i] * V[i]; return s; };
  const fvals = pts.map((x) => f(x));

  function assemble() {
    const U = [], Gu = [], Gp = [];
    for (let j = 0; j < nel; j++) {
      const { V } = Vq[j];
      const u = new Float64Array(nGL), gu = new Float64Array(nGL), gpu = new Float64Array(nGL);
      for (let i = 0; i < nGL; i++) {
        let s = 0; const off = i * n;
        for (let ix = 0; ix < n; ix++) s += c[ix] * V[off + ix];
        u[i] = s; gu[i] = gf(s); gpu[i] = gpf(s);
      }
      U.push(u); Gu.push(gu); Gp.push(gpu);
    }
    const F = new Float64Array(n);
    const J = Array.from({ length: n }, () => new Float64Array(n));
    for (let l = 0; l < n; l++) {
      const x = pts[l], e = bas.elemOf(x);
      const row = J[l];
      let vol = 0;
      for (let j = 0; j <= e; j++) {
        const { a, hb, V } = Vq[j];
        if (j < e) {
          const gu = Gu[j], gpu = Gp[j];
          for (let i = 0; i < nGL; i++) {
            const t = a + gl.x[i] * hb, w = gl.w[i] * hb;
            const s = Math.pow(x - t, alpha - 1) * k1f(x, t);
            vol += w * s * gu[i];
            const d = s * gpu[i]; const off = i * n;
            for (let ix = 0; ix < n; ix++) row[ix] -= GAI * lam * w * d * V[off + ix];
          }
        } else {
          const d1 = x - a;
          if (d1 > 1e-14) for (let i = 0; i < nGJ; i++) {
            const t = x - d1 * gj.x[i], w = Math.pow(d1, alpha) * gj.w[i];
            const s = k1f(x, t); const uu = uAt(t);
            vol += w * s * gf(uu);
            const d = s * gpf(uu);
            const vals = bas.evalAll(t);
            for (let ix = 0; ix < n; ix++) row[ix] -= GAI * lam * w * d * vals[ix];
          }
        }
      }
      let Fv = -GAI * lam * vol;
      if (mu !== 0) {
        for (let j = 0; j < nel; j++) {
          const { hb, V, a } = Vq[j];
          const u = U[j];
          for (let i = 0; i < nGL; i++) {
            const w = gl.w[i] * hb, t = a + gl.x[i] * hb;
            Fv -= mu * w * k2f(x, t) * u[i];
            const kw = mu * w * k2f(x, t); const off = i * n;
            for (let ix = 0; ix < n; ix++) row[ix] -= kw * V[off + ix];
          }
        }
      }
      const Vx = bas.evalAll(x);
      for (let ix = 0; ix < n; ix++) { row[ix] += Vx[ix]; Fv += c[ix] * Vx[ix]; }
      F[l] = Fv - fvals[l];
    }
    return { F, J };
  }

  let it = 0, resn = Infinity;
  const hist = [], halvings = [];
  for (it = 1; it <= maxit; it++) {
    const { F, J } = assemble();
    resn = 0;
    for (let l = 0; l < n; l++) resn = Math.max(resn, Math.abs(F[l]));
    hist.push(resn);
    if (resn < tol) break;
    const dc = solve(J, Array.from(F));
    const cOld = Float64Array.from(c);
    let lamD = 1, hv = 0;
    for (let tries = 0; tries < 10; tries++) {
      for (let i = 0; i < n; i++) c[i] = cOld[i] - lamD * dc[i];
      const { F: F2 } = assemble();
      let rn = 0;
      for (let l = 0; l < n; l++) rn = Math.max(rn, Math.abs(F2[l]));
      if (rn <= resn * (1 - 1e-4 * lamD) || lamD < 1e-3) break;
      lamD /= 2; hv++;
    }
    halvings.push(hv);
  }
  return { c, pts, iters: it, resHist: hist, halvings, converged: resn < tol, basis: bas };
}

// ---------- per-element residual indicators ----------
function indicators({ basis, c, gs, f, nGL = 16, panels = 1024, refineFirst = 0 }) {
  const bas = basis, gl = GL(nGL);
  const eta2 = new Array(bas.nel).fill(0);
  for (let e = 0; e < bas.nel; e++) {
    const A = bas.edges[e], B = bas.edges[e + 1], hb = B - A;
    let s2 = 0;
    for (let i = 0; i < nGL; i++) {
      const x = A + gl.x[i] * hb, w = gl.w[i] * hb;
      const un = bas.evalU(c, x);
      const { vol, fred } = applyTnl_hp((t) => g(bas.evalU(c, t)), (t) => bas.evalU(c, t), x, panels, 12, 24, refineFirst);
      const R = un - lam * vol - mu * fred - f(x);
      s2 += w * R * R;
    }
    eta2[e] = s2;
  }
  let tot = 0; for (const v of eta2) tot += v;
  return { eta2, eta: Math.sqrt(tot) };
}

// ---------- true error ----------
function errL2(bas, c, uStar, nGL = 24) {
  const gl = GL(nGL);
  let s2 = 0, linf = 0;
  for (let e = 0; e < bas.nel; e++) {
    const A = bas.edges[e], hb = bas.edges[e + 1] - A;
    for (let i = 0; i < nGL; i++) {
      const x = A + gl.x[i] * hb, w = gl.w[i] * hb;
      const d = bas.evalU(c, x) - uStar(x);
      s2 += w * d * d;
      if (Math.abs(d) > linf) linf = Math.abs(d);
    }
  }
  return { l2: Math.sqrt(s2), linf };
}

// ---------- manufactured f ----------
function makeF(uStar, refineFirst) {
  return (x) => {
    const { vol, fred } = applyTnl_hp((t) => g(uStar(t)), uStar, x, 2048, 12, 24, refineFirst);
    return uStar(x) - lam * vol - mu * fred;
  };
}

// ============================================================
// Experiment A: adaptive loop, singular solution, M=4, start nel=4
// ============================================================
const uSing = (x) => Math.sqrt(x) + x * x;
const fS = makeF(uSing, 8);
const M = 4, theta = 0.5, tol = 1e-5, maxIter = 18;
const gsB = gsBernoulli(M);
let edges = [0, 0.25, 0.5, 0.75, 1];
const hist = [];
const t0 = Date.now();
for (let iter = 0; iter <= maxIter; iter++) {
  const bas = new AdaptiveBasis(edges, M, gsB);
  const tS = Date.now();
  const sol = newtonSolveAd({ basis: bas, gs: gsB, alpha, lam, mu, gp, g, f: fS, c0: null, tol, maxit: 30 });
  const solveMs = Date.now() - tS;
  const ind = indicators({ basis: bas, c: sol.c, gs: gsB, f: fS, nGL: 16, refineFirst: 0 });
  const err = errL2(bas, sol.c, uSing, 24);
  hist.push({
    iter, nel: bas.nel, N: bas.n, eta: ind.eta, l2: err.l2, linf: err.linf,
    eff: err.l2 / ind.eta, newtonIters: sol.iters, halvings: sol.halvings,
    solveMs, totalMs: Date.now() - t0, converged: sol.converged,
  });
  console.log(`iter ${iter}: nel=${bas.nel} N=${bas.n} eta=${ind.eta.toExponential(3)} l2=${err.l2.toExponential(3)} eff=${(err.l2 / ind.eta).toFixed(3)} it=${sol.iters} hv=[${sol.halvings}] ${solveMs}ms`);
  if (ind.eta <= tol) { hist[hist.length - 1].terminated = true; break; }
  // Doerfler marking
  const idx = Array.from({ length: bas.nel }, (_, i) => i).sort((p, q) => ind.eta2[q] - ind.eta2[p]);
  let acc = 0; const mark = [];
  for (const i of idx) { mark.push(i); acc += ind.eta2[i]; if (acc >= theta * ind.eta ** 2) break; }
  // refine: bisect marked elements
  const newEdges = [];
  const markSet = new Set(mark);
  for (let e = 0; e < bas.nel; e++) {
    const A = bas.edges[e], B = bas.edges[e + 1];
    newEdges.push(A);
    if (markSet.has(e)) newEdges.push((A + B) / 2);
  }
  newEdges.push(1);
  edges = newEdges;
}
// ============================================================
// Experiment B: uniform-mesh reference, M=4, singular (error vs N)
// ============================================================
const uniRows = [];
for (const K of [2, 3, 4, 5, 6]) {
  const edgesU = Array.from({ length: 2 ** K + 1 }, (_, j) => j / 2 ** K);
  const bas = new AdaptiveBasis(edgesU, M, gsB);
  const sol = newtonSolveAd({ basis: bas, gs: gsB, alpha, lam, mu, gp, g, f: fS, tol: 1e-12, maxit: 30 });
  const ind = indicators({ basis: bas, c: sol.c, gs: gsB, f: fS, nGL: 16, refineFirst: 0 });
  const err = errL2(bas, sol.c, uSing, 24);
  uniRows.push({ K, nel: bas.nel, N: bas.n, l2: err.l2, eta: ind.eta, eff: err.l2 / ind.eta, it: sol.iters });
  console.log(`uniform K=${K}: N=${bas.n} l2=${err.l2.toExponential(3)} eff=${(err.l2 / ind.eta).toFixed(3)}`);
}

// ============================================================
// Experiment C: Newton multi-start, M=3, K=4, smooth solution
// ============================================================
const uSm = (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x;
const fSm = makeF(uSm, 0);
const M3 = 3;
const gs3 = gsBernoulli(M3);
const edges3 = Array.from({ length: 17 }, (_, j) => j / 16);
const bas3 = new AdaptiveBasis(edges3, M3, gs3);
const n3 = bas3.n;
// deterministic pseudo-random start
const lcg = (() => { let s = 123456789; return () => (s = (1103515245 * s + 12345) % 2147483648) / 2147483648; })();
const starts = {
  zero: new Float64Array(n3),
  half: new Float64Array(n3).fill(0.5),
  ones: new Float64Array(n3).fill(1),
  random: new Float64Array(Array.from({ length: n3 }, () => 2 * (lcg() - 0.5))),
  large: new Float64Array(n3).fill(5),
};
const multi = [];
for (const [name, c0] of Object.entries(starts)) {
  const sol = newtonSolveAd({ basis: bas3, gs: gs3, alpha, lam, mu, gp, g, f: fSm, c0, tol: 1e-12, maxit: 40 });
  multi.push({ name, iters: sol.iters, halvings: sol.halvings, converged: sol.converged, final: sol.resHist[sol.resHist.length - 1], hist: sol.resHist });
  console.log(`start=${name}: iters=${sol.iters} halvings=[${sol.halvings}] final=${sol.final?.toExponential(2)} conv=${sol.converged}`);
}

writeFileSync('results/paper2_adaptive.json', JSON.stringify({ adaptive: hist, uniform: uniRows, multistart: multi, params: { M, theta, tol, alpha, lam, mu, betaNL } }, null, 1));
console.log('saved results/paper2_adaptive.json');
