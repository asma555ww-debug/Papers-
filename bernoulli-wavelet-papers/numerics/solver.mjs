// ============================================================
// solver.mjs — product-integration collocation for
//   u(x) = f(x) + λ (1/Γ(α)) ∫_0^x (x-t)^{α-1} k1(x,t) u(t) dt
//              + μ ∫_0^1 k2(x,t) u(t) dt
// with Bernoulli wavelet basis on uniform or mapped (graded) partitions.
// ============================================================
import { gaussLegendre, gaussJacobi, solve } from './lib.mjs';

const GAMMA = (z) => { // Lanczos
  const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.PI / (Math.sin(Math.PI * z) * GAMMA(1 - z));
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < 8; i++) x += g[i] / (z + i + 1);
  const t = z + 7.5;
  return Math.sqrt(2 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * x;
};
export { GAMMA };

// GL cache
const glCache = new Map();
function GL(n) {
  if (!glCache.has(n)) glCache.set(n, gaussLegendre(n));
  return glCache.get(n);
}
const gjCache = new Map();
function GJ(a, n) {
  const key = `${a.toFixed(6)}_${n}`;
  if (!gjCache.has(key)) gjCache.set(key, gaussJacobi(a, n));
  return gjCache.get(key);
}

// High-accuracy (T u*)(x) for a smooth u* (used to manufacture f)
export function applyT(uStar, x, alpha, lam, mu, k1, k2, panels = 1024, nGL = 12, nGJ = 24) {
  const g = GL(nGL), gj = GJ(alpha, nGJ);
  // Volterra: int_0^x (x-t)^{a-1} k1(x,t) u*(t) dt / Gamma(a)
  let vol = 0;
  const h = 1 / panels;
  let nel = Math.min(panels - 1, Math.floor(x / h)); // full panels below x
  let rem = x - nel * h;
  if (rem < 0.3 * h && nel > 0) { nel -= 1; rem += h; } // keep last Jacobi panel non-degenerate
  for (let p = 0; p < nel; p++) {
    if (p === 0) { vol += firstPanelVol(x, h, alpha, k1, uStar, g, nGL); continue; }
    const a = p * h, b = a + h;
    for (let i = 0; i < nGL; i++) {
      const t = a + g.x[i] * h, w = g.w[i] * h;
      vol += w * Math.pow(x - t, alpha - 1) * k1(x, t) * uStar(t);
    }
  }
  if (rem > 1e-14) {
    for (let i = 0; i < nGJ; i++) {
      const s = rem * gj.x[i], w = Math.pow(rem, alpha) * gj.w[i]; // int s^{a-1} g(s) ds on [0,rem]
      const t = x - s;
      vol += w * k1(x, t) * uStar(t);
    }
  }
  vol /= GAMMA(alpha);
  // Fredholm
  let fred = 0;
  for (let p = 0; p < panels; p++) {
    if (p === 0) { fred += firstPanelFred(x, h, k2, uStar, g, nGL); continue; }
    const a = p * h, b = a + h;
    for (let i = 0; i < nGL; i++) {
      const t = a + g.x[i] * h, w = g.w[i] * h;
      fred += w * k2(x, t) * uStar(t);
    }
  }
  return uStar(x) - lam * vol - mu * fred; // f = u* - T u*
}

// Assemble and solve the collocation system; returns {c, basis, A, b, pts}
export function collocate({ K, M, gs, alpha, lam, mu, k1, k2, f, basis = null, nGL = 16, nGJ = 16 }) {
  const bas = basis;
  const nel = bas.nel, n = bas.n;
  const g = GL(nGL), gj = GJ(alpha, nGJ), gc = GL(M);
  const pts = [], rhs = [];
  for (let e = 0; e < nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < M; i++) {
      pts.push(a + gc.x[i] * hb);
      rhs.push(0);
    }
  }
  const A = Array.from({ length: n }, () => new Float64Array(n));
  // precompute basis values at per-element GL quadrature nodes (shared by all rows)
  const Vq = []; // Vq[j] = Float64Array(nGJ*n)
  for (let j = 0; j < nel; j++) {
    const a = bas.edges[j], b = bas.edges[j + 1], hb = b - a;
    const V = new Float64Array(nGL * n);
    for (let i = 0; i < nGL; i++) {
      const t = a + g.x[i] * hb;
      const vals = bas.evalAll(t);
      for (let ix = 0; ix < n; ix++) V[i * n + ix] = vals[ix];
    }
    Vq.push(V);
  }
  for (let l = 0; l < n; l++) {
    const x = pts[l];
    const e = Math.min(nel - 1, Math.floor(nel * (bas.theta ? bas.theta(x) : x)));
    for (let j = 0; j <= e; j++) {
      const a = bas.edges[j], b = bas.edges[j + 1], V = Vq[j];
      if (j < e) {
        for (let i = 0; i < nGL; i++) {
          const t = a + g.x[i] * (b - a);
          const c = -(lam / GAMMA(alpha)) * g.w[i] * (b - a) * Math.pow(x - t, alpha - 1) * k1(x, t);
          const off = i * n;
          const row = A[l];
          for (let ix = 0; ix < n; ix++) row[ix] += c * V[off + ix];
        }
      } else {
        const d1 = x - a;
        if (d1 > 1e-14) for (let i = 0; i < nGJ; i++) {
          const t = x - d1 * gj.x[i];
          const c = -(lam / GAMMA(alpha)) * Math.pow(d1, alpha) * gj.w[i] * k1(x, t);
          // basis value at t: recompute (t is x-dependent)
          const vals = bas.evalAll(t);
          const row = A[l];
          for (let ix = 0; ix < n; ix++) row[ix] += c * vals[ix];
        }
      }
    }
    // Fredholm part (uses shared nodes)
    if (mu !== 0) {
      for (let j = 0; j < nel; j++) {
        const a = bas.edges[j], b = bas.edges[j + 1], V = Vq[j];
        for (let i = 0; i < nGL; i++) {
          const t = a + g.x[i] * (b - a);
          const c = -mu * g.w[i] * (b - a) * k2(x, t);
          const off = i * n;
          const row = A[l];
          for (let ix = 0; ix < n; ix++) row[ix] += c * V[off + ix];
        }
      }
    }
    const Vx = bas.evalAll(x);
    const row = A[l];
    for (let ix = 0; ix < n; ix++) row[ix] += Vx[ix];
    rhs[l] = f(x);
  }
  const c = solve(A, rhs);
  return { c, basis: bas, A, pts, rhs };
}

export function evalSol(sol, x) {
  const V = sol.basis.evalAll(x);
  let s = 0;
  for (let i = 0; i < V.length; i++) s += sol.c[i] * V[i];
  return s;
}

export function errors(sol, uExact, nGL = 24) {
  const bas = sol.basis, g = GL(nGL);
  let l2 = 0, linf = 0;
  for (let e = 0; e < bas.nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < nGL; i++) {
      const x = a + g.x[i] * hb;
      const d = evalSol(sol, x) - uExact(x);
      l2 += g.w[i] * hb * d * d;
    }
    for (let i = 0; i < 40; i++) {
      const x = a + (hb * i) / 39;
      linf = Math.max(linf, Math.abs(evalSol(sol, x) - uExact(x)));
    }
  }
  return { l2: Math.sqrt(l2), linf };
}

// Hager-type 1-norm condition estimate
export function condEst1(A) {
  const n = A.length;
  const norm1 = Math.max(...Array.from({ length: n }, (_, j) => A.reduce((s, r) => s + Math.abs(r[j]), 0)));
  // power iteration approximating ||A^{-1}||_1
  let v = new Array(n).fill(1 / Math.sqrt(n));
  let est = 0;
  for (let it = 0; it < 6; it++) {
    const Av = solve(A, v.slice());
    const nrm = Av.reduce((s, x) => s + Math.abs(x), 0);
    est = Math.max(est, nrm);
    if (nrm === 0) break;
    v = Av.map((x) => x / nrm);
  }
  return norm1 * est;
}

// geometric refinement of the first panel [0,h]: resolves the t^falpha
// behaviour of singular manufactured solutions (plain composite GL
// integrates it only algebraically, O(P^{-3/2}) data error)
function firstPanelVol(x, h, alpha, k1, uStar, g, nGL) {
  const msub = 8; let acc = 0;
  const edges = [0];
  for (let q = msub - 1; q >= 1; q--) edges.push(h * Math.pow(2, -q));
  edges.push(h);
  for (let q = 0; q < edges.length - 1; q++) {
    const a = edges[q], L = edges[q + 1] - edges[q];
    for (let i = 0; i < nGL; i++) {
      const t = a + g.x[i] * L, w = g.w[i] * L;
      acc += w * Math.pow(x - t, alpha - 1) * k1(x, t) * uStar(t);
    }
  }
  return acc;
}
function firstPanelFred(x, h, k2, uStar, g, nGL) {
  const msub = 8; let acc = 0;
  const edges = [0];
  for (let q = msub - 1; q >= 1; q--) edges.push(h * Math.pow(2, -q));
  edges.push(h);
  for (let q = 0; q < edges.length - 1; q++) {
    const a = edges[q], L = edges[q + 1] - edges[q];
    for (let i = 0; i < nGL; i++) {
      const t = a + g.x[i] * L, w = g.w[i] * L;
      acc += w * k2(x, t) * uStar(t);
    }
  }
  return acc;
}
