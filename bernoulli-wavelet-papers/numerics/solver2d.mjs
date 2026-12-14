// ============================================================
// solver2d.mjs — tensor-product Bernoulli wavelet collocation for
//   u(x1,x2) = f + lam*(1/Γ(α)^2) ∫∫ (x1-t1)^{α-1}(x2-t2)^{α-1} k(x,t) u(t) dt
//              + mu * ∫∫_{[0,1]^2} k2(x,t) u(t) dt,   x,t ∈ [0,1]^2.
// Tensor basis V⊗V (1D Bernoulli wavelets per variable), collocation at
// tensor Gauss points. Uniform mode: exact per-variable moment split
// k(x,t) = k(x,x) + κ(x,t). Graded mode: full composite quadrature.
// ============================================================
import { Basis, gaussLegendre, gaussJacobi, solve } from './lib.mjs';
import { GAMMA } from './solver.mjs';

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
const polyV = (v, x) => { let s = 0, p = 1; for (const c of v) { s += c.num * p; p *= x; } return s; };

export class TenSpace {
  constructor(K, M, gs, graded = null) {
    this.b = graded
      ? new Basis(K, M, gs, (t) => Math.pow(t, 1 / graded), (x) => Math.pow(x, graded))
      : new Basis(K, M, gs);
    this.n1 = this.b.n;
    this.nel = this.b.nel;
    this.N = this.n1 * this.n1;
    this.graded = graded;
    this.theta = graded ? (t) => Math.pow(t, 1 / graded) : null;
    this.M = M;
    const g = GL(M);
    this.pts = []; // {x, e}
    for (let e = 0; e < this.nel; e++) {
      const a = this.b.edges[e], w = this.b.edges[e + 1] - a;
      for (let i = 0; i < M; i++) this.pts.push({ x: a + g.x[i] * w, e });
    }
  }
  // scalar basis value psi_i(t), i = j*M+m
  psi(i, t) {
    const b = this.b, M = this.M;
    const tt = this.theta ? this.theta(t) : t;
    let j = Math.floor(b.nel * tt);
    if (j < 0) j = 0; if (j > b.nel - 1) j = b.nel - 1;
    if (j !== Math.floor(i / M)) return 0;
    const s = b.nel * tt - j;
    return Math.sqrt(b.nel) * polyV(b.gs.vecs[i % M], s) / b.sqrtNorm[i % M];
  }
  // values of all M basis functions of element j at t
  elemVals(j, t) {
    const b = this.b, M = this.M;
    const tt = this.theta ? this.theta(t) : t;
    let je = Math.floor(b.nel * tt);
    if (je < 0) je = 0; if (je > b.nel - 1) je = b.nel - 1;
    const out = new Array(M).fill(0);
    if (je !== j) return out;
    const s = b.nel * tt - je, amp = Math.sqrt(b.nel);
    for (let m = 0; m < M; m++) out[m] = amp * polyV(b.gs.vecs[m], s) / b.sqrtNorm[m];
    return out;
  }
  // 1D pieces for ∫_0^x (x-t)^{α-1} g(t) dt: full elements (GL) + partial (GJ)
  pieces1d(x, nGL, nGJ, alpha) {
    const out = [];
    for (let e = 0; e < this.nel; e++) {
      const a = this.b.edges[e], bE = this.b.edges[e + 1];
      if (bE <= x - 1e-14) out.push({ e, a, b: bE, type: 'full' });
      else if (a < x - 1e-14) out.push({ e, a, b: x, type: 'part' });
    }
    const gl = GL(nGL), gj = GJ(alpha, nGJ);
    for (const p of out) {
      p.nodes = [];
      if (p.type === 'full') {
        const h = p.b - p.a;
        for (let i = 0; i < nGL; i++) {
          const t = p.a + gl.x[i] * h;
          p.nodes.push({ t, w: gl.w[i] * h * Math.pow(x - t, alpha - 1) });
        }
      } else {
        const L = p.b - p.a;
        for (let i = 0; i < nGJ; i++) {
          const t = p.b - gj.x[i] * L;
          p.nodes.push({ t, w: Math.pow(L, alpha) * gj.w[i] });
        }
      }
    }
    return out;
  }
}

// Assemble and solve. mode 'moments' (uniform): k(x,t)=k(x,x)+κ with exact
// per-variable moments for the leading part; mode 'composite': full composite.
export function collocate2d({ K, M, gs, alpha, lam, mu, k, k2, f, graded = null, mode = null, nGL = 10, nGJ = 12, nM = 12 }) {
  const S = new TenSpace(K, M, gs, graded);
  const mmode = mode || (graded ? 'composite' : 'moments');
  const N = S.N, n1 = S.n1, Mm = M, nel = S.nel;
  const G2 = GAMMA(alpha) * GAMMA(alpha);
  // exact per-variable moments: Mtab[i][p] = ∫_0^{x_p} (x_p-t)^{α-1} psi_i(t) dt
  let Mtab = null;
  if (mmode === 'moments') {
    const gjM = GJ(alpha, nM), glM = GL(nM);
    Mtab = Array.from({ length: n1 }, () => new Float64Array(n1));
    for (let i = 0; i < n1; i++) {
      const je = Math.floor(i / Mm);
      const a = S.b.edges[je], bE = S.b.edges[je + 1];
      for (let p = 0; p < n1; p++) {
        const x = S.pts[p].x;
        let acc = 0;
        if (x >= bE - 1e-14) {
          const h = bE - a;
          for (let q = 0; q < nM; q++) {
            const t = a + glM.x[q] * h;
            acc += glM.w[q] * h * Math.pow(x - t, alpha - 1) * S.psi(i, t);
          }
        } else if (x > a + 1e-14) {
          const L = x - a;
          for (let q = 0; q < nM; q++) {
            const t = x - gjM.x[q] * L;
            acc += Math.pow(L, alpha) * gjM.w[q] * S.psi(i, t);
          }
        }
        Mtab[i][p] = acc;
      }
    }
  }
  const A = [], rhs = new Array(N);
  for (let p1 = 0; p1 < n1; p1++) {
    for (let p2 = 0; p2 < n1; p2++) {
      const row = p1 * n1 + p2;
      const x1 = S.pts[p1].x, x2 = S.pts[p2].x;
      const pieces1 = S.pieces1d(x1, nGL, nGJ, alpha);
      const pieces2 = S.pieces1d(x2, nGL, nGJ, alpha);
      const volRaw = new Float64Array(N); // ∫∫ w1 w2 [κ or k] ψ dt (no 1/Γ²)
      const fred = new Float64Array(N);
      // Volterra part, tensor-node accumulation (O(M^2) per node)
      for (const P1 of pieces1) {
        const w1 = P1.nodes, e1 = P1.e;
        const V1 = w1.map((nd) => S.elemVals(e1, nd.t));
        for (const P2 of pieces2) {
          const w2 = P2.nodes, e2 = P2.e;
          const V2 = w2.map((nd) => S.elemVals(e2, nd.t));
          for (let r = 0; r < w1.length; r++) {
            const t1 = w1[r].t, wv1 = w1[r].w, v1 = V1[r];
            if (wv1 === 0) continue;
            for (let s = 0; s < w2.length; s++) {
              const t2 = w2[s].t, wv2 = w2[s].w, v2 = V2[s];
              if (wv2 === 0) continue;
              const kk = mmode === 'moments'
                ? k(x1, x2, t1, t2) - k(x1, x2, x1, x2)
                : k(x1, x2, t1, t2);
              const w = wv1 * wv2 * kk;
              if (w === 0) continue;
              for (let m1 = 0; m1 < Mm; m1++) {
                const b1 = w * v1[m1];
                if (b1 === 0) continue;
                const base = (e1 * Mm + m1) * n1;
                for (let m2 = 0; m2 < Mm; m2++) volRaw[base + e2 * Mm + m2] += b1 * v2[m2];
              }
            }
          }
        }
      }
      // Fredholm part over [0,1]^2 (on the actual partition)
      const glF = GL(nGL);
      for (let e1 = 0; e1 < nel; e1++) {
        const a1 = S.b.edges[e1], h1 = S.b.edges[e1 + 1] - a1;
        const V1 = glF.x.map((g) => S.elemVals(e1, a1 + g * h1));
        for (let e2 = 0; e2 < nel; e2++) {
          const a2 = S.b.edges[e2], h2 = S.b.edges[e2 + 1] - a2;
          const V2 = glF.x.map((g) => S.elemVals(e2, a2 + g * h2));
          for (let r = 0; r < nGL; r++) {
            const t1 = a1 + glF.x[r] * h1, v1 = V1[r];
            for (let s = 0; s < nGL; s++) {
              const t2 = a2 + glF.x[s] * h2, v2 = V2[s];
              const w = glF.w[r] * h1 * glF.w[s] * h2 * k2(x1, x2, t1, t2);
              for (let m1 = 0; m1 < Mm; m1++) {
                const b1 = w * v1[m1], base = (e1 * Mm + m1) * n1;
                for (let m2 = 0; m2 < Mm; m2++) fred[base + e2 * Mm + m2] += b1 * v2[m2];
              }
            }
          }
        }
      }
      // row: A[row][col] = ψ_col(x) − lam*vol/Γ² − mu*fred
      const kxx = mmode === 'moments' ? k(x1, x2, x1, x2) : 0;
      const rowA = new Float64Array(N);
      for (let i1 = 0; i1 < n1; i1++) {
        const v1x = S.psi(i1, x1);
        if (v1x === 0 && mmode === 'moments' && Mtab[i1][p1] === 0) { /* still need col for i2 loop */ }
        for (let i2 = 0; i2 < n1; i2++) {
          const col = i1 * n1 + i2;
          const v2x = S.psi(i2, x2);
          let vol = mmode === 'moments'
            ? (kxx * Mtab[i1][p1] * Mtab[i2][p2] + volRaw[col]) / G2
            : volRaw[col] / G2;
          rowA[col] = v1x * v2x - lam * vol - mu * fred[col];
        }
      }
      rhs[row] = f(x1, x2);
      A.push(rowA);
    }
  }
  const coeff = solve(A.map((r) => Array.from(r)), rhs);
  return { S, coeff, A };
}

export function evalU2(sol, x1, x2) {
  const { S, coeff } = sol, n1 = S.n1;
  let s = 0;
  for (let i1 = 0; i1 < n1; i1++) {
    const v1 = S.psi(i1, x1);
    if (v1 === 0) continue;
    for (let i2 = 0; i2 < n1; i2++) {
      const v2 = S.psi(i2, x2);
      if (v2 === 0) continue;
      s += coeff[i1 * n1 + i2] * v1 * v2;
    }
  }
  return s;
}

export function errL2_2d(sol, uStar, nGL = 4) {
  const { S } = sol, g = GL(nGL);
  let acc = 0, einf = 0;
  for (let e1 = 0; e1 < S.nel; e1++) for (let e2 = 0; e2 < S.nel; e2++) {
    const a1 = S.b.edges[e1], h1 = S.b.edges[e1 + 1] - a1;
    const a2 = S.b.edges[e2], h2 = S.b.edges[e2 + 1] - a2;
    for (let r = 0; r < nGL; r++) for (let s = 0; s < nGL; s++) {
      const x1 = a1 + g.x[r] * h1, x2 = a2 + g.x[s] * h2;
      const w = g.w[r] * h1 * g.w[s] * h2;
      const d = evalU2(sol, x1, x2) - uStar(x1, x2);
      acc += w * d * d;
      einf = Math.max(einf, Math.abs(d));
    }
  }
  return { l2: Math.sqrt(acc), linf: einf };
}

// T u* (2D) for manufacturing f, composite quadrature
export function applyT2(uStar, x1, x2, { alpha, lam, mu, k, k2, nel = 8, nGL = 10, nGJ = 12 }) {
  const gl = GL(nGL), gj = GJ(alpha, nGJ);
  let vol = 0;
  const pieces = (x) => {
    const out = [];
    for (let e = 0; e < nel; e++) {
      const a = e / nel, b = (e + 1) / nel;
      if (b <= x - 1e-14) out.push({ a, b, type: 'full' });
      else if (a < x - 1e-14) out.push({ a, b: x, type: 'part' });
    }
    return out;
  };
  for (const p1 of pieces(x1)) {
    for (const p2 of pieces(x2)) {
      const r1 = p1.type === 'full' ? gl : gj;
      const r2 = p2.type === 'full' ? gl : gj;
      for (let r = 0; r < r1.x.length; r++) {
        let t1, w1;
        if (p1.type === 'full') {
          t1 = p1.a + gl.x[r] * (p1.b - p1.a);
          w1 = gl.w[r] * (p1.b - p1.a) * Math.pow(x1 - t1, alpha - 1);
        } else {
          t1 = p1.b - gj.x[r] * (p1.b - p1.a);
          w1 = Math.pow(p1.b - p1.a, alpha) * gj.w[r];
        }
        for (let s = 0; s < r2.x.length; s++) {
          let t2, w2;
          if (p2.type === 'full') {
            t2 = p2.a + gl.x[s] * (p2.b - p2.a);
            w2 = gl.w[s] * (p2.b - p2.a) * Math.pow(x2 - t2, alpha - 1);
          } else {
            t2 = p2.b - gj.x[s] * (p2.b - p2.a);
            w2 = Math.pow(p2.b - p2.a, alpha) * gj.w[s];
          }
          vol += w1 * w2 * k(x1, x2, t1, t2) * uStar(t1, t2);
        }
      }
    }
  }
  vol /= GAMMA(alpha) * GAMMA(alpha);
  let fred = 0;
  for (let e1 = 0; e1 < nel; e1++) for (let e2 = 0; e2 < nel; e2++) {
    for (let r = 0; r < nGL; r++) for (let s = 0; s < nGL; s++) {
      const t1 = (e1 + gl.x[r]) / nel, t2 = (e2 + gl.x[s]) / nel;
      fred += (gl.w[r] / nel) * (gl.w[s] / nel) * k2(x1, x2, t1, t2) * uStar(t1, t2);
    }
  }
  return lam * vol + mu * fred;
}

// cyclic Jacobi eigenvalues of a symmetric matrix (for spectral plots/tables)
export function jacobiEigen(Sin, tol = 1e-13, maxSweep = 100) {
  const n = Sin.length;
  const A = Sin.map((r) => Float64Array.from(r));
  for (let sweep = 0; sweep < maxSweep; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (Math.sqrt(off) < tol) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
        for (let i = 0; i < n; i++) {
          const aip = A[i][p], aiq = A[i][q];
          A[i][p] = cs * aip - sn * aiq; A[i][q] = sn * aip + cs * aiq;
        }
        for (let i = 0; i < n; i++) {
          const api = A[p][i], aqi = A[q][i];
          A[p][i] = cs * api - sn * aqi; A[q][i] = sn * api + cs * aqi;
        }
      }
    }
  }
  return Array.from({ length: n }, (_, i) => Math.abs(A[i][i])).sort((a, b) => b - a);
}

// one-sided (Hestenes) Jacobi SVD: singular values of an n x m matrix,
// with high relative accuracy for small singular values
export function jacobiSVD(Tin, maxSweep = 40) {
  const n = Tin.length, m = Tin[0].length;
  const col = Array.from({ length: m }, (_, j) => Float64Array.from(Tin.map((r) => r[j])));
  const norm = (v) => { let s = 0; for (const x of v) s += x * x; return s; };
  for (let sweep = 0; sweep < maxSweep; sweep++) {
    let off = 0;
    for (let p = 0; p < m - 1; p++) for (let q = p + 1; q < m; q++) {
      const cp = col[p], cq = col[q];
      let app = 0, aqq = 0, apq = 0;
      for (let i = 0; i < n; i++) { app += cp[i] * cp[i]; aqq += cq[i] * cq[i]; apq += cp[i] * cq[i]; }
      if (app === 0 || aqq === 0) continue;
      if (Math.abs(apq) <= 1e-16 * Math.sqrt(app * aqq)) continue;
      off += apq * apq;
      const tau = (aqq - app) / (2 * apq);
      const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(tau * tau + 1));
      const cs = 1 / Math.sqrt(t * t + 1), sn = cs * t;
      for (let i = 0; i < n; i++) {
        const x = cp[i], y = cq[i];
        cp[i] = cs * x - sn * y; cq[i] = sn * x + cs * y;
      }
    }
    if (off === 0) break;
  }
  return col.map((c) => Math.sqrt(norm(c))).sort((a, b) => b - a);
}
