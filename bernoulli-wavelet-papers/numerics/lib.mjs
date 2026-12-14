// ============================================================
// lib.mjs — Core numerics for Bernoulli wavelet collocation
// Exact rational Gram–Schmidt Bernoulli polynomials, Gauss–Legendre
// and Gauss–Jacobi quadrature, wavelet bases (uniform & mapped),
// dense linear solver.
// ============================================================

// ---------- exact rationals ----------
const gcd = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) { [a, b] = [b, a % b]; } return a; };
export class Fr {
  constructor(n, d = 1n) {
    if (d === 0n) throw new Error('zero denom');
    if (d < 0n) { n = -n; d = -d; }
    const g = gcd(n, d) || 1n;
    this.n = n / g; this.d = d / g;
  }
  add(o) { return new Fr(this.n * o.d + o.n * this.d, this.d * o.d); }
  sub(o) { return new Fr(this.n * o.d - o.n * this.d, this.d * o.d); }
  mul(o) { return new Fr(this.n * o.n, this.d * o.d); }
  div(o) { if (o.n === 0n) throw new Error('div0'); return new Fr(this.n * o.d, this.d * o.n); }
  get num() { return Number(this.n) / Number(this.d); }
  toString() { return this.d === 1n ? `${this.n}` : `${this.n}/${this.d}`; }
}
const BI = (k) => BigInt(k);
const binom = (n, k) => { let r = 1n; for (let i = 0; i < k; i++) r = r * BI(n - i) / BI(i + 1); return r; };

// ---------- Bernoulli numbers / polynomials (exact) ----------
export function bernoulliNumbers(mMax) {
  const B = [new Fr(1n), new Fr(-1n, 2n)];
  for (let m = 2; m <= mMax; m++) {
    let s = new Fr(0n);
    for (let k = 0; k <= m - 1; k++) s = s.add(new Fr(binom(m + 1, k)).mul(B[k]));
    B.push(s.mul(new Fr(-1n, BI(m + 1))));
  }
  return B;
}
export function bernoulliPoly(m, B) {
  const c = [];
  for (let k = 0; k <= m; k++) c.push(new Fr(binom(m, k)).mul(B[m - k]));
  return c;
}
const polyInner = (p, q) => {
  let s = new Fr(0n);
  for (let i = 0; i < p.length; i++) for (let j = 0; j < q.length; j++)
    s = s.add(p[i].mul(q[j]).div(new Fr(BI(i + j + 1))));
  return s;
};

// Gram–Schmidt of {B_0..B_{M-1}} in L2(0,1): orthonormal polys phi_m = vecs[m]/sqrt(norm2[m])
export function gsBernoulli(M) {
  const B = bernoulliNumbers(M);
  const vecs = [], norm2 = [];
  for (let m = 0; m < M; m++) {
    let v = bernoulliPoly(m, B);
    for (let j = 0; j < m; j++) {
      const c = polyInner(v, vecs[j]).div(norm2[j]);
      // v -= c * vecs[j]
      v = v.map((x, i) => x.sub(c.mul(vecs[j][i] ?? new Fr(0n))));
    }
    vecs.push(v); norm2.push(polyInner(v, v));
  }
  return { vecs, norm2 };
}
export const polyEval = (v, x) => { let s = 0, p = 1; for (const c of v) { s += (typeof c === 'object' ? c.num : c) * p; p *= x; } return s; };

// ---------- Gauss–Legendre on [0,1] ----------
export function gaussLegendre(n) {
  const x = [], w = [];
  for (let i = 0; i < n; i++) {
    let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5));
    let dp = 0;
    for (let it = 0; it < 100; it++) {
      let p0 = 1, p1 = z;
      for (let k = 2; k <= n; k++) { const p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2; }
      dp = n * (z * p1 - p0) / (z * z - 1);
      const dz = p1 / dp; z -= dz; if (Math.abs(dz) < 1e-15) break;
    }
    x.push((1 - z) / 2);
    w.push(1 / ((1 - z * z) * dp * dp)); // = W_{[-1,1]}/2 mapped to [0,1]
  }
  return { x, w };
}

// ---------- Gauss–Jacobi, weight s^{a-1} on [0,1], 0<a<=1 ----------
// Shifted Jacobi P_k^{(0,a-1)}(2s-1). Standard recurrence:
// 2n(n+A)(2n+A-2) P_n = (2n+A-1)[(2n+A)(2n+A-2)x + A0^2-A1^2] P_{n-1}
//                        - 2(n+A0-1)(n+A1-1)(2n+A) P_{n-2},  A0=0, A1=a-1, A=A0+A1.
export function gaussJacobi(a, n) {
  const A1 = a - 1, A = a - 1; // A0 + A1 = a - 1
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
  const dPdx = (k, x) => { // (2n+A)(1-x^2) P_n' = n(A0-A1-(2n+A)x) P_n + 2(n+A0)(n+A1) P_{n-1}
    if (k === 0) return 0;
    const pn = P(k, x), pm1 = P(k - 1, x);
    const num = k * (-A1 - (2 * k + A) * x) * pn + 2 * k * (k + A1) * pm1;
    return num / ((2 * k + A) * (1 - x * x));
  };
  const evalS = (k, s) => P(k, 2 * s - 1);
  const evaldS = (k, s) => 2 * dPdx(k, 2 * s - 1);
  const nodes = [];
  const NS = 20000;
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
  if (nodes.length !== n) throw new Error(`Jacobi roots: found ${nodes.length} of ${n}`);
  const weights = nodes.map((z) => {
    let s = 0;
    for (let k = 0; k < n; k++) { const v = Math.sqrt(2 * k + a) * evalS(k, z); s += v * v; }
    return 1 / s;
  });
  return { x: nodes, w: weights };
}

// ---------- wavelet basis ----------
// Uniform: psi_{j,m}(x) = sqrt(nel) * phi_m(nel*x - j) on element j.
// Mapped (generalized): partition x_j = map(j/nel); psi = sqrt(nel*thetap(x)) * phi_m(nel*thetap(x)... 
// implemented via theta and thetaPrime functions.
export class Basis {
  constructor(K, M, gs, theta = null, thetaInv = null) {
    this.K = K; this.M = M; this.gs = gs;
    this.nel = 2 ** K; this.n = M * this.nel;
    this.theta = theta; this.thetaInv = thetaInv;
    this.edges = Array.from({ length: this.nel + 1 }, (_, j) => thetaInv ? thetaInv(j / this.nel) : j / this.nel);
    this.sqrtNorm = gs.norm2.map((v) => Math.sqrt(v.num));
  }
  // evaluate all basis functions at x
  evalAll(x) {
    const out = new Array(this.n).fill(0);
    const t = this.theta ? this.theta(x) : x;
    let j = Math.min(this.nel - 1, Math.max(0, Math.floor(this.nel * t)));
    const s = this.nel * t - j;
    if (s < -1e-12 || s > 1 + 1e-12) return out;
    const amp = Math.sqrt(this.nel);
    for (let m = 0; m < this.M; m++) out[j * this.M + m] = amp * polyEval(this.gs.vecs[m], s) / this.sqrtNorm[m];
    return out;
  }
}

// ---------- dense linear solver (Gaussian elimination, partial pivot) ----------
export function solve(A, b) {
  const n = b.length, M = A.map((r, i) => { const row = Array.from(r); row.push(b[i]); return row; });
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (Math.abs(M[piv][col]) < 1e-300) throw new Error('singular matrix');
    [M[col], M[piv]] = [M[piv], M[col]];
    const d = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const f = M[r][col] / d;
      if (f === 0) continue;
      for (let cc = col; cc <= n; cc++) M[r][cc] -= f * M[col][cc];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let cc = r + 1; cc < n; cc++) s -= M[r][cc] * x[cc];
    x[r] = s / M[r][r];
  }
  return x;
}
