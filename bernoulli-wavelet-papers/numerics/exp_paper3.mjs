// ============================================================
// exp_paper3.mjs — experiments for paper 3 (2D tensor-product
// Bernoulli collocation for fractional Fredholm–Volterra equations)
//   E1 smooth solution, uniform mesh
//   E2 weakly singular solution (mixed regularity), uniform mesh
//   E3 weakly singular solution, graded mesh (gamma in both variables)
//   E4 spectral (numerical-rank) study: non-separable vs separable kernel
// ============================================================
import { gsBernoulli } from './lib.mjs';
import { collocate2d, evalU2, errL2_2d, applyT2, jacobiEigen } from './solver2d.mjs';
import { writeFileSync, mkdirSync } from 'fs';

const ALPHA = 0.5, LAM = 1.0, MU = 0.5;
const kNS = (x1, x2, t1, t2) => 1 / (3 + x1 * t1 + x2 * t2) + 0.3 * Math.sin(x1 * t2 + x2 * t1); // non-separable
const kS = (x1, x2, t1, t2) => (1 + x1 + x2) * (1 + t1 + t2);                                    // separable
const k2 = (x1, x2, t1, t2) => 0.2 * Math.exp(-x1 * t1 - x2 * t2);

const uSmooth = (x1, x2) => Math.sin(Math.PI * x1 * x2) + 0.5 * x1 * x2;
const uSing = (x1, x2) => Math.sqrt(x1 * x2) + (x1 * x2) ** 2;

function makeF(uStar, kern) {
  const cache = new Map();
  return (x1, x2) => {
    const key = `${x1.toPrecision(17)}|${x2.toPrecision(17)}`;
    if (!cache.has(key)) {
      cache.set(key, uStar(x1, x2) - applyT2(uStar, x1, x2, { alpha: ALPHA, lam: LAM, mu: MU, k: kern, k2, nel: 64, nGL: 12, nGJ: 14 }));
    }
    return cache.get(key);
  };
}

function rate(e) { return e.length < 2 ? null : Math.log2(e[e.length - 2] / e[e.length - 1]); }

function runTable({ label, uStar, kern, Ms, Ks, graded = null }) {
  const gs = gsBernoulli(Math.max(...Ms));
  const out = { label, alpha: ALPHA, graded, rows: [] };
  for (const M of Ms) {
    const errs = [];
    for (const K of Ks) {
      const f = makeF(uStar, kern);
      const t0 = Date.now();
      const sol = collocate2d({ K, M, gs, alpha: ALPHA, lam: LAM, mu: MU, k: kern, k2, f, graded, nGL: graded ? 14 : 10, nGJ: 14 });
      const { l2, linf } = errL2_2d(sol, uStar);
      errs.push(l2);
      out.rows.push({ M, K, N: sol.S.N, l2, linf, sec: (Date.now() - t0) / 1000 });
      console.log(`${label} M=${M} K=${K} N=${sol.S.N} l2=${l2.toExponential(3)} linf=${linf.toExponential(3)} (${out.rows.at(-1).sec}s)`);
    }
    const perM = out.rows.filter((r) => r.M === M);
    for (let i = 1; i < perM.length; i++) perM[i].p = Math.log2(perM[i - 1].l2 / perM[i].l2);
  }
  return out;
}

// ---------- E4: spectra of discrete operator matrices ----------
function spectrum({ M, K, kern, kern2, lam, mu, label }) {
  const gs = gsBernoulli(M);
  const zeroF = () => 0; // operator only: rhs irrelevant
  const sol = collocate2d({ K, M, gs, alpha: ALPHA, lam, mu, k: kern, k2: kern2, f: zeroF });
  const S = sol.S, n1 = S.n1, N = S.N;
  // A = Vmat - lam*Tmat - mu*Fmat  (rows = collocation values), so the
  // discrete operator block with the chosen (lam, mu) is Tmat = Vmat - A
  const T = [];
  for (let r = 0; r < N; r++) {
    const x1 = S.pts[Math.floor(r / n1)].x, x2 = S.pts[r % n1].x;
    const row = new Float64Array(N);
    for (let i1 = 0; i1 < n1; i1++) {
      const v1 = S.psi(i1, x1);
      for (let i2 = 0; i2 < n1; i2++) row[i1 * n1 + i2] = v1 * S.psi(i2, x2) - sol.A[r][i1 * n1 + i2];
    }
    T.push(row);
  }
  // singular values via eigenvalues of T^T T (symmetric, Jacobi)
  const B = Array.from({ length: N }, () => new Float64Array(N));
  for (let i = 0; i < N; i++) for (let j = i; j < N; j++) {
    let s = 0;
    for (let r = 0; r < N; r++) s += T[r][i] * T[r][j];
    B[i][j] = s; B[j][i] = s;
  }
  const eig = jacobiEigen(B).map((v) => Math.sqrt(Math.max(v, 0)));
  const s1 = eig[0] || 1;
  const sv = eig.map((v) => v / s1);
  let rank = 0;
  for (const v of eig) if (v / s1 > 1e-11) rank++;
  const res = { label, M, K, N, sigma: sv.slice(0, Math.min(12, N)), rank, smax: s1, smin: eig.at(-1) };
  console.log(`${label}: sigma1=${s1.toExponential(3)} numerical rank (1e-11) = ${rank}/${N}`);
  console.log('  sv ratios:', sv.slice(0, 8).map((v) => v.toExponential(2)).join(' '));
  return res;
}


// ================== main ==================
async function main() {
  const results = {};
  const t0 = Date.now();

  results.E1_smooth = runTable({ label: 'E1_smooth', uStar: uSmooth, kern: kNS, Ms: [2, 3, 4], Ks: [1, 2, 3] });
  results.E2_uniform = runTable({ label: 'E2_uniform', uStar: uSing, kern: kNS, Ms: [2, 3, 4], Ks: [1, 2, 3] });
  results.E3_graded = runTable({ label: 'E3_graded', uStar: uSing, kern: kNS, Ms: [2, 3, 4], Ks: [1, 2, 3], graded: 4 });

  const k2Sep = (x1, x2, t1, t2) => (1 + x1 + x2) * (1 + t1 + t2);
  results.E4a_fred_sep = spectrum({ M: 2, K: 3, kern: () => 0, kern2: k2Sep, lam: 0, mu: 1, label: 'E4a Fredholm, separable smooth kernel' });
  results.E4a_fred_nonsep = spectrum({ M: 2, K: 3, kern: () => 0, kern2: k2, lam: 0, mu: 1, label: 'E4a Fredholm, non-separable smooth kernel' });
  results.E4b_vol_sep = spectrum({ M: 2, K: 3, kern: kS, kern2: () => 0, lam: 1, mu: 0, label: 'E4b singular Volterra, separable kernel' });
  results.E4b_vol_nonsep = spectrum({ M: 2, K: 3, kern: kNS, kern2: () => 0, lam: 1, mu: 0, label: 'E4b singular Volterra, non-separable kernel' });

  results.meta = { alpha: ALPHA, lam: LAM, mu: MU, totalSec: (Date.now() - t0) / 1000 };
  mkdirSync('results', { recursive: true });
  writeFileSync('results/paper3.json', JSON.stringify(results, null, 1));
  console.log(`\nTotal: ${results.meta.totalSec}s — wrote results/paper3.json`);
}
main();
