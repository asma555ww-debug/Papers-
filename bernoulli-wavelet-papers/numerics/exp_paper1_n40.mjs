// exp_paper1_n40.mjs — order-40 cross-check of the attribution tests in
// double precision (the JS Gauss rules are Newton-based and stable at n=40).
// Rows: smooth M=5 K=6,7 and graded gamma=6 M=6 K=5,6, scheme nGL=nGJ=40,
// data pipeline nGL=40.  Output: results/paper1_n40_double.json
import { gsBernoulli, Basis } from './lib.mjs';
import { collocate, errors, applyT } from './solver.mjs';
import { writeFileSync } from 'fs';

const NQ = 40;
const k1 = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);

function run({ alpha, lam, mu, uStar, M, Ks, graded = null, label }) {
  const f = (x) => applyT(uStar, x, alpha, lam, mu, k1, k2, 2048, NQ, NQ);
  const gs = gsBernoulli(M);
  const out = { label, rows: [] };
  let prev = null;
  for (const K of Ks) {
    const bas = graded
      ? new Basis(K, M, gs, (t) => Math.pow(t, 1 / graded), (x) => Math.pow(x, graded))
      : new Basis(K, M, gs);
    const sol = collocate({ K, M, gs, alpha, lam, mu, k1, k2, f, basis: bas, nGL: NQ, nGJ: NQ });
    const err = errors(sol, uStar);
    const rate = prev && prev > 1e-14 ? Math.log2(prev / err.l2) : null;
    out.rows.push({ K, N: bas.n, l2: err.l2, rate });
    prev = err.l2;
    console.log(`${label} K=${K} N=${bas.n} l2=${err.l2.toExponential(6)} rate=${rate}`, undefined);
  }
  return out;
}

const res = {};
res.smooth_M5_n40 = run({
  alpha: 0.5, lam: 1, mu: -0.5,
  uStar: (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x,
  M: 5, Ks: [6, 7], label: 'smooth M=5 nGL=nGJ=40 double',
});
res.graded_g6_M6_n40 = run({
  alpha: 0.5, lam: 1, mu: -0.5,
  uStar: (x) => Math.pow(x, 0.5) + x * x,
  M: 6, Ks: [5, 6], graded: 6, label: 'graded g=6 M=6 nGL=nGJ=40 double',
});
writeFileSync('results/paper1_n40_double.json', JSON.stringify(res, null, 1));
console.log('saved results/paper1_n40_double.json');
