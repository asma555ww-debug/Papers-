import { gsBernoulli, Basis } from './lib.mjs';
import { collocate, evalSol, errors, applyT, condEst1 } from './solver.mjs';
import { writeFileSync } from 'fs';

const NQ = 24;
const k1 = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);
const alpha = 0.5, lam = 1, mu = -0.5;
const uStar = (x) => Math.pow(x, alpha) + x * x;
const f = (x) => applyT(uStar, x, alpha, lam, mu, k1, k2, 2048, 12, 24);

const results = {};
for (const gam of [5, 12]) {
  const out = { label: `u*=x^${alpha}+x^2, graded gamma=${gam}`, alpha, lam, mu, rows: [] };
  for (const M of [2, 4, 6]) {
    const gs = gsBernoulli(M);
    let prev = null;
    for (const K of [1, 2, 3, 4, 5, 6, 7]) {
      const bas = new Basis(K, M, gs, (t) => Math.pow(t, 1 / gam), (x) => Math.pow(x, gam));
      const sol = collocate({ K, M, gs, alpha, lam, mu, k1, k2, f, basis: bas, nGL: NQ, nGJ: NQ });
      const err = errors(sol, uStar);
      const rate = prev && prev > 1e-13 ? Math.log2(prev / err.l2) : null;
      out.rows.push({ M, K, N: bas.n, l2: err.l2, linf: err.linf, rate, cond: condEst1(sol.A) });
      prev = err.l2;
    }
  }
  results[`E4_graded_g${gam}`] = out;
}
writeFileSync('results/paper1_supp.json', JSON.stringify(results, null, 1));
for (const [key, r] of Object.entries(results)) {
  console.log('===', key);
  let prevByM = {};
  for (const row of r.rows) {
    const rate = prevByM[row.M] != null && prevByM[row.M] > 1e-13 ? Math.log2(prevByM[row.M] / row.l2).toFixed(2) : '--';
    prevByM[row.M] = row.l2;
    console.log(` M=${row.M} K=${row.K} N=${String(row.N).padStart(4)} L2=${row.l2.toExponential(2)} rate=${rate} Linf=${row.linf.toExponential(2)} cond=${row.cond.toExponential(1)}`);
  }
}
