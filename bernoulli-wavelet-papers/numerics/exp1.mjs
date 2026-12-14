import { gsBernoulli } from './lib.mjs';
import { Basis } from './lib.mjs';
import { collocate, evalSol, errors, applyT } from './solver.mjs';

// ---------- Test 1: smooth manufactured solution, non-separable kernels ----------
const alpha = 0.5, lam = 1, mu = -0.5;
const uStar = (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x;
const k1 = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);
const f = (x) => applyT(uStar, x, alpha, lam, mu, k1, k2);

const gs6 = gsBernoulli(6);
console.log('=== E1 smooth solution, alpha=0.5 ===');
for (const M of [2, 3, 4, 5]) {
  const gs = gsBernoulli(M);
  let prev = null, row = `M=${M}: `;
  const rows = [];
  for (let K = 1; K <= 6; K++) {
    const bas = new Basis(K, M, gs);
    const sol = collocate({ K, M, gs, alpha, lam, mu, k1, k2, f, basis: bas });
    const err = errors(sol, uStar);
    const rate = prev ? Math.log2(prev / err.l2) : NaN;
    rows.push([2 ** K * M, err.l2.toExponential(2), isFinite(rate) ? rate.toFixed(2) : '--', err.linf.toExponential(2)]);
    prev = err.l2;
  }
  console.log(`M=${M}  N    L2err   rate   Linferr`);
  for (const r of rows) console.log('   ' + r.join('  '));
}
