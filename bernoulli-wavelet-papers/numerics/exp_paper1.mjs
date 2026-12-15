import { gsBernoulli, Basis, gaussLegendre } from './lib.mjs';
import { collocate, evalSol, errors, applyT, condEst1 } from './solver.mjs';
import { writeFileSync, mkdirSync } from 'fs';

mkdirSync('results', { recursive: true });
const NQ = 24; // production quadrature order

const k1 = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);

function table({ alpha, lam, mu, uStar, Ms, Ks, graded = null, label }) {
  const f = (x) => applyT(uStar, x, alpha, lam, mu, k1, k2, 2048, 12, 24);
  const out = { label, alpha, lam, mu, rows: [] };
  for (const M of Ms) {
    const gs = gsBernoulli(M);
    let prev = null;
    for (const K of Ks) {
      const bas = graded
        ? new Basis(K, M, gs, (t) => Math.pow(t, 1 / graded), (x) => Math.pow(x, graded))
        : new Basis(K, M, gs);
      const sol = collocate({ K, M, gs, alpha, lam, mu, k1, k2, f, basis: bas, nGL: NQ, nGJ: NQ });
      const err = errors(sol, uStar);
      const rate = prev && prev > 1e-13 ? Math.log2(prev / err.l2) : null;
      out.rows.push({ M, K, N: bas.n, l2: err.l2, linf: err.linf, rate, cond: condEst1(sol.A) });
      prev = err.l2;
    }
  }
  return out;
}

const results = {};
const done = [];
function mark(k){ done.push(k); console.log('[progress]', done.join(',')); }
const _table = table; table = function(o){ const r = _table(o); mark(o.label); return r; };

// E1: smooth solution
results.E1_smooth = table({
  alpha: 0.5, lam: 1, mu: -0.5,
  uStar: (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x,
  Ms: [2, 3, 4, 5], Ks: [1, 2, 3, 4, 5, 6, 7], label: 'smooth solution, alpha=0.5'
});

// E1b: alpha dependence with smooth solution
results.E1b_alpha = table({
  alpha: 0.3, lam: 1, mu: -0.5,
  uStar: (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x,
  Ms: [4], Ks: [1, 2, 3, 4, 5, 6], label: 'smooth solution, alpha=0.3'
});

// E2: singular solution x^alpha + x^2, uniform mesh
for (const al of [0.5, 0.3]) {
  results[`E2_sing_a${al}`] = table({
    alpha: al, lam: 1, mu: -0.5,
    uStar: (x) => Math.pow(x, al) + x * x,
    Ms: [2, 4, 6], Ks: [1, 2, 3, 4, 5, 6, 7], label: `singular u*=x^${al}+x^2, uniform`
  });
}

// E3: singular solution, graded mesh gamma
for (const [al, gam] of [[0.5, 6], [0.3, 10]]) {
  results[`E3_graded_a${al}`] = table({
    alpha: al, lam: 1, mu: -0.5,
    uStar: (x) => Math.pow(x, al) + x * x,
    Ms: [2, 4, 6], Ks: [1, 2, 3, 4, 5, 6, 7], graded: gam,
    label: `singular u*=x^${al}+x^2, graded gamma=${gam}`
  });
}

writeFileSync('results/paper1.json', JSON.stringify(results, null, 1));

// quick view
for (const [key, r] of Object.entries(results)) {
  console.log('===', key);
  let prevByM = {};
  for (const row of r.rows) {
    const rate = prevByM[row.M] != null && prevByM[row.M] > 1e-13 ? Math.log2(prevByM[row.M] / row.l2).toFixed(2) : '--';
    prevByM[row.M] = row.l2;
    console.log(` M=${row.M} K=${row.K} N=${String(row.N).padStart(4)} L2=${row.l2.toExponential(2)} rate=${rate} Linf=${row.linf.toExponential(2)} cond=${row.cond.toExponential(1)}`);
  }
}
