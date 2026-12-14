import { gsBernoulli, Basis } from './lib.mjs';
import { applyT } from './solver.mjs';
import { newtonSolve, estimate } from './solver_nl.mjs';
import { writeFileSync } from 'fs';

const NQ = 24;
const alpha = 0.5, lam = 1, mu = -0.5, betaNL = 0.1;
const k = (x, t) => Math.exp(0.5 * x * t) * Math.cos(x + t) / (2 + x + t);
const k2 = (x, t) => 1 / (3 + x * x + t * t) + 0.5 * Math.sin(x * t);
const g = (u) => u + betaNL * u * u * u;
const gp = (u) => 1 + 3 * betaNL * u * u;

const results = {};

function table({ uStar, Ms, Ks, graded = null, label, key }) {
  // manufacture f = u* - T(u*) for the nonlinear operator
  const f = (x) => {
    // applyT(u, a, lam, mu, ...) returns u(x) - lam*Vol(k1,g_u) - mu*Fred(k2,u);
    // recover lam*Vol(k, g(u*)) and mu*Fred(k2, u*) by sign flipping
    const A1 = applyT((t) => g(uStar(t)), x, alpha, -lam, 0, k, k2, 2048, 12, 24);
    const volg = A1 - g(uStar(x));
    const A2 = applyT(uStar, x, alpha, 0, -mu, k, k2, 2048, 12, 24);
    const fredu = A2 - uStar(x);
    return uStar(x) - volg - fredu;
  };
  const out = { label, alpha, lam, mu, rows: [] };
  for (const M of Ms) {
    const gsB = gsBernoulli(M);
    let prev = null;
    for (const K of Ks) {
      const bas = graded
        ? new Basis(K, M, gsB, (t) => Math.pow(t, 1 / graded), (x) => Math.pow(x, graded))
        : new Basis(K, M, gsB);
      const sol = newtonSolve({ K, M, gs: gsB, alpha, lam, mu, k, k2, g, gp, f, basis: bas, nGL: NQ, nGJ: NQ });
      const est = estimate({ sol, alpha, lam, mu, k, k2, g, f, nGL: 24 });
      // L2 error against u*
      const gl = null;
      const err = errL2(sol, uStar);
      const rate = prev && prev > 1e-13 ? Math.log2(prev / err.l2) : null;
      out.rows.push({ M, K, N: bas.n, l2: err.l2, linf: err.linf, rate, eta: est.etaL2, eff: err.l2 / est.etaL2, it: sol.iters });
      if (key === 'NL_smooth' && M === 3 && K === 4) results['NL_newton_hist'] = { label: 'Newton residual history, M=3, K=4', hist: sol.resHist };
      prev = err.l2;
    }
  }
  results[key] = out;
}

import { gaussLegendre } from './lib.mjs';
function errL2(sol, uExact, nGL = 24) {
  const bas = sol.basis, gl = gaussLegendre(nGL);
  const c = sol.c, n = bas.n;
  let l2 = 0, linf = 0;
  const uOf = (x) => { const V = bas.evalAll(x); let s = 0; for (let i = 0; i < n; i++) s += c[i] * V[i]; return s; };
  for (let e = 0; e < bas.nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < nGL; i++) {
      const x = a + gl.x[i] * hb;
      const d = uOf(x) - uExact(x);
      l2 += gl.w[i] * hb * d * d;
    }
    for (let i = 0; i < 40; i++) {
      const x = a + (hb * i) / 39;
      linf = Math.max(linf, Math.abs(uOf(x) - uExact(x)));
    }
  }
  return { l2: Math.sqrt(l2), linf };
}

// E1: smooth solution
table({
  key: 'NL_smooth', label: 'nonlinear, smooth u*, alpha=0.5, g(u)=u+0.1u^3',
  uStar: (x) => Math.exp(x) * Math.cos(2 * x) + x * x * x,
  Ms: [2, 3, 4], Ks: [2, 3, 4, 5],
});
// E2: singular solution, uniform
table({
  key: 'NL_sing_unif', label: 'nonlinear, u*=x^0.5+x^2, uniform',
  uStar: (x) => Math.pow(x, 0.5) + x * x,
  Ms: [2, 4], Ks: [2, 3, 4, 5, 6],
});
// E3: singular solution, graded
table({
  key: 'NL_sing_graded', label: 'nonlinear, u*=x^0.5+x^2, graded gamma=12',
  uStar: (x) => Math.pow(x, 0.5) + x * x,
  Ms: [2, 4], Ks: [2, 3, 4, 5], graded: 12,
});

writeFileSync('results/paper2.json', JSON.stringify(results, null, 1));
for (const [key, r] of Object.entries(results)) {
  if (!r.rows) continue;
  console.log('===', key);
  let prevByM = {};
  for (const row of r.rows) {
    const rate = row.rate == null ? '--' : row.rate.toFixed(2);
    console.log(` M=${row.M} K=${row.K} N=${String(row.N).padStart(4)} L2=${row.l2.toExponential(2)} rate=${rate} eta=${row.eta.toExponential(2)} eff=${row.eff.toFixed(2)} it=${row.it}`);
  }
}
