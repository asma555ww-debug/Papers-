// ============================================================
// exp_paper3_cond.mjs — condition numbers kappa_infty(A) for the
// paper 3 configurations (same setups as exp_paper3.mjs).
// ============================================================
import { gsBernoulli } from './lib.mjs';
import { collocate2d } from './solver2d.mjs';
import { writeFileSync } from 'fs';

const ALPHA = 0.5, LAM = 1.0, MU = 0.5;
const kNS = (x1, x2, t1, t2) => 1 / (3 + x1 * t1 + x2 * t2) + 0.3 * Math.sin(x1 * t2 + x2 * t1);
const k2 = (x1, x2, t1, t2) => 0.2 * Math.exp(-x1 * t1 - x2 * t2);

function luFactor(Ain) {
  const n = Ain.length;
  const A = Ain.map((r) => Float64Array.from(r));
  const piv = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let p = k, mx = Math.abs(A[k][k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(A[i][k]); if (v > mx) { mx = v; p = i; } }
    piv[k] = p;
    if (p !== k) { const t = A[k]; A[k] = A[p]; A[p] = t; }
    const d = A[k][k];
    for (let i = k + 1; i < n; i++) {
      const f = A[i][k] / d;
      A[i][k] = f;
      if (f === 0) continue;
      const ri = A[i], rk = A[k];
      for (let j = k + 1; j < n; j++) ri[j] -= f * rk[j];
    }
  }
  return { A, piv };
}
function luSolveAll(LU, n) {
  // returns ||A^{-1}||_inf by solving A z = e_i for all i
  const { A, piv } = LU;
  let ninv = 0;
  const z = new Float64Array(n);
  for (let e = 0; e < n; e++) {
    const b = new Float64Array(n);
    b[e] = 1;
    for (let i = 0; i < n; i++) { const p = piv[i]; if (p !== i) { const t = b[i]; b[i] = b[p]; b[p] = t; } }
    // forward: L z = b
    for (let i = 0; i < n; i++) {
      let s = b[i];
      for (let j = 0; j < i; j++) s -= A[i][j] * z[j];
      z[i] = s;
    }
    // backward: U x = z
    for (let i = n - 1; i >= 0; i--) {
      let s = z[i];
      const ri = A[i];
      for (let j = i + 1; j < n; j++) s -= ri[j] * z[j];
      z[i] = s / ri[i];
    }
    let rs = 0;
    for (let i = 0; i < n; i++) rs += Math.abs(z[i]);
    if (rs > ninv) ninv = rs;
  }
  return ninv;
}
function condInf(A) {
  const n = A.length;
  let an = 0;
  for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < n; j++) s += Math.abs(A[i][j]); if (s > an) an = s; }
  const LU = luFactor(A.map((r) => Array.from(r)));
  const ninv = luSolveAll(LU, n);
  return an * ninv;
}


const zeroF = () => 0;

async function main() {
  const out = {};
  const t0 = Date.now();
  const configs = [];
  for (const M of [2, 3, 4]) for (const K of [1, 2, 3]) configs.push({ E: 'E1_smooth', M, K, graded: null });
  for (const M of [2, 3, 4]) for (const K of [1, 2, 3]) configs.push({ E: 'E2_uniform', M, K, graded: null });
  for (const M of [2, 3, 4]) for (const K of [1, 2, 3]) configs.push({ E: 'E3_graded', M, K, graded: 4 });
  for (const c of configs) {
    const gs = gsBernoulli(c.M);
    const t1 = Date.now();
    const sol = collocate2d({ K: c.K, M: c.M, gs, alpha: ALPHA, lam: LAM, mu: MU, k: kNS, k2, f: zeroF, graded: c.graded, nGL: c.graded ? 14 : 10, nGJ: 14 });
    const kap = condInf(sol.A);
    out[`${c.E}_M${c.M}_K${c.K}`] = { M: c.M, K: c.K, N: sol.S.N, cond: kap };
    console.log(`${c.E} M=${c.M} K=${c.K} N=${sol.S.N} kappa=${kap.toExponential(3)} (${((Date.now() - t1) / 1000).toFixed(1)}s)`);
  }
  out.meta = { totalSec: (Date.now() - t0) / 1000 };
  writeFileSync('results/paper3_cond.json', JSON.stringify(out, null, 1));
  console.log('wrote results/paper3_cond.json');
}
main();
