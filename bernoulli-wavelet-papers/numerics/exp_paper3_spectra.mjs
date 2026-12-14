// ============================================================
// exp_paper3_spectra.mjs — recompute E4 spectra with the
// one-sided Jacobi SVD (high relative accuracy) and update
// results/paper3.json.
// ============================================================
import { gsBernoulli } from './lib.mjs';
import { collocate2d, jacobiSVD } from './solver2d.mjs';
import { readFileSync, writeFileSync } from 'fs';

const ALPHA = 0.5, LAM = 1.0, MU = 0.5;
const kNS = (x1, x2, t1, t2) => 1 / (3 + x1 * t1 + x2 * t2) + 0.3 * Math.sin(x1 * t2 + x2 * t1);
const kS = (x1, x2, t1, t2) => (1 + x1 + x2) * (1 + t1 + t2);
const k2 = (x1, x2, t1, t2) => 0.2 * Math.exp(-x1 * t1 - x2 * t2);
const k2Sep = (x1, x2, t1, t2) => (1 + x1 + x2) * (1 + t1 + t2);

function spectrum({ M, K, kern, kern2, lam, mu, label }) {
  const gs = gsBernoulli(M);
  const sol = collocate2d({ K, M, gs, alpha: ALPHA, lam, mu, k: kern, k2: kern2, f: () => 0 });
  const S = sol.S, n1 = S.n1, N = S.N;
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
  const sv = jacobiSVD(T);
  const s1 = sv[0] || 1;
  let rank = 0;
  for (const v of sv) if (v / s1 > 1e-13) rank++;
  const res = { label, M, K, N, sigma: sv.map((v) => v / s1).slice(0, 12), rank, rank13: rank, smax: s1, smin: sv.at(-1), svratios_tail: { 2: sv[1] / s1, 4: sv[3] / s1, 8: sv[7] / s1, 16: sv[15] / s1, 32: sv[31] / s1, 64: sv[63] / s1, 128: sv[127] / s1, 256: sv[255] / s1 } };
  console.log(`${label}: sigma1=${s1.toExponential(3)} rank(1e-13)=${rank}/${N}`);
  console.log('  ratios 2,4,8,16,32,64,128,256:', [2, 4, 8, 16, 32, 64, 128, 256].map((k) => (sv[k - 1] / s1).toExponential(2)).join(' '));
  return res;
}

const res = {};
res.E4a_fred_sep = spectrum({ M: 2, K: 3, kern: () => 0, kern2: k2Sep, lam: 0, mu: 1, label: 'E4a Fredholm, separable smooth kernel' });
res.E4a_fred_nonsep = spectrum({ M: 2, K: 3, kern: () => 0, kern2: k2, lam: 0, mu: 1, label: 'E4a Fredholm, non-separable smooth kernel' });
res.E4b_vol_sep = spectrum({ M: 2, K: 3, kern: kS, kern2: () => 0, lam: 1, mu: 0, label: 'E4b singular Volterra, separable kernel' });
res.E4b_vol_nonsep = spectrum({ M: 2, K: 3, kern: kNS, kern2: () => 0, lam: 1, mu: 0, label: 'E4b singular Volterra, non-separable kernel' });
const j = JSON.parse(readFileSync('results/paper3.json'));
Object.assign(j, res);
writeFileSync('results/paper3.json', JSON.stringify(j, null, 1));
console.log('updated results/paper3.json');
