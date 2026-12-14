// ============================================================
// solver_nl.mjs — collocation for the NONLINEAR equation
//   u(x) = f(x) + λ/Γ(α) ∫_0^x (x-t)^{α-1} k(x,t) g(u(t)) dt
//                  + μ ∫_0^1 k2(x,t) u(t) dt
// Damped Newton on the coefficient vector; residual-based
// a posteriori estimator via the exact (high-order) operator.
// ============================================================
import { gaussLegendre, gaussJacobi, solve, polyEval } from './lib.mjs';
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

export function newtonSolve({ K, M, gs, alpha, lam, mu, k, k2, g, gp, f, basis, nGL = 24, nGJ = 24, tol = 1e-12, maxit = 30 }) {
  const bas = basis, nel = bas.nel, n = bas.n;
  const gl = GL(nGL), gj = GJ(alpha, nGJ), gc = GL(M);
  const pts = [];
  for (let e = 0; e < nel; e++) {
    const a = bas.edges[e], hb = bas.edges[e + 1] - a;
    for (let i = 0; i < M; i++) pts.push(a + gc.x[i] * hb);
  }
  const eOf = (x) => Math.min(nel - 1, Math.floor(nel * (bas.theta ? bas.theta(x) : x)));
  const Vq = [];
  for (let j = 0; j < nel; j++) {
    const a = bas.edges[j], b = bas.edges[j + 1], hb = b - a;
    const V = new Float64Array(nGL * n);
    for (let i = 0; i < nGL; i++) {
      const t = a + gl.x[i] * hb;
      const vals = bas.evalAll(t);
      for (let ix = 0; ix < n; ix++) V[i * n + ix] = vals[ix];
    }
    Vq.push({ a, b, hb, V });
  }
  // last-panel (Jacobi) nodes are x-dependent; cache per row is unavoidable,
  // but they only touch the M basis functions of element e
  const c = new Float64Array(n);
  const uAt = (t) => { const V = bas.evalAll(t); let s = 0; for (let i = 0; i < n; i++) s += c[i] * V[i]; return s; };

  function assemble() {
    // u, g(u), g'(u) at all shared quadrature nodes
    const U = [], Gu = [], Gp = [];
    for (let j = 0; j < nel; j++) {
      const { V } = Vq[j];
      const u = new Float64Array(nGL), gu = new Float64Array(nGL), gpu = new Float64Array(nGL);
      for (let i = 0; i < nGL; i++) {
        let s = 0;
        const off = i * n;
        for (let ix = 0; ix < n; ix++) s += c[ix] * V[off + ix];
        u[i] = s; gu[i] = g(s); gpu[i] = gp(s);
      }
      U.push(u); Gu.push(gu); Gp.push(gpu);
    }
    const F = new Float64Array(n);
    const J = Array.from({ length: n }, () => new Float64Array(n));
    for (let l = 0; l < n; l++) {
      const x = pts[l], e = eOf(x);
      const row = J[l];
      let vol = 0;
      for (let j = 0; j <= e; j++) {
        const { a, b, hb, V } = Vq[j];
        if (j < e) {
          const gu = Gu[j], gpu = Gp[j];
          for (let i = 0; i < nGL; i++) {
            const t = a + gl.x[i] * hb, w = gl.w[i] * hb;
            const s = Math.pow(x - t, alpha - 1) * k(x, t);
            vol += w * s * gu[i];
            const d = s * gpu[i];
            const off = i * n;
            for (let ix = 0; ix < n; ix++) row[ix] -= (lam / GAMMA(alpha)) * w * d * V[off + ix];
          }
        } else {
          const d1 = x - a;
          if (d1 > 1e-14) for (let i = 0; i < nGJ; i++) {
            const t = x - d1 * gj.x[i], w = Math.pow(d1, alpha) * gj.w[i];
            const s = k(x, t);
            const uu = uAt(t);
            vol += w * s * g(uu);
            const d = s * gp(uu);
            const vals = bas.evalAll(t);
            for (let ix = 0; ix < n; ix++) row[ix] -= (lam / GAMMA(alpha)) * w * d * vals[ix];
          }
        }
      }
      let Fv = -(lam / GAMMA(alpha)) * vol;
      if (mu !== 0) {
        for (let j = 0; j < nel; j++) {
          const { hb, V } = Vq[j];
          const u = U[j];
          for (let i = 0; i < nGL; i++) {
            const w = gl.w[i] * hb, t = Vq[j].a + gl.x[i] * hb;
            Fv -= mu * w * k2(x, t) * u[i];
            const off = i * n;
            const kw = mu * w * k2(x, t);
            for (let ix = 0; ix < n; ix++) row[ix] -= kw * V[off + ix];
          }
        }
      }
      const Vx = bas.evalAll(x);
      for (let ix = 0; ix < n; ix++) { row[ix] += Vx[ix]; Fv += c[ix] * Vx[ix]; }
      F[l] = Fv - fvals[l];
    }
    return { F, J };
  }

  const fvals = pts.map((x) => f(x));
  let it = 0, resn = Infinity;
  const hist = [];
  for (it = 1; it <= maxit; it++) {
    const { F, J } = assemble();
    resn = 0;
    for (let l = 0; l < n; l++) resn = Math.max(resn, Math.abs(F[l]));
    hist.push(resn);
    if (resn < tol) break;
    const dc = solve(J, Array.from(F));
    let dn = 0;
    for (let i = 0; i < n; i++) dn = Math.max(dn, Math.abs(dc[i]));
    const cOld = Float64Array.from(c);
    let lamD = 1;
    for (let tries = 0; tries < 8; tries++) {
      for (let i = 0; i < n; i++) c[i] = cOld[i] - lamD * dc[i];
      const { F: F2 } = assemble();
      let rn = 0;
      for (let l = 0; l < n; l++) rn = Math.max(rn, Math.abs(F2[l]));
      if (rn <= resn * (1 - 1e-4 * lamD) || lamD < 1e-2) break;
      lamD /= 2;
    }
  }
  return { c, basis: bas, pts, iters: it, resHist: hist, converged: resn < tol };
}

// exact (high-order) nonlinear operator: (T u)(x)
//   = lam/Gamma(a) int_0^x (x-t)^{a-1} k(x,t) g(u(t)) dt + mu int_0^1 k2(x,t) u(t) dt
// g defaults to the identity (linear case)
export function applyTnl(u, x, alpha, lam, mu, k, k2, panels = 1024, nGL = 16, nGJ = 24, g = null) {
  const gl = GL(nGL), gj = GJ(alpha, nGJ);
  const phi = g ? (t) => g(u(t)) : u;
  let vol = 0;
  const h = 1 / panels;
  let nel = Math.min(panels - 1, Math.floor(x / h));
  let rem = x - nel * h;
  if (rem < 0.3 * h && nel > 0) { nel -= 1; rem += h; }
  for (let p = 0; p < nel; p++) {
    const a = p * h;
    for (let i = 0; i < nGL; i++) {
      const t = a + gl.x[i] * h, w = gl.w[i] * h;
      vol += w * Math.pow(x - t, alpha - 1) * k(x, t) * phi(t);
    }
  }
  if (rem > 1e-14) {
    for (let i = 0; i < nGJ; i++) {
      const s = rem * gj.x[i], w = Math.pow(rem, alpha) * gj.w[i];
      const t = x - s;
      vol += w * k(x, t) * phi(t);
    }
  }
  vol /= GAMMA(alpha);
  let fred = 0;
  for (let p = 0; p < panels; p++) {
    const a = p * h;
    for (let i = 0; i < nGL; i++) {
      const t = a + gl.x[i] * h, w = gl.w[i] * h;
      fred += w * k2(x, t) * u(t);
    }
  }
  return lam * vol + mu * fred;
}

// a posteriori estimator: R_N = u_N - T u_N - f with the exact operator
export function estimate({ sol, alpha, lam, mu, k, k2, g = null, f, nGL = 24 }) {
  const bas = sol.basis, nel = bas.nel, gl = GL(nGL);
  const c = sol.c, n = bas.n, M = bas.M, gs = bas.gs;
  // exact fast evaluator: per-element local polynomial in the local
  // coordinate s = nel*theta(x) - j (degree M-1), coefficients from the
  // orthonormal basis vectors
  const coef = []; // coef[e][m][k]
  for (let m = 0; m < M; m++) {
    const vec = gs.vecs[m]; // coefficients in s on [0,1], ascending? polyEval(vec,s)
    coef.push(vec);
  }
  const amp = Math.sqrt(nel);
  const uFast = (x) => {
    const t = bas.theta ? bas.theta(x) : x;
    let j = Math.min(nel - 1, Math.max(0, Math.floor(nel * t)));
    const s = nel * t - j;
    let sum = 0;
    for (let m = 0; m < M; m++) {
      const w = amp * c[j * M + m] / bas.sqrtNorm[m];
      if (w === 0) continue;
      sum += w * polyEval(gs.vecs[m], s);
    }
    return sum;
  };
  const panels = 1024, qnGL = 16;
  let l2 = 0, linf = 0;
  for (let e = 0; e < nel; e++) {
    const a = bas.edges[e], b = bas.edges[e + 1], hb = b - a;
    for (let i = 0; i < nGL; i++) {
      const x = a + gl.x[i] * hb;
      const r = uFast(x) - applyTnl(uFast, x, alpha, lam, mu, k, k2, panels, qnGL, 24, g) - f(x);
      l2 += gl.w[i] * hb * r * r;
      linf = Math.max(linf, Math.abs(r));
    }
  }
  return { etaL2: Math.sqrt(l2), etaLinf: linf };
}
