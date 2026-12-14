#!/usr/bin/env python3
# hp_paper1.py — high-precision (mpmath, 40 significant digits) re-computation
# of the collapsed cases of Paper 1, ported 1:1 from numerics/solver.mjs.
# Output: results/paper1_hp.json
import json, time
from fractions import Fraction as F
import mpmath
from mpmath import mp, mpf
mpexp = mpmath.exp
mpcos = mpmath.cos
mpsin = mpmath.sin
mpsqrt = mpmath.sqrt
mplog = mpmath.log

mp.prec = 140  # ~42 decimal digits

# ---------- exact rational Gram-Schmidt Bernoulli (port of lib.mjs) ----------
from math import comb

def bernoulli_numbers(mmax):
    B = [F(1), F(-1, 2)]
    for m in range(2, mmax + 1):
        s = F(0)
        for k in range(m):
            s += F(comb(m + 1, k)) * B[k]
        B.append(-s / F(m + 1))
    return B

def bern_poly(m, B):
    return [F(comb(m, k)) * B[m - k] for k in range(m + 1)]

def poly_inner(p, q):
    s = F(0)
    for i, ci in enumerate(p):
        for j, cj in enumerate(q):
            s += ci * cj / F(i + j + 1)
    return s

def gs_bernoulli(M):
    B = bernoulli_numbers(M)
    vecs, norm2 = [], []
    for m in range(M):
        v = bern_poly(m, B)
        for j in range(m):
            c = poly_inner(v, vecs[j]) / norm2[j]
            v = [x - c * (vecs[j][i] if i < len(vecs[j]) else F(0)) for i, x in enumerate(v)]
        vecs.append(v)
        norm2.append(poly_inner(v, v))
    return vecs, norm2

def mpoly_eval(c, x):
    # Horner; c may hold mpf values (already converted)
    s = mpf(0)
    for a in reversed(c):
        s = s * x + a
    return s

# ---------- Gauss quadrature via Golub-Welsch (orthonormal) ----------
def gw(a, b, mu0):
    n = len(a)
    J = mpmath.matrix(n, n)
    for i in range(n):
        J[i, i] = a[i]
        if i + 1 < n:
            J[i, i + 1] = J[i + 1, i] = b[i + 1]
    e, V = mpmath.eigsy(J)
    nodes = [mpf(e[i]) for i in range(n)]
    w = []
    for i in range(n):
        v = mpmath.matrix([V[k, i] for k in range(n)])
        w.append(mu0 * v[0] ** 2)
    return nodes, w

def gauss_legendre(n):
    # orthonormal shifted Legendre on [0,1]: a_n = 1/2, b_n = n/(2 sqrt(4n^2-1))
    a = [mpf(1) / 2] * n
    b = [mpf(0)] + [mpf(k) / (2 * mpsqrt(4 * k * k - 1)) for k in range(1, n)]
    return gw(a, b, mpf(1))

def gauss_jacobi(alpha, n):
    # weight s^{alpha-1} on [0,1], orthonormal via Chebyshev/moments mu_k=1/(k+alpha)
    mu = [mpf(1) / (k + alpha) for k in range(2 * n + 3)]
    # monic recurrence: p_{n+1} = (x - a_n) p_n - b_n p_{n-1}, b_n = norm2[n]/norm2[n-1]
    norm2 = [mu[0]]
    coeffs = [[mpf(1)]]  # p_0
    # p_1 = x - a_0
    a0 = mu[1] / mu[0]
    coeffs.append([-a0, mpf(1)])
    norm2.append(mu[2] - 2 * a0 * mu[1] + a0 * a0 * mu[0])
    aa = [a0]
    for n_ in range(1, n):
        # a_n = <x p_n, p_n>/norm2[n]
        s = mpf(0)
        cn = coeffs[n_]
        for i in range(len(cn)):
            for j in range(len(cn)):
                s += cn[i] * cn[j] * mu[i + j + 1]
        an = s / norm2[n_]
        aa.append(an)
        bn = norm2[n_] / norm2[n_ - 1]
        # p_{n+1} = x*p_n - a_n p_n - b_n p_{n-1}
        np1 = [mpf(0)] * (n_ + 2)
        for i, c in enumerate(cn):
            np1[i + 1] += c
            np1[i] -= an * c
        for i, c in enumerate(coeffs[n_ - 1]):
            np1[i] -= bn * c
        n2 = mpf(0)
        for i in range(len(np1)):
            for j in range(len(np1)):
                n2 += np1[i] * np1[j] * mu[i + j]
        norm2.append(n2)
        coeffs.append(np1)
    b = [mpf(0)] + [mpsqrt(norm2[k] / norm2[k - 1]) for k in range(1, n)]
    return gw(aa, b, mu[0])

# ---------- kernel / data ----------
def k1(x, t): return mpexp(mpf('0.5') * x * t) * mpcos(x + t) / (2 + x + t)
def k2(x, t): return 1 / (3 + x * x + t * t) + mpf('0.5') * mpsin(x * t)

GLCACHE, GJCACHE = {}, {}
def GL(n):
    if n not in GLCACHE: GLCACHE[n] = gauss_legendre(n)
    return GLCACHE[n]
def GJ(a, n):
    if (a, n) not in GJCACHE: GJCACHE[(a, n)] = gauss_jacobi(a, n)
    return GJCACHE[(a, n)]

def gamma_mp(z):
    return mpmath.gamma(z)

# ---------- applyT (port of solver.mjs) ----------
def _first_panel(bracketed, h, nGL, msub=8):
    # geometric refinement of [0,h] for an integrand with a t^falpha-type
    # endpoint factor already divided out; plain GL on graded subpanels
    tot = mpf(0)
    edges = [h * mpf(2) ** (-(msub - i)) for i in range(msub + 1)]
    ivs = [(mpf(0), edges[0])] + [(edges[i], edges[i + 1]) for i in range(msub)]
    g = GL(nGL)
    for (a, b) in ivs:
        L = b - a
        for i in range(nGL):
            t = a + g[0][i] * L
            w = g[1][i] * L
            tot += w * bracketed(t)
    return tot

def applyT(uStar, x, alpha, lam, mu, panels=512, nGL=16, nGJ=24, falpha=0):
    g = GL(nGL); gj = GJ(alpha, nGJ)
    vol = mpf(0)
    h = mpf(1) / panels
    nel = int(min(panels - 1, mpf(int(x * panels * 16) / 16) // h)) if False else int((x / h) // 1)
    if nel > panels - 1: nel = panels - 1
    rem = x - nel * h
    if rem < mpf('0.3') * h and nel > 0:
        nel -= 1; rem += h
    for p in range(nel):
        a = p * h; b = a + h
        if p == 0 and falpha > 0:
            vol += _first_panel(lambda t: (x - t) ** (alpha - 1) * k1(x, t) * uStar(t), h, nGL)
        else:
            for i in range(nGL):
                t = a + g[0][i] * h
                w = g[1][i] * h
                vol += w * (x - t) ** (alpha - 1) * k1(x, t) * uStar(t)
    if rem > mpf(10) ** -14:
        for i in range(nGJ):
            s = rem * gj[0][i]
            w = rem ** alpha * gj[1][i]
            t = x - s
            vol += w * k1(x, t) * uStar(t)
    vol /= gamma_mp(alpha)
    fred = mpf(0)
    for p in range(panels):
        a = p * h; b = a + h
        if p == 0 and falpha > 0:
            fred += _first_panel(lambda t: k2(x, t) * uStar(t), h, nGL)
        else:
            for i in range(nGL):
                t = a + g[0][i] * h
                w = g[1][i] * h
                fred += w * k2(x, t) * uStar(t)
    return uStar(x) - lam * vol - mu * fred

# ---------- Basis ----------
class Basis:
    def __init__(self, K, M, gs, gamma=None):
        self.K, self.M = K, M
        self.vecs, self.norm2 = gs
        self.nel = 2 ** K
        self.n = M * self.nel
        self.gamma = gamma
        if gamma:
            self.edges = [mpf(j) / self.nel for j in range(self.nel + 1)]
            self.edges = [e ** gamma for e in self.edges]
            self.theta = lambda x: x ** (1 / gamma)
        else:
            self.edges = [mpf(j) / self.nel for j in range(self.nel + 1)]
            self.theta = None
        self.sqrtNorm = [mpsqrt(v) for v in self.norm2]
        self.coeffs = [[mpf(c.numerator) / mpf(c.denominator) for c in v] for v in self.vecs]

    def evalAll(self, x):
        out = [mpf(0)] * self.n
        t = self.theta(x) if self.theta else x
        j = int((self.nel * t) // 1)
        if j >= self.nel: j = self.nel - 1
        if j < 0: j = 0
        s = self.nel * t - j
        amp = mpsqrt(self.nel)
        base = j * self.M
        for m in range(self.M):
            out[base + m] = amp * mpoly_eval(self.coeffs[m], s) / self.sqrtNorm[m]
        return out

# ---------- collocation (port of collocate) ----------
def collocate(K, M, gs, alpha, lam, mu, f, basis, nGL=16, nGJ=16):
    nel, n = basis.nel, basis.n
    g = GL(nGL); gj = GJ(alpha, nGJ); gc = GL(M)
    pts, rhs = [], []
    for e in range(nel):
        a, b = basis.edges[e], basis.edges[e + 1]
        hb = b - a
        for i in range(M):
            pts.append(a + gc[0][i] * hb)
            rhs.append(f(a + gc[0][i] * hb))
    A = [[mpf(0)] * n for _ in range(n)]
    Vq = []
    for j in range(nel):
        a, b = basis.edges[j], basis.edges[j + 1]
        hb = b - a
        V = [basis.evalAll(a + g[0][i] * hb) for i in range(nGL)]
        Vq.append(V)
    for l in range(n):
        x = pts[l]
        tx = basis.theta(x) if basis.theta else x
        e = int((nel * tx) // 1)
        if e >= nel: e = nel - 1
        for j in range(e + 1):
            a, b = basis.edges[j], basis.edges[j + 1]
            V = Vq[j]
            if j < e:
                for i in range(nGL):
                    t = a + g[0][i] * (b - a)
                    c = -(lam / gamma_mp(alpha)) * g[1][i] * (b - a) * (x - t) ** (alpha - 1) * k1(x, t)
                    Vi = V[i]
                    row = A[l]
                    for ix in range(n):
                        row[ix] += c * Vi[ix]
            else:
                d1 = x - a
                if d1 > mpf(10) ** -14:
                    for i in range(nGJ):
                        t = x - d1 * gj[0][i]
                        c = -(lam / gamma_mp(alpha)) * d1 ** alpha * gj[1][i] * k1(x, t)
                        vals = basis.evalAll(t)
                        row = A[l]
                        for ix in range(n):
                            row[ix] += c * vals[ix]
        if mu != 0:
            for j in range(nel):
                a, b = basis.edges[j], basis.edges[j + 1]
                V = Vq[j]
                for i in range(nGL):
                    t = a + g[0][i] * (b - a)
                    c = -mu * g[1][i] * (b - a) * k2(x, t)
                    Vi = V[i]
                    row = A[l]
                    for ix in range(n):
                        row[ix] += c * Vi[ix]
        Vx = basis.evalAll(x)
        for ix in range(n):
            A[l][ix] += Vx[ix]
    cvec = solve_mp(A, rhs)
    return cvec, basis, A

def solve_mp(A, b):
    n = len(b)
    M = [A[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        mx = abs(M[col][col])
        for r in range(col + 1, n):
            if abs(M[r][col]) > mx:
                mx = abs(M[r][col]); piv = r
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for r in range(col + 1, n):
            fac = M[r][col] / d
            if fac == 0: continue
            rowr, rowc = M[r], M[col]
            for cc in range(col, n + 1):
                rowr[cc] -= fac * rowc[cc]
    x = [mpf(0)] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n]
        for cc in range(r + 1, n):
            s -= M[r][cc] * x[cc]
        x[r] = s / M[r][r]
    return x

def eval_sol(cvec, basis, x):
    V = basis.evalAll(x)
    return sum(cvec[i] * V[i] for i in range(len(V)))

def errors(cvec, basis, uExact, nGL=24):
    g = GL(nGL)
    l2 = mpf(0); linf = mpf(0)
    for e in range(basis.nel):
        a, b = basis.edges[e], basis.edges[e + 1]
        hb = b - a
        for i in range(nGL):
            x = a + g[0][i] * hb
            d = eval_sol(cvec, basis, x) - uExact(x)
            l2 += g[1][i] * hb * d * d
        for i in range(40):
            x = a + hb * i / 39
            linf = max(linf, abs(eval_sol(cvec, basis, x) - uExact(x)))
    return mpsqrt(l2), linf

def cond_inf(A):
    # exact infinity-norm condition number via mp LU (small n only)
    n = len(A)
    normA = max(sum(abs(v) for v in row) for row in A)
    # solve A^T e_i = b for max ||A^{-1}||_inf via column growth estimate:
    # use straightforward: solve n systems — too slow; use 1-norm estimate via power iteration
    import random
    random.seed(1)
    v = [mpf(1) / mpsqrt(n)] * n
    est = mpf(0)
    for it in range(8):
        Av = solve_mp([list(r) for r in A], v[:])
        nrm = sum(abs(z) for z in Av)
        est = max(est, nrm)
        v = [z / nrm for z in Av]
    return normA * est

# ---------- experiment ----------
def run(label, alpha, lam, mu, uStar, M_list, K_list, gamma=None, fpanels=2048):
    out = {"label": label, "alpha": float(alpha), "rows": []}
    for M in M_list:
        gs = gs_bernoulli(M)
        prev = None
        for K in K_list:
            t0 = time.time()
            bas = Basis(K, M, gs, gamma=gamma)
            fa = getattr(uStar, "falpha", 0)
            f = lambda x: applyT(uStar, x, alpha, lam, mu, panels=fpanels, falpha=fa)
            cvec, _, A = collocate(K, M, gs, alpha, lam, mu, f, bas, nGL=24, nGJ=24)
            l2, linf = errors(cvec, bas, uStar)
            rate = None
            if prev is not None and prev > mpf(10) ** -30:
                rate = float(mplog(prev / l2, 2))
            out["rows"].append({"M": M, "K": K, "N": bas.n,
                                "l2": float(l2), "l2s": mpmath.nstr(l2, 12),
                                "linf": float(linf), "rate": rate,
                                "secs": round(time.time() - t0, 1)})
            prev = l2
            print(f"  M={M} K={K} N={bas.n} l2={mpmath.nstr(l2,6)} rate={rate} ({out['rows'][-1]['secs']}s)", flush=True)
    return out

if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    uS = lambda x: mpexp(x) * mpcos(2 * x) + x ** 3
    uSing = lambda x: x ** mpf('0.5') + x * x
    if which in ("e1", "all"):
        res["E1_smooth_M5"] = run("smooth a=0.5 M=5 hp", mpf('0.5'), 1, mpf('-0.5'), uS, [5], [1, 2, 3, 4, 5, 6, 7])
    if which in ("e3", "all"):
        uSing.falpha = mpf('0.5')
        res["E3_graded_g6_M6"] = run("graded g=6 a=0.5 M=6 hp", mpf('0.5'), 1, mpf('-0.5'), uSing, [6], [1, 2, 3, 4, 5, 6, 7], gamma=6)
    if which in ("e3b", "all"):
        uS03 = lambda x: x ** mpf('0.3') + x * x
        uS03.falpha = mpf('0.3')
        res["E3_graded_g10_M6_a03"] = run("graded g=10 a=0.3 M=6 hp", mpf('0.3'), 1, mpf('-0.5'), uS03, [6], [5, 6, 7], gamma=10)
    with open(f"results/paper1_hp_{which}.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("saved", which)
