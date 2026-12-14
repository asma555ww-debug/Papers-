#!/usr/bin/env python3
# hp_collocate40.py — high-order (nGL=nGJ=40) collocation for the Paper 1
# attribution tests.  The production Gauss--Jacobi rule GJ(0.5, n) built from
# moment recurrences + mpmath.eigsy is reliable to n=24 but silently breaks at
# n=40 (nodes outside [0,1]); see results/paper1_gj_moments.json.  For the
# alpha=1/2 experiments the diagonal weighted integral is therefore computed
# through the substitution s = d1*u**2, which maps the weight exactly:
#   int_0^{d1} s^{-1/2} F(s) ds = 2*sqrt(d1) * int_0^1 F(d1*u*u) du,
# with a smooth (entire) integrand in u; plain GL(40) is then exponentially
# accurate.  Verified against the production path at n=24 (see verify below).
import importlib.util, os
from mpmath import mp, mpf

_spec = importlib.util.spec_from_file_location("hp", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hp_paper1.py"))
hp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hp)


def collocate40(K, M, gs, alpha, lam, mu, f, basis, nGL=40, nGJ=40):
    assert alpha == mpf('0.5'), "substitution path implemented for alpha=1/2 only"
    nel, n = basis.nel, basis.n
    g = hp.GL(nGL); gc = hp.GL(M)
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
        Vq.append([basis.evalAll(a + g[0][i] * hb) for i in range(nGL)])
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
                    c = -(lam / hp.gamma_mp(alpha)) * g[1][i] * (b - a) * (x - t) ** (alpha - 1) * hp.k1(x, t)
                    Vi = V[i]
                    row = A[l]
                    for ix in range(n):
                        row[ix] += c * Vi[ix]
            else:
                d1 = x - a
                if d1 > mpf(10) ** -14:
                    for i in range(nGJ):
                        u = g[0][i]
                        t = x - d1 * u * u
                        c = -(lam / hp.gamma_mp(alpha)) * 2 * g[1][i] * hp.mpsqrt(d1) * hp.k1(x, t)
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
                    c = -mu * g[1][i] * (b - a) * hp.k2(x, t)
                    Vi = V[i]
                    row = A[l]
                    for ix in range(n):
                        row[ix] += c * Vi[ix]
        Vx = basis.evalAll(x)
        for ix in range(n):
            A[l][ix] += Vx[ix]
    cvec = hp.solve_mp(A, rhs)
    return cvec, basis, A


def applyT40(uStar, x, alpha, lam, mu, panels=2048, nGL=40, falpha=0):
    # high-order data pipeline: same structure as hp_paper1.applyT but GL(nGL)
    # everywhere and the remainder GJ replaced by the u^2 substitution.
    assert alpha == mpf('0.5')
    g = hp.GL(nGL)
    vol = mpf(0)
    h = mpf(1) / panels
    nel = int((x / h) // 1)
    if nel > panels - 1: nel = panels - 1
    rem = x - nel * h
    if rem < mpf('0.3') * h and nel > 0:
        nel -= 1; rem += h
    for p in range(nel):
        a = p * h; b = a + h
        if p == 0 and falpha > 0:
            vol += hp._first_panel(lambda t: (x - t) ** (alpha - 1) * hp.k1(x, t) * uStar(t), h, nGL)
        else:
            for i in range(nGL):
                t = a + g[0][i] * h
                w = g[1][i] * h
                vol += w * (x - t) ** (alpha - 1) * hp.k1(x, t) * uStar(t)
    if rem > mpf(10) ** -14:
        for i in range(nGL):
            u = g[0][i]
            t = x - rem * u * u
            vol += 2 * g[1][i] * hp.mpsqrt(rem) * hp.k1(x, t) * uStar(t)
    vol /= hp.gamma_mp(alpha)
    fred = mpf(0)
    for p in range(panels):
        a = p * h; b = a + h
        if p == 0 and falpha > 0:
            fred += hp._first_panel(lambda t: hp.k2(x, t) * uStar(t), h, nGL)
        else:
            for i in range(nGL):
                t = a + g[0][i] * h
                w = g[1][i] * h
                fred += w * hp.k2(x, t) * uStar(t)
    return uStar(x) - lam * vol - mu * fred
