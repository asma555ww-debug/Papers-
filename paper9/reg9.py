"""Paper 9: Regularization framework for nonlinear ill-posed inverse problems.

Test A: identification of a space-dependent heat conductivity q(x) in
    u_t - (q u_x)_x = 0,  u(0) = sin(pi x),  0 < x < 1,
from the final-time temperature profile u(T), T = 0.02.  Implicit-Euler
finite-difference forward solver with an exact tangent-linear (Fréchet)
derivative; damped Gauss-Newton minimization of the Tikhonov functional
    ||F(q) - g^delta||^2 + alpha ||q - q0||^2.

Test B: Hammerstein integral equation  T(u)(x) = int_0^1 k(x,t) u(t)^3 dt
with k the Dirichlet Green's function of -d^2/dx^2, Nyström midpoint
discretization; damped Gauss-Newton for  min ||T(u) - g^delta||^2 + alpha ||u||^2.

Parameter-choice rules compared against the oracle (alpha minimizing the
true L2 error, an information unavailable in practice):
  D  discrepancy principle (Morozov), tau = 1.1;
  L  Lepskii balancing principle, radius c_g delta / sqrt(alpha), c_g = 1/2;
  G  generalized cross-validation applied to the GN-linearized problem;
  C  L-curve corner (maximum discrete log-log curvature).
All numbers come from the computed results; output: results9.json, figs/.
"""
import json, math, os
import numpy as np
from scipy.linalg import solve_banded

OUT = '/workspace/papers/paper9'
# ================================================================ Test A
NX = 16          # interior unknowns
NT = 20          # implicit-Euler steps
T_END = 0.02


def trid(d, lo, up, r):
    n = len(d)
    ab = np.zeros((3, n))
    ab[0, 1:] = up
    ab[1, :] = d
    ab[2, :-1] = lo
    return solve_banded((1, 1), ab, r)


def forward_A(q, want_tangent=False, hvec=None):
    """Solve u_t - (q u_x)_x = 0, u(0)=sin(pi x), Dirichlet 0.
    Returns u(T) on interior nodes.  Tangent linear solver for F'(q)h:
        (I/tau - D(q)) V^{m+1} = V^m/tau + D(h) u^{m+1},  V^0 = 0."""
    h = 1.0 / (NX + 1)
    qf = np.concatenate(([0.0], q, [0.0]))

    def Dmats(qq):
        qm = 0.5 * (qq[:-1] + qq[1:])          # face conductivities
        main = -(qm[:-1] + qm[1:]) / h ** 2
        lo = qm[1:-1] / h ** 2
        return main, lo

    main, lo = Dmats(qf)
    up = lo
    u = np.sin(math.pi * h * np.arange(1, NX + 1))
    tau = T_END / NT
    V = np.zeros(NX) if want_tangent else None
    if want_tangent:
        qfh = np.concatenate(([0.0], hvec, [0.0]))
        hm, hl = Dmats(qfh)
        hu = hl
    for m in range(NT):
        r = u / tau
        u_new = trid(1.0 / tau - main, -lo, -up, r)
        if want_tangent:
            du = hm * u_new.copy()
            du[:-1] += hu * u_new[1:]
            du[1:] += hl * u_new[:-1]
            rv = V / tau + du
            V = trid(1.0 / tau - main, -lo, -up, rv)
        u = u_new
    if want_tangent:
        return u, V
    return u


def jacobian_A(q):
    """F'(q) as an (NX x NX) matrix (columns = tangent solutions)."""
    J = np.zeros((NX, NX))
    for j in range(NX):
        e = np.zeros(NX)
        e[j] = 1.0
        _, V = forward_A(q, want_tangent=True, hvec=e)
        J[:, j] = V
    return J


def gauss_newton_A(gd, alpha, q0, kmax=30, tol=1e-12):
    """Damped Gauss-Newton for  min_q ||F(q) - g^d||^2 + alpha ||q - q0||^2 ;
    backtracking line search on the Tikhonov functional keeps iterates in
    the region where the forward operator is well defined (q > 0)."""
    def phi(q):
        r = forward_A(q) - gd
        return float(r @ r) + alpha * float((q - q0) @ (q - q0))
    q = q0.copy()
    for k in range(kmax):
        Fq = forward_A(q)
        J = jacobian_A(q)
        r = gd - Fq
        rhs = J.T @ r - alpha * (q - q0)
        step = np.linalg.solve(J.T @ J + alpha * np.eye(NX), rhs)
        lam, ph = 1.0, phi(q)
        while lam > 1e-8:
            if phi(q + lam * step) <= ph:
                break
            lam *= 0.5
        q = q + lam * step
        if np.linalg.norm(lam * step) <= tol * max(1.0, np.linalg.norm(q)):
            break
    return q


def run_testA():
    h = 1.0 / (NX + 1)
    xs = h * np.arange(1, NX + 1)
    qstar = 1.0 + 0.5 * np.sin(2 * math.pi * xs)
    g = forward_A(qstar)
    q0 = np.ones(NX)
    alphas = 10.0 ** np.arange(-8.0, 2.01, 0.5)
    deltas_rel = (0.002, 0.005, 0.01, 0.02, 0.05)
    tau = 1.1
    res = {'alphas': alphas.tolist(), 'deltas': [],
           'qstar_err_L2_base': math.sqrt(np.trapezoid(qstar ** 2, xs)),
           'g_norm': float(np.linalg.norm(g))}
    qs = None
    for drel in deltas_rel:
        delta = drel * np.linalg.norm(g)
        level_rng = np.random.default_rng(20250419)
        noise = level_rng.standard_normal(NX)
        noise *= delta / np.linalg.norm(noise)
        gd = g + noise
        qs = np.array([gauss_newton_A(gd, a, q0) for a in alphas])
        errs = np.sqrt(np.trapezoid((qs - qstar) ** 2, xs, axis=1))
        resids = np.array([np.linalg.norm(forward_A(q) - gd) for q in qs])
        # --- D: discrepancy principle, largest alpha with residual <= tau*delta
        ok = np.where(resids <= tau * delta)[0]
        i_disc = int(ok[-1]) if len(ok) else None
        # --- L: Lepskii balancing (Bauer-Hohage form); alphas ascend, so the
        #     coarsest candidate is the largest index; finer = indices m < k.
        #     Noise-propagation bound: ||x_a^d - x_a|| <= c_g delta / sqrt(a),
        #     c_g = 1/2 from sup_s s/(s^2+alpha) <= 1/(2 sqrt(alpha)).
        Cg = 0.5
        kap = None
        for k in range(len(alphas) - 1, -1, -1):
            if all(np.linalg.norm(qs[k] - qs[m]) <=
                   Cg * delta / math.sqrt(alphas[m]) for m in range(k)):
                kap = k
                break
        if kap is None:
            kap = 0
        # --- G: GCV on the GN-linearized problem at each candidate
        gcv = np.zeros(len(alphas))
        for i, (a, q) in enumerate(zip(alphas, qs)):
            J = jacobian_A(q)
            r = forward_A(q) - gd
            s = np.linalg.svd(J, compute_uv=False)
            tr = float(len(s) - np.sum(s ** 2 / (s ** 2 + a)))
            gcv[i] = float(r @ r) / tr ** 2 if tr > 1e-12 else np.inf
        i_gcv = int(np.argmin(gcv))
        # --- C: L-curve corner (max discrete log-log curvature)
        lx = np.log(np.maximum(resids, 1e-300))
        ly = np.log(np.maximum(np.array([np.linalg.norm(q - q0) for q in qs]), 1e-300))
        curv = np.zeros(len(alphas))
        for i in range(1, len(alphas) - 1):
            p1 = np.array([lx[i - 1], ly[i - 1]])
            p2 = np.array([lx[i], ly[i]])
            p3 = np.array([lx[i + 1], ly[i + 1]])
            a_ = np.linalg.norm(p2 - p1)
            b_ = np.linalg.norm(p3 - p2)
            c_ = np.linalg.norm(p3 - p1)
            ar = 0.5 * abs((p2[0] - p1[0]) * (p3[1] - p1[1]) -
                           (p2[1] - p1[1]) * (p3[0] - p1[0]))
            curv[i] = 4.0 * ar / (a_ * b_ * c_) if (a_ * b_ * c_ > 0 and ar > 0 and np.isfinite(ar)) else 0.0
        i_lc = int(np.argmax(curv))
        io = int(np.argmin(errs))
        res.setdefault('recons', {})[str(drel)] = qs.tolist()
        res['deltas'].append({
            'delta_rel': drel, 'delta': float(delta),
            'i_disc': i_disc, 'i_lep': int(kap), 'i_gcv': i_gcv,
            'i_lc': i_lc, 'i_oracle': io,
            'norms': [float(np.linalg.norm(q - q0)) for q in qs],
            'a_disc': None if i_disc is None else float(alphas[i_disc]),
            'e_disc': None if i_disc is None else float(errs[i_disc]),
            'a_lep': float(alphas[kap]), 'e_lep': float(errs[kap]),
            'a_gcv': float(alphas[i_gcv]), 'e_gcv': float(errs[i_gcv]),
            'a_lc': float(alphas[i_lc]), 'e_lc': float(errs[i_lc]),
            'a_oracle': float(alphas[io]), 'e_oracle': float(errs[io]),
            'errs': errs.tolist(), 'resids': resids.tolist(),
            'gcv': gcv.tolist(),
        })
        print('A delta_rel=%.3f: disc=%s | lep=%.4f | gcv=%.4f | lc=%.4f | oracle=%.4f'
              % (drel,
                 'n/a' if i_disc is None else '%.4f' % errs[i_disc],
                 errs[kap], errs[i_gcv], errs[i_lc], errs[io]))
    res['qstar'] = qstar.tolist()
    res['x'] = xs.tolist()
    return res


# ================================================================ Test B
NB = 32          # midpoint Nyström nodes


def build_K():
    """Nyström discretization of  T(u)(x_i) = int_0^1 k(x_i,t) u(t)^3 dt,
    k = Dirichlet Green's function of -d^2/dx^2,
    k(x,t) = x(1-t) for x <= t, t(1-x) for t <= x."""
    tj = (np.arange(NB) + 0.5) / NB
    w = 1.0 / NB
    xi = tj.copy()
    K = np.where(xi[:, None] <= tj[None, :],
                 xi[:, None] * (1 - tj[None, :]),
                 tj[None, :] * (1 - xi[:, None])) * w
    return K, xi, tj


KB, XB, TB = build_K()


def T_B(u):
    return KB @ u ** 3


def gauss_newton_B(gd, alpha, u0, kmax=25, tol=1e-12):
    """Damped Gauss-Newton for  min_u ||T(u) - g^d||^2 + alpha ||u||^2
    (Jacobian = 3 K diag(u^2)), backtracking on the Tikhonov functional."""
    def phi(u):
        r = T_B(u) - gd
        return float(r @ r) + alpha * float(u @ u)
    u = u0.copy()
    for k in range(kmax):
        r = gd - T_B(u)
        J = 3.0 * (KB * (u ** 2)[None, :])
        rhs = J.T @ r - alpha * u
        step = np.linalg.solve(J.T @ J + alpha * np.eye(NB), rhs)
        lam, ph = 1.0, phi(u)
        while lam > 1e-8:
            if phi(u + lam * step) <= ph:
                break
            lam *= 0.5
        u = u + lam * step
        if np.linalg.norm(lam * step) <= tol * max(1.0, np.linalg.norm(u)):
            break
    return u


def run_testB():
    ustar = XB * (1 - XB) + 0.5 * np.sin(2 * math.pi * XB) ** 3
    g = T_B(ustar)
    alphas = 10.0 ** np.arange(-8.0, 1.01, 0.5)
    deltas_rel = (0.002, 0.005, 0.01, 0.02, 0.05)
    tau = 1.1
    res = {'alphas': alphas.tolist(), 'deltas': [], 'ustar': ustar.tolist(),
           'x': XB.tolist(), 'g_norm': float(np.linalg.norm(g))}
    us = None
    for drel in deltas_rel:
        delta = drel * np.linalg.norm(g)
        level_rng = np.random.default_rng(20250419)
        noise = level_rng.standard_normal(NB)
        noise *= delta / np.linalg.norm(noise)
        gd = g + noise
        us = np.array([gauss_newton_B(gd, a, np.ones(NB)) for a in alphas])
        errs = np.linalg.norm(us - ustar, axis=1) / math.sqrt(NB)
        resids = np.array([np.linalg.norm(T_B(u) - gd) for u in us])
        ok = np.where(resids <= tau * delta)[0]
        i_disc = int(ok[-1]) if len(ok) else None
        Cg = 0.5
        kap = None
        for k in range(len(alphas) - 1, -1, -1):
            if all(np.linalg.norm(us[k] - us[m]) <=
                   Cg * delta / math.sqrt(alphas[m]) for m in range(k)):
                kap = k
                break
        if kap is None:
            kap = 0
        gcv = np.zeros(len(alphas))
        for i, (a, u) in enumerate(zip(alphas, us)):
            J = 3.0 * (KB * (u ** 2)[None, :])
            r = T_B(u) - gd
            s = np.linalg.svd(J, compute_uv=False)
            tr = float(len(s) - np.sum(s ** 2 / (s ** 2 + a)))
            gcv[i] = float(r @ r) / tr ** 2 if tr > 1e-12 else np.inf
        i_gcv = int(np.argmin(gcv))
        lx = np.log(np.maximum(resids, 1e-300))
        ly = np.log(np.maximum(np.array([np.linalg.norm(u) for u in us]), 1e-300))
        curv = np.zeros(len(alphas))
        for i in range(1, len(alphas) - 1):
            p1 = np.array([lx[i - 1], ly[i - 1]])
            p2 = np.array([lx[i], ly[i]])
            p3 = np.array([lx[i + 1], ly[i + 1]])
            a_ = np.linalg.norm(p2 - p1)
            b_ = np.linalg.norm(p3 - p2)
            c_ = np.linalg.norm(p3 - p1)
            ar = 0.5 * abs((p2[0] - p1[0]) * (p3[1] - p1[1]) -
                           (p2[1] - p1[1]) * (p3[0] - p1[0]))
            curv[i] = 4.0 * ar / (a_ * b_ * c_) if (a_ * b_ * c_ > 0 and ar > 0 and np.isfinite(ar)) else 0.0
        i_lc = int(np.argmax(curv))
        io = int(np.argmin(errs))
        res.setdefault('recons', {})[str(drel)] = us.tolist()
        res['deltas'].append({
            'delta_rel': drel, 'delta': float(delta),
            'i_disc': i_disc, 'i_lep': int(kap), 'i_gcv': i_gcv,
            'i_lc': i_lc, 'i_oracle': io,
            'norms': [float(np.linalg.norm(u)) for u in us],
            'a_disc': None if i_disc is None else float(alphas[i_disc]),
            'e_disc': None if i_disc is None else float(errs[i_disc]),
            'a_lep': float(alphas[kap]), 'e_lep': float(errs[kap]),
            'a_gcv': float(alphas[i_gcv]), 'e_gcv': float(errs[i_gcv]),
            'a_lc': float(alphas[i_lc]), 'e_lc': float(errs[i_lc]),
            'a_oracle': float(alphas[io]), 'e_oracle': float(errs[io]),
            'errs': errs.tolist(), 'resids': resids.tolist(),
            'gcv': gcv.tolist(),
        })
        print('B delta_rel=%.3f: disc=%s | lep=%.4f | gcv=%.4f | lc=%.4f | oracle=%.4f'
              % (drel,
                 'n/a' if i_disc is None else '%.4f' % errs[i_disc],
                 errs[kap], errs[i_gcv], errs[i_lc], errs[io]))
    return res


def main():
    t0 = time.time()
    resA = run_testA()
    print('test A done (%.0fs)' % (time.time() - t0))
    resB = run_testB()
    print('test B done (%.0fs)' % (time.time() - t0))
    with open(os.path.join(OUT, 'results9.json'), 'w') as f:
        json.dump({'A': resA, 'B': resB}, f)
    print('saved results9.json')


if __name__ == '__main__':
    import time
    main()
