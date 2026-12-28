"""Reference implementation of the tensor-product Bernoulli wavelet collocation
method for 2D linear fractional Fredholm--Volterra integral equations of the second kind:

    u(x) = f(x) + lambda * Tv u(x) + mu * Tf u(x),   x in [0,1]^2

    Tv w(x) = 1/Gamma(alpha)^2 * int_0^x1 int_0^x2 (x1-t1)^(alpha-1)(x2-t2)^(alpha-1)
              k(x,t) w(t) dt
    Tf w(x) = int_0^1 int_0^1 k2(x,t) w(t) dt

All numerical results in this folder are produced by this file; no result is invented.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss
from scipy.special import roots_jacobi as _roots_jacobi, gamma as Gamma
from scipy.linalg import lu_factor, lu_solve
import sympy as sp
from functools import lru_cache


@lru_cache(maxsize=None)
def leggauss(n):
    return _leggauss(n)


@lru_cache(maxsize=None)
def roots_jacobi(n, alpha, beta):
    return _roots_jacobi(n, alpha, beta)

# ----------------------------------------------------------------- kernels
C0 = 1.0 / 3.0


def k_volterra(x1, x2, t1, t2):
    """Non-separable smooth Volterra kernel k(x,t)."""
    return C0 + x1 * t1 + x2 * t2 + 0.3 * np.sin(x1 * t2 + x2 * t1)


def k_fredholm(x1, x2, t1, t2):
    """Non-separable smooth Fredholm kernel k2(x,t) = 0.2 exp(-(x1 t1 + x2 t2))."""
    return 0.2 * np.exp(-(x1 * t1 + x2 * t2))


def k_fredholm_separable(x1, x2, t1, t2):
    """Separable smooth Fredholm kernel (1+x1+x2)/(1+t1+t2) = a(x) b(t)."""
    return (1.0 + x1 + x2) / (1.0 + t1 + t2)


def k_volterra_separable(x1, x2, t1, t2):
    """Separable Volterra kernel with the same separable structure."""
    return (1.0 + x1 + x2) / (1.0 + t1 + t2)


# ----------------------------------------------------------------- 1D basis
def bernoulli_gs(M):
    """Gram--Schmidt orthonormalization of Bernoulli polynomials B_0..B_{M-1}
    in L^2(0,1), exact in rational arithmetic.
    Returns list of (float_coeffs_ascending, norm_float) for phi_m = v_m / norm.
    """
    x = sp.symbols('x')
    bern = [sp.Poly(sp.bernoulli(m, x), x) for m in range(M)]
    ortho = []  # orthogonal (not normalized), rational coefficients
    norms2 = []
    for m in range(M):
        v = bern[m]
        for k in range(m):
            vk = ortho[k]
            num = sp.integrate(v.as_expr() * vk.as_expr(), (x, 0, 1))
            den = norms2[k]
            v = v - (num / den) * vk
        n2 = sp.integrate(v.as_expr() ** 2, (x, 0, 1))
        ortho.append(v)
        norms2.append(n2)
    out = []
    for m in range(M):
        coeffs = [float(c) for c in ortho[m].all_coeffs()[::-1]]  # ascending
        nrm = float(sp.sqrt(norms2[m]))
        out.append((np.array(coeffs), nrm))
    return out


def phi_eval(basis, m, s):
    """Evaluate orthonormal phi_m at array s."""
    coeffs, nrm = basis[m]
    return np.polyval(coeffs[::-1], s) / nrm


# ----------------------------------------------------------------- partitions
def elements(K, gamma=None):
    """Element boundaries of the dyadic (gamma=None) or gamma-graded partition."""
    n = 2 ** K
    h = 2.0 ** (-K)
    if gamma is None:
        return np.linspace(0.0, 1.0, n + 1)
    j = np.arange(n + 1)
    return (j * h) ** gamma


def reference_coord(x, j, K, gamma=None):
    """Reference coordinate sigma in [0,1] of physical point x in element j."""
    h = 2.0 ** (-K)
    if gamma is None:
        return (x - j * h) / h
    return (np.power(x, 1.0 / gamma) - j * h) / h


def basis_1d_values(x, K, M, gamma, basis):
    """Evaluate all 1D basis functions psi_a at points x (array).
    Returns array shape (n1, len(x)); n1 = M * 2^K. psi_a supported on one element.
    Dyadic: h^{-1/2} phi_m((x-jh)/h). Graded: h^{-1/2} phi_m((x^{1/gamma}-jh)/h).
    """
    n = 2 ** K
    h = 2.0 ** (-K)
    edges = elements(K, gamma)
    n1 = M * n
    X = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros((n1, X.size))
    for j in range(n):
        a, b = edges[j], edges[j + 1]
        mask = (X >= a) & (X <= b)
        if j == n - 1:
            mask = (X >= a) & (X <= b)
        if not np.any(mask):
            continue
        xs = X[mask]
        sigma = reference_coord(xs, j, K, gamma)
        for m in range(M):
            out[j * M + m, mask] = h ** (-0.5) * phi_eval(basis, m, sigma)
    return out


def collocation_1d(K, M, gamma):
    """Tensor collocation abscissas per variable: M Gauss-Legendre points per
    physical element. Returns array of length n1 = M*2^K (ordered by element)."""
    n = 2 ** K
    edges = elements(K, gamma)
    gl_x, gl_w = leggauss(M)
    pts = []
    for j in range(n):
        a, b = edges[j], edges[j + 1]
        pts.append(0.5 * (a + b) + 0.5 * (b - a) * gl_x)
    return np.concatenate(pts)


# ----------------------------------------------------------------- quadrature
def gl_rule(a, b, n):
    """n-point Gauss-Legendre rule on [a,b]: nodes, weights."""
    x, w = leggauss(n)
    return 0.5 * (a + b) + 0.5 * (b - a) * x, 0.5 * (b - a) * w


def gj_singular_rule(n, alpha, L):
    """n-point Gauss-Jacobi rule for int_0^L s^(alpha-1) g(s) ds.
    Returns nodes s_q in [0,L] and weights W_q (weight included)."""
    x, w = roots_jacobi(n, 0.0, alpha - 1.0)  # weight (1-x)^0 (1+x)^(alpha-1)
    s = 0.5 * L * (1.0 + x)
    W = (0.5 * L) ** alpha * w
    return s, W


# ----------------------------------------------------------------- exact moments
def moment_1d(x, a, b, coeffs_asc, alpha):
    """Exact int_a^b (x-t)^(alpha-1) p(t) dt for polynomial p with ascending
    coefficients coeffs_asc, over [a,b] subset [0,x].
    Expand p(t) = sum_k beta_k (x-t)^k, then integrate exactly."""
    if b <= a:
        return 0.0
    # beta_r = sum_{i>=r} c_i C(i,r) x^(i-r) (-1)^r
    deg = len(coeffs_asc) - 1
    beta = np.zeros(deg + 1)
    for i in range(deg + 1):
        ci = coeffs_asc[i]
        if ci == 0.0:
            continue
        for r in range(i + 1):
            beta[r] += ci * sp.binomial(i, r) * x ** (i - r) * ((-1) ** r)
    total = 0.0
    for r in range(deg + 1):
        if beta[r] == 0.0:
            continue
        total += beta[r] * ((x - a) ** (alpha + r) - (x - b) ** (alpha + r)) / (alpha + r)
    return total


# ----------------------------------------------------------------- scheme data
class Scheme1D:
    """Per-variable data: collocation points, basis values, and for each
    (collocation abscissa r, basis function a) the quadrature nodes inside the
    support of psi_a below x_r, with weights for the singular Volterra weight
    and plain weights for the Fredholm part, plus exact moments (dyadic)."""

    def __init__(self, K, M, alpha, gamma=None, nGL=10, nGJ=14):
        self.K, self.M, self.alpha, self.gamma = K, M, alpha, gamma
        self.n = 2 ** K
        self.n1 = M * self.n
        self.basis = bernoulli_gs(M)
        self.edges = elements(K, gamma)
        self.x = collocation_1d(K, M, gamma)  # collocation abscissas, length n1
        # V1[r,a] = psi_a(x_r)  (basis_1d_values returns [basis, point], so transpose)
        self.V1 = basis_1d_values(self.x, K, M, gamma, self.basis).T
        h = 2.0 ** (-K)
        # per (r,a): nodes and weighted basis values
        self.vol_nodes = {}   # (r,a) -> (t_q, U_q) with U_q = W_q psi_a(t_q), singular weight included
        self.fred_nodes = {}  # (a) -> (t_q, Wf_q psi_a(t_q)) plain GL on support element
        self.moment = {}      # (r,a) -> exact int (x_r-t)^(alpha-1) psi_a(t) dt (dyadic only)
        for a in range(self.n1):
            j = a // M
            m = a % M
            ea, eb = self.edges[j], self.edges[j + 1]
            coeffs, nrm = self.basis[m]
            # Fredholm: plain GL on the support element (full [0,1] partition)
            tq, wq = gl_rule(ea, eb, nGL)
            sig = reference_coord(tq, j, K, gamma)
            psi_vals = h ** (-0.5) * phi_eval(self.basis, m, sig)
            self.fred_nodes[a] = (tq, wq * psi_vals)
            for r in range(self.n1):
                xr = self.x[r]
                if xr <= ea:
                    self.vol_nodes[(r, a)] = (np.array([]), np.array([]))
                    self.moment[(r, a)] = 0.0
                    continue
                if xr >= eb:
                    # full support element below x_r: GL with singular weight
                    tq, wq = gl_rule(ea, eb, nGL)
                    W = wq * (xr - tq) ** (alpha - 1.0)
                else:
                    # partial element [ea, x_r]: Gauss-Jacobi for weight (x_r-t)^(alpha-1)
                    L = xr - ea
                    s, W = gj_singular_rule(nGJ, alpha, L)
                    tq = xr - s
                sig = reference_coord(tq, j, K, gamma)
                psi_vals = h ** (-0.5) * phi_eval(self.basis, m, sig)
                self.vol_nodes[(r, a)] = (tq, W * psi_vals)
                if gamma is None:
                    # exact moment of psi_a (polynomial in t) over [ea, min(eb,x_r)]
                    b = min(eb, xr)
                    # psi_a(t) = h^{-1/2} phi_m((t-ea)/h); expand in t
                    # build polynomial coefficients of phi_m((t-ea)/h) in t
                    pc = polynomial_shift_scale(coeffs, -ea / h, 1.0 / h)
                    pc = pc * h ** (-0.5) / nrm
                    self.moment[(r, a)] = moment_1d(xr, ea, b, pc, alpha)
                else:
                    self.moment[(r, a)] = None  # not used for graded

    # ------------------------------------------------------------------


def polynomial_shift_scale(coeffs_asc, shift, scale):
    """Given p(t) with ascending coeffs, return coefficients of
    p(scale*t + shift) in t (ascending)."""
    deg = len(coeffs_asc) - 1
    out = np.zeros(deg + 1)
    for i in range(deg + 1):
        ci = coeffs_asc[i]
        if ci == 0.0:
            continue
        # (scale*t + shift)^i = sum_r C(i,r) scale^r shift^(i-r) t^r
        for r in range(i + 1):
            out[r] += ci * sp.binomial(i, r) * scale ** r * shift ** (i - r)
    return out


# ----------------------------------------------------------------- 2D assembly
def assemble(K, M, alpha=0.5, lambda_=1.0, mu=0.5, gamma=None,
             nGL=10, nGJ=14, kernel_v=k_volterra, kernel_f=k_fredholm,
             scheme='dyadic'):
    """Assemble the collocation matrix A = V - lambda Tv - mu Tf and interpolation V.
    Returns dict with A, V, Tv, Tf, V1, x (1D collocation points), scheme data."""
    graded = gamma is not None
    S = Scheme1D(K, M, alpha, gamma if graded else None, nGL=nGL, nGJ=nGJ)
    n1 = S.n1
    N = n1 * n1
    x = S.x
    # interpolation matrix V = kron(V1,V1)
    V = np.kron(S.V1, S.V1)
    # precompute per (r,a) scalar sums for the Volterra remainder
    # SA(r,a) = sum U_q, TA(r,a) = sum U_q t_q ; and Fredholm separable sums
    SA = np.zeros((n1, n1))
    TA = np.zeros((n1, n1))
    SF = np.zeros((n1, n1))  # sum Wf psi_a(t) exp(-x_r t) for k2_exp factorization
    for r in range(n1):
        xr = x[r]
        for a in range(n1):
            tq, U = S.vol_nodes[(r, a)]
            if tq.size:
                SA[r, a] = U.sum()
                TA[r, a] = (U * tq).sum()
            tf, UF = S.fred_nodes[a]
            SF[r, a] = (UF * np.exp(-xr * tf)).sum()
    # exact moments matrix (dyadic)
    Mmom = np.zeros((n1, n1))
    if not graded:
        for r in range(n1):
            for a in range(n1):
                Mmom[r, a] = S.moment[(r, a)]
    Tv = np.zeros((N, N))
    Tf = np.zeros((N, N))
    # collocation point coordinates
    X1 = np.repeat(x, n1)  # row (r,s): x1 = x_r
    X2 = np.tile(x, n1)    # x2 = x_s
    # kernel diagonal k(x,x)
    kdiag = kernel_v(X1, X2, X1, X2).reshape(n1, n1)
    g2 = Gamma(alpha) ** 2
    for a in range(n1):
        for b in range(n1):
            col = a * n1 + b
            # ---- Volterra ----
            if not graded:
                lead = kdiag * Mmom[:, a][:, None] * Mmom[:, b][None, :]
                # lead[r,s] = kdiag[r,s] M_a(r) M_b(s)
                Tv[:, col] = lead.ravel() / g2
            # remainder: sum over support nodes
            for r in range(n1):
                tA, UA = S.vol_nodes[(r, a)]
                if tA.size == 0:
                    continue
                SA_r = UA.sum()
                TA_r = (UA * tA).sum()
                for s in range(n1):
                    tB, UB = S.vol_nodes[(s, b)]
                    if tB.size == 0:
                        continue
                    SB_s = UB.sum()
                    TB_s = (UB * tB).sum()
                    xr, xs = x[r], x[s]
                    # sum UA_q UB_p k(x, t_qp)
                    # k = C0 + xr*t1 + xs*t2 + 0.3 sin(xr*t2 + xs*t1)
                    base = C0 * SA_r * SB_s + xr * TA_r * SB_s + xs * SA_r * TB_s
                    if kernel_v is k_volterra:
                        SS = 0.0
                        # vectorized double sum over q,p
                        arg = xr * tB[None, :] + xs * tA[:, None]
                        SS = 0.3 * (UA[:, None] * UB[None, :] * np.sin(arg)).sum()
                        kval = base + SS
                        kxx = kernel_v(xr, xs, xr, xs)
                        rem = kval - kxx * SA_r * SB_s
                    else:
                        # generic kernel: direct double sum
                        arg1 = np.broadcast_to(xr, (tA.size, tB.size))
                        arg2 = np.broadcast_to(xs, (tA.size, tB.size))
                        t1g = np.broadcast_to(tA[:, None], (tA.size, tB.size))
                        t2g = np.broadcast_to(tB[None, :], (tA.size, tB.size))
                        kv = kernel_v(arg1, arg2, t1g, t2g)
                        kxx = kernel_v(xr, xs, xr, xs)
                        rem = (UA[:, None] * UB[None, :] * (kv - kxx)).sum()
                    if graded:
                        # full integral: use k (not kappa); leading term not split
                        # Tv = 1/g2 * sum W1 W2 k(x,t) psi psi = 1/g2 * (kval_full)
                        # where kval_full uses kernel_v directly
                        if kernel_v is k_volterra:
                            arg = xr * tB[None, :] + xs * tA[:, None]
                            SS = 0.3 * (UA[:, None] * UB[None, :] * np.sin(arg)).sum()
                            kval = base + SS
                            Tv[r * n1 + s, col] += kval / g2
                        else:
                            arg1 = np.broadcast_to(xr, (tA.size, tB.size))
                            arg2 = np.broadcast_to(xs, (tA.size, tB.size))
                            t1g = np.broadcast_to(tA[:, None], (tA.size, tB.size))
                            t2g = np.broadcast_to(tB[None, :], (tA.size, tB.size))
                            kv = kernel_v(arg1, arg2, t1g, t2g)
                            Tv[r * n1 + s, col] += (UA[:, None] * UB[None, :] * kv).sum() / g2
                    else:
                        Tv[r * n1 + s, col] += rem / g2
            # ---- Fredholm ----
            if kernel_f is k_fredholm:
                # k2 = 0.2 exp(-(x1 t1 + x2 t2)) factorizes
                Tf[:, col] = (0.2 * SF[:, a][:, None] * SF[:, b][None, :]).ravel()
            elif kernel_f is k_fredholm_separable:
                # k2 = a(x) b(t), a(x)=1+x1+x2, b(t)=1/(1+t1+t2)
                # T_f Psi(x) = a(x) * Q_{a,b}, Q scalar per basis function
                Q = 0.0
                tA, UA = S.fred_nodes[a]
                tB, UB = S.fred_nodes[b]
                t1g = np.broadcast_to(tA[:, None], (tA.size, tB.size))
                t2g = np.broadcast_to(tB[None, :], (tA.size, tB.size))
                bv = 1.0 / (1.0 + t1g + t2g)
                Q = (UA[:, None] * UB[None, :] * bv).sum()
                aval = 1.0 + X1 + X2
                Tf[:, col] = aval * Q
            else:
                # generic Fredholm kernel: direct double sum per row block
                tA, UA = S.fred_nodes[a]
                tB, UB = S.fred_nodes[b]
                t1g = np.broadcast_to(tA[:, None], (tA.size, tB.size))
                t2g = np.broadcast_to(tB[None, :], (tA.size, tB.size))
                W2d = UA[:, None] * UB[None, :]
                for r in range(n1):
                    xr = x[r]
                    for s in range(n1):
                        xs = x[s]
                        kv = kernel_f(xr, xs, t1g, t2g)
                        Tf[r * n1 + s, col] = (W2d * kv).sum()
    A = V - lambda_ * Tv - mu * Tf
    return {'A': A, 'V': V, 'Tv': Tv, 'Tf': Tf, 'S': S, 'x': x, 'N': N,
            'lambda': lambda_, 'mu': mu, 'alpha': alpha, 'gamma': gamma,
            'kernel_v': kernel_v, 'kernel_f': kernel_f}


# ----------------------------------------------------------------- operators on functions
def _full_rules(n_elem, nGL):
    """Precomputed GL rules on each of n_elem uniform elements.
    Returns nodes, weights, element index per node, element right endpoint."""
    edges = np.linspace(0.0, 1.0, n_elem + 1)
    nodes, weights, eid, eright = [], [], [], []
    for j in range(n_elem):
        tq, wq = gl_rule(edges[j], edges[j + 1], nGL)
        nodes.append(tq)
        weights.append(wq)
        eid.append(np.full(tq.size, j))
        eright.append(np.full(tq.size, edges[j + 1]))
    return (np.concatenate(nodes), np.concatenate(weights),
            np.concatenate(eid), np.concatenate(eright))


def _rule_1d(xl, alpha, nGJ, full):
    """Composite 1D rule for int_0^xl (xl-t)^(alpha-1) g(t) dt at point xl,
    using precomputed full-element GL rules plus Gauss-Jacobi on the partial
    element containing xl."""
    t_full, w_full, eid, eright = full
    # Full elements: those strictly below xl. The element ending at (or containing)
    # xl is treated with Gauss-Jacobi so the endpoint singularity (xl-t)^(alpha-1)
    # is integrated exactly; plain Gauss-Legendre there would be inaccurate.
    mask = eright < xl
    parts_t = [t_full[mask]]
    parts_W = [w_full[mask] * (xl - t_full[mask]) ** (alpha - 1.0)]
    if (~mask).any():
        j = int(eid[~mask][0])
        n_elem = int(eid.max()) + 1
        a = j / n_elem
        if xl > a:
            L = xl - a
            s, W = gj_singular_rule(nGJ, alpha, L)
            parts_t.append(xl - s)
            parts_W.append(W)
    return np.concatenate(parts_t), np.concatenate(parts_W)


def Tv_exact_quad(u_star, x1, x2, alpha, kernel_v, n_elem=64, nGL=12, nGJ=14):
    """High-order composite quadrature of Tv u*(x) at points (x1,x2) arrays.
    Composite rule: n_elem elements per variable, GL on full elements,
    Gauss-Jacobi on the partial element containing x_l."""
    X1 = np.atleast_1d(x1)
    X2 = np.atleast_1d(x2)
    full = _full_rules(n_elem, nGL)
    out = np.zeros(X1.size)
    for idx in range(X1.size):
        xa, xb = X1[idx], X2[idx]
        t1, W1 = _rule_1d(xa, alpha, nGJ, full)
        t2, W2 = _rule_1d(xb, alpha, nGJ, full)
        T1 = t1[:, None]
        T2 = t2[None, :]
        WW = W1[:, None] * W2[None, :]
        kv = kernel_v(xa, xb, T1, T2)
        uv = u_star(T1, T2)
        out[idx] = (WW * kv * uv).sum() / Gamma(alpha) ** 2
    return out


def Tf_exact_quad(u_star, x1, x2, kernel_f, n_elem=64, nGL=12):
    """High-order composite Gauss-Legendre quadrature of Tf u*(x)."""
    X1 = np.atleast_1d(x1)
    X2 = np.atleast_1d(x2)
    t, W, _, _ = _full_rules(n_elem, nGL)
    T1 = t[:, None]
    T2 = t[None, :]
    WW = W[:, None] * W[None, :]
    UV = u_star(T1, T2)
    out = np.zeros(X1.size)
    for idx in range(X1.size):
        xa, xb = X1[idx], X2[idx]
        kv = kernel_f(xa, xb, T1, T2)
        out[idx] = (WW * kv * UV).sum()
    return out


def manufactured_rhs(u_star, alpha=0.5, lambda_=1.0, mu=0.5,
                     kernel_v=k_volterra, kernel_f=k_fredholm,
                     n_elem=64, nGL=12, nGJ=14, x1=None, x2=None):
    """f = u* - lambda Tv u* - mu Tf u* at points (x1,x2)."""
    X1 = np.atleast_1d(x1)
    X2 = np.atleast_1d(x2)
    u = u_star(X1, X2)
    Tv = Tv_exact_quad(u_star, X1, X2, alpha, kernel_v, n_elem, nGL, nGJ)
    Tf = Tf_exact_quad(u_star, X1, X2, kernel_f, n_elem, nGL)
    return u - lambda_ * Tv - mu * Tf


# ----------------------------------------------------------------- errors & conditioning
def solve_collocation(data, f_values):
    A = data['A']
    lu, piv = lu_factor(A)
    c = lu_solve((lu, piv), f_values)
    return c


def condition_inf(A):
    """kappa_infinity(A) = ||A||_inf ||A^{-1}||_inf via LU."""
    normA = np.abs(A).sum(axis=1).max()
    lu, piv = lu_factor(A)
    n = A.shape[0]
    Ainv = lu_solve((lu, piv), np.eye(n))
    normAinv = np.abs(Ainv).sum(axis=1).max()
    return normA * normAinv


def errors(data, c, u_star, nq=8):
    """L2 and Linf errors of u_N = sum c_j Psi_j vs exact u*, using nq-point
    Gauss-Legendre per variable per tensor element."""
    S = data['S']
    K, M, gamma = S.K, S.M, S.gamma
    n = S.n
    edges = elements(K, gamma)
    gl_x, _ = leggauss(nq)
    l2 = 0.0
    linf = 0.0
    n1 = S.n1
    for j in range(n):
        for l in range(n):
            a1, b1 = edges[j], edges[j + 1]
            a2, b2 = edges[l], edges[l + 1]
            t1 = 0.5 * (a1 + b1) + 0.5 * (b1 - a1) * gl_x
            t2 = 0.5 * (a2 + b2) + 0.5 * (b2 - a2) * gl_x
            w1 = 0.5 * (b1 - a1) * leggauss(nq)[1]
            w2 = 0.5 * (b2 - a2) * leggauss(nq)[1]
            T1 = t1[:, None]
            T2 = t2[None, :]
            WW = w1[:, None] * w2[None, :]
            exact = u_star(T1, T2)
            # u_N at these points: basis values per variable
            V1 = basis_1d_values(t1, K, M, gamma, S.basis)  # (n1, nq)
            V2 = basis_1d_values(t2, K, M, gamma, S.basis)
            # u_N(t1,t2) = sum_{a,b} c_{a,b} psi_a(t1) psi_b(t2)
            C = c.reshape(n1, n1)
            un = V1.T @ C @ V2  # (nq, nq): [p,q] = sum_{a,b} V1[a,p] C[a,b] V2[b,q]
            diff = exact - un
            l2 += (WW * diff ** 2).sum()
            linf = max(linf, np.abs(diff).max())
    return np.sqrt(l2), linf
