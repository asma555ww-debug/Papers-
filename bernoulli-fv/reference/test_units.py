import numpy as np
from bernoulli_collocation import *
from scipy.integrate import quad

basis = bernoulli_gs(4)
for m in range(4):
    for n in range(4):
        val = quad(lambda s: phi_eval(basis, m, s) * phi_eval(basis, n, s), 0, 1)[0]
        assert abs(val - (1.0 if m == n else 0.0)) < 1e-10, (m, n, val)
print('GS orthonormality OK')

rng = np.random.default_rng(0)
coeffs = rng.normal(size=4)
alpha = 0.5
x, a, b = 0.7, 0.1, 0.5
val_exact = moment_1d(x, a, b, coeffs, alpha)
val_num = quad(lambda t: (x - t) ** (alpha - 1) * np.polyval(coeffs[::-1], t), a, b)[0]
print('moment exact:', val_exact, ' numeric:', val_num, ' diff:', abs(val_exact - val_num))
assert abs(val_exact - val_num) < 1e-10

for L in (0.3, 1.0):
    s, W = gj_singular_rule(14, alpha, L)
    assert abs(W.sum() - L ** alpha / alpha) < 1e-12, (L, W.sum())
print('Gauss-Jacobi weights OK')

pc = polynomial_shift_scale(coeffs, -0.25, 2.0)
t = 0.3
assert abs(np.polyval(pc[::-1], t) - np.polyval(coeffs[::-1], 2 * t - 0.25)) < 1e-12
print('polynomial shift OK')

S = Scheme1D(1, 2, 0.5)
print('V1 shape', S.V1.shape)
print(np.round(S.V1, 3))

# exact moment stored in Scheme1D vs direct numerical integration of psi_a
K, M, alpha = 1, 2, 0.5
for a_idx in range(S.n1):
    j = a_idx // M
    for r in range(S.n1):
        xr = S.x[r]
        val = S.moment[(r, a_idx)]
        ea, eb = S.edges[j], S.edges[j + 1]
        if xr <= ea:
            assert val == 0.0
            continue
        b = min(eb, xr)
        h = 2.0 ** (-K)
        num = quad(lambda t: (xr - t) ** (alpha - 1) * basis_1d_values(np.array([t]), K, M, None, S.basis)[a_idx, 0], ea, b)[0]
        assert abs(val - num) < 1e-8, (a_idx, r, val, num)
print('Scheme1D exact moments OK')
