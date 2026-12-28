import numpy as np
import json
import time
from bernoulli_collocation import *

alpha = 0.5
lambda_ = 1.0
mu = 0.5


def u_star_e1(x1, x2):
    return np.sin(np.pi * x1 * x2) + 0.5 * x1 * x2


# ================= E4: spectral study =================
K, M = 3, 2
print('E4: M=%d K=%d N=%d' % (M, K, M * M * 2 ** (2 * K)), flush=True)
e4 = []
configs = [
    ('Fredholm part, separable smooth kernel', dict(kernel_f=k_fredholm_separable)),
    ('Fredholm part, non-separable smooth kernel', dict(kernel_f=k_fredholm)),
    ('Singular Volterra part, separable kernel', dict(kernel_v=k_volterra_separable)),
    ('Singular Volterra part, non-separable kernel', dict(kernel_v=k_volterra)),
]
for name, kw in configs:
    t0 = time.time()
    if 'kernel_f' in kw:
        data = assemble(K, M, alpha=alpha, lambda_=0.0, mu=1.0, **kw)
        mat = data['Tf']
    else:
        data = assemble(K, M, alpha=alpha, lambda_=1.0, mu=0.0, **kw)
        mat = data['Tv']
    sv = np.linalg.svd(mat, compute_uv=False)
    svn = sv / sv[0]
    tol = 1e-13
    rank = int((svn > tol).sum())
    e4.append({'matrix': name, 'N': mat.shape[0],
               'sigma2_over_sigma1': float(svn[1]) if len(svn) > 1 else None,
               'sigma32_over_sigma1': float(svn[31]) if len(svn) > 31 else None,
               'sigma_last_over_sigma1': float(svn[-1]),
               'numerical_rank_at_1e-13': rank})
    print(f'  {name}: sigma2/sigma1={svn[1]:.3e} sigma32/sigma1={svn[31]:.3e} '
          f'last={svn[-1]:.3e} rank@1e-13={rank}/{mat.shape[0]} t={time.time()-t0:.1f}s', flush=True)
with open('results_e4.json', 'w') as f:
    json.dump(e4, f, indent=2)

# ================= sensitivity of condition numbers =================
print('\nSensitivity study:', flush=True)
sens = []
rng = np.random.default_rng(12345)
for tag, gamma in (('uniform', None), ('graded_gamma4', 4)):
    for M in (2, 3, 4):
        for K in (1, 2, 3):
            t0 = time.time()
            data = assemble(K, M, alpha=alpha, lambda_=lambda_, mu=mu, gamma=gamma)
            A = data['A']
            kappa = condition_inf(A)
            # row-equilibrated condition number
            row_norm = np.abs(A).sum(axis=1)
            D = 1.0 / row_norm
            Ae = D[:, None] * A
            kappa_eq = condition_inf(Ae)
            # rounding-level perturbation of the right-hand side
            S = data['S']
            x = data['x']
            n1 = S.n1
            X1 = np.repeat(x, n1)
            X2 = np.tile(x, n1)
            fvals = manufactured_rhs(u_star_e1, alpha, lambda_, mu, x1=X1, x2=X2)
            c0 = solve_collocation(data, fvals)
            nF = np.abs(fvals).max()
            nC = np.abs(c0).max()
            amps = []
            for seed in range(3):
                r = np.random.default_rng(1000 + seed)
                delta = 1e-12 * nF * r.standard_normal(fvals.size)
                c1 = solve_collocation(data, fvals + delta)
                amp = (np.abs(c1 - c0).max() / nC) / (np.abs(delta).max() / nF)
                amps.append(float(amp))
            sens.append({'mesh': tag, 'M': M, 'K': K, 'N': data['N'],
                         'kappa_inf': kappa, 'kappa_row_equilibrated': kappa_eq,
                         'perturbation_amplification': amps})
            print(f'  {tag} M={M} K={K}: kappa={kappa:.4e} kappa_eq={kappa_eq:.4e} '
                  f'amplification={np.round(amps, 2)} t={time.time()-t0:.1f}s', flush=True)
with open('results_sens.json', 'w') as f:
    json.dump(sens, f, indent=2)
print('done', flush=True)
