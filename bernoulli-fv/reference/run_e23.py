import numpy as np
import time
import json
from bernoulli_collocation import *

alpha = 0.5
lambda_ = 1.0
mu = 0.5


def u_star_sing(x1, x2):
    return (x1 * x2) ** 0.5 + (x1 * x2) ** 2


# --- manufacturing accuracy check for the singular solution
print('manufacturing check (Tv u* at sample points, n_elem=64 vs 128):')
pts = [(0.3, 0.4), (0.875, 0.875), (0.9, 0.2)]
for (xa, xb) in pts:
    v64 = Tv_exact_quad(u_star_sing, np.array([xa]), np.array([xb]), alpha, k_volterra, n_elem=64)[0]
    v128 = Tv_exact_quad(u_star_sing, np.array([xa]), np.array([xb]), alpha, k_volterra, n_elem=128)[0]
    print(f'  point ({xa},{xb}): Tv64={v64:.10e} Tv128={v128:.10e} diff={abs(v64-v128):.3e}')

results = []
for tag, gamma in (('E2', None), ('E3', 4)):
    for M in (2, 3, 4):
        prev = None
        for K in (1, 2, 3):
            t0 = time.time()
            data = assemble(K, M, alpha=alpha, lambda_=lambda_, mu=mu, gamma=gamma)
            S = data['S']
            x = data['x']
            n1 = S.n1
            X1 = np.repeat(x, n1)
            X2 = np.tile(x, n1)
            fvals = manufactured_rhs(u_star_sing, alpha, lambda_, mu, x1=X1, x2=X2)
            c = solve_collocation(data, fvals)
            l2, linf = errors(data, c, u_star_sing)
            kappa = condition_inf(data['A'])
            rate = None if prev is None else np.log2(prev / l2)
            results.append({'experiment': tag, 'M': M, 'K': K, 'N': data['N'],
                            'L2': l2, 'Linf': linf, 'rate': rate, 'kappa': kappa,
                            'gamma': gamma})
            print(f'{tag} M={M} K={K} N={data["N"]}: L2={l2:.3e} rate={rate} '
                  f'Linf={linf:.3e} kappa={kappa:.3e} t={time.time()-t0:.1f}s', flush=True)
            prev = l2

with open('results_e23.json', 'w') as f:
    json.dump(results, f, indent=2)
