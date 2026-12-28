import numpy as np
import time
import json
from bernoulli_collocation import *

alpha = 0.5
lambda_ = 1.0
mu = 0.5


def u_star_e1(x1, x2):
    return np.sin(np.pi * x1 * x2) + 0.5 * x1 * x2


results = []
for M in (2, 3, 4):
    prev = None
    for K in (1, 2, 3):
        t0 = time.time()
        data = assemble(K, M, alpha=alpha, lambda_=lambda_, mu=mu)
        S = data['S']
        x = data['x']
        n1 = S.n1
        X1 = np.repeat(x, n1)
        X2 = np.tile(x, n1)
        fvals = manufactured_rhs(u_star_e1, alpha, lambda_, mu, x1=X1, x2=X2)
        c = solve_collocation(data, fvals)
        l2, linf = errors(data, c, u_star_e1)
        kappa = condition_inf(data['A'])
        rate = None if prev is None else np.log2(prev / l2)
        results.append({'experiment': 'E1', 'M': M, 'K': K, 'N': data['N'],
                        'L2': l2, 'Linf': linf, 'rate': rate, 'kappa': kappa})
        print(f'E1 M={M} K={K} N={data["N"]}: L2={l2:.3e} rate={rate} Linf={linf:.3e} kappa={kappa:.3e} t={time.time()-t0:.1f}s', flush=True)
        prev = l2

with open('results_e1.json', 'w') as f:
    json.dump(results, f, indent=2)
