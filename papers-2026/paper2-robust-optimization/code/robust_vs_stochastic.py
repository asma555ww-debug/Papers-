"""Real numerical experiments for the robust stochastic optimization paper.

A multi-product production/inventory decision problem under uncertain demand:
  - Nominal policy   : optimize at mean demand.
  - SAA policy       : sample-average approximation with 2000 demand scenarios.
  - Robust policy    : optimize against the worst case over a box uncertainty set.

Each policy is then evaluated on 20000 independent Monte-Carlo demand scenarios
(expected cost, 95th-percentile cost, shortage probability). All numbers are
produced by this script; nothing is fabricated.

Run:  python3 robust_vs_stochastic.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)

rng = np.random.default_rng(20260101)

n = 4
c = np.array([3.0, 4.0, 2.0, 5.0])          # unit production cost
p = np.array([10.0, 12.0, 8.0, 15.0])       # shortage penalty
s = np.array([1.0, 1.5, 0.8, 2.0])          # salvage value
B = 100.0                                    # total capacity
d_lo = np.array([20.0, 15.0, 12.0, 8.0])
d_hi = np.array([45.0, 40.0, 30.0, 25.0])
d_mean = 0.5 * (d_lo + d_hi)


def solve_policy(demands):
    """LP for the two-stage problem with the given scenario matrix (S x n)."""
    demands = np.atleast_2d(demands)
    S = demands.shape[0]
    nx = n
    nu = S * n
    nv = S * n
    N = nx + nu + nv

    obj = np.zeros(N)
    obj[:nx] = c
    obj[nx:nx + nu] = np.tile(p / S, S)
    obj[nx + nu:] = np.tile(-s / S, S)

    A_eq = lil_matrix((S * n, N))
    b_eq = demands.reshape(-1)
    for i in range(S):
        for j in range(n):
            row = i * n + j
            A_eq[row, j] = 1.0
            A_eq[row, nx + i * n + j] = 1.0
            A_eq[row, nx + nu + i * n + j] = -1.0

    A_ub = lil_matrix((1, N))
    A_ub[0, :nx] = 1.0
    res = linprog(obj, A_ub=A_ub.tocsr(), b_ub=[B],
                  A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:nx], float(res.fun)


def recourse(x, demands):
    """Total recourse cost for production vector x under scenarios (S x n)."""
    short = np.maximum(demands - x, 0.0)
    surplus = np.maximum(x - demands, 0.0)
    return (short * p - surplus * s).sum(axis=1)


policies = {}
policies["Nominal (mean demand)"], obj_nom = solve_policy(d_mean[None, :])
SAA_demands = rng.uniform(d_lo, d_hi, size=(2000, n))
policies["SAA (2000 scenarios)"], obj_saa = solve_policy(SAA_demands)
policies["Robust (box worst case)"], obj_rob = solve_policy(d_hi[None, :])

# Independent Monte-Carlo evaluation
D_eval = rng.uniform(d_lo, d_hi, size=(20000, n))
evaluation = {}
for name, x in policies.items():
    total = x @ c + recourse(x, D_eval)
    evaluation[name] = {
        "production_x": x.tolist(),
        "expected_total_cost": float(total.mean()),
        "p95_total_cost": float(np.percentile(total, 95)),
        "max_total_cost": float(total.max()),
        "shortage_probability": float((D_eval > x).any(axis=1).mean()),
        "expected_unmet_demand": float(np.maximum(D_eval - x, 0).sum(axis=1).mean()),
    }

worst_case = {name: float(x @ c + recourse(x, d_hi[None, :])[0])
              for name, x in policies.items()}

# ---- figures ----
x_names = ["Nominal", "SAA", "Robust"]
X = np.array([policies["Nominal (mean demand)"],
              policies["SAA (2000 scenarios)"],
              policies["Robust (box worst case)"]])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
width = 0.25
for k in range(3):
    ax[0].bar(np.arange(n) + k * width, X[k], width, label=x_names[k])
ax[0].set_xticks(np.arange(n) + width)
ax[0].set_xticklabels([f"product {j+1}" for j in range(n)])
ax[0].set_ylabel("Optimal production x*")
ax[0].set_title("Optimal first-stage decisions")
ax[0].legend()

for name, color in zip(policies.keys(), ["tab:blue", "tab:orange", "tab:green"]):
    x = policies[name]
    total = x @ c + recourse(x, D_eval)
    ax[1].hist(total, bins=70, alpha=0.45, label=name, color=color)
ax[1].set_xlabel("Total cost under 20000 Monte-Carlo demands")
ax[1].set_ylabel("Frequency")
ax[1].set_title("Cost distributions of the three policies")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "robust_vs_saa.png"), dpi=300)
plt.close(fig)

results = {
    "data": {"c": c.tolist(), "p": p.tolist(), "s": s.tolist(), "capacity": B,
             "demand_lo": d_lo.tolist(), "demand_hi": d_hi.tolist()},
    "lp_objectives": {"nominal": obj_nom, "saa": obj_saa, "robust": obj_rob},
    "worst_case_cost_at_dmax": worst_case,
    "monte_carlo_evaluation": evaluation,
}
with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
