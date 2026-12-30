"""Reproducible experiments for the robust stochastic optimization paper.

Multi-product production/inventory decision problem under uncertain demand.
Policies:
  Nominal : optimize at mean demand.
  SAA     : sample-average approximation with independent uniform demands.
  Robust  : worst case over the box uncertainty set.
  DRO     : distributionally robust with marginal mean+support ambiguity sets.
            For convex recourse q_j(x,xi), the worst-case expectation over
            all distributions on [lo,hi] with fixed mean mu is the chord
            between q(lo) and q(hi); this gives an exact LP formulation.
  CVaR    : SAA-based 95% CVaR of total cost (Rockafellar-Uryasev LP).

All policies are evaluated on common independent Monte-Carlo scenarios with
confidence intervals. The script also runs SAA convergence, capacity and
penalty sensitivity, correlated-demand experiments, and scaling tests.

Run:  python3 robust_vs_stochastic.py
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)


def make_problem():
    return {
        "c": np.array([3.0, 4.0, 2.0, 5.0]),
        "p": np.array([10.0, 12.0, 8.0, 15.0]),
        "s": np.array([1.0, 1.5, 0.8, 2.0]),
        "B": 100.0,
        "lo": np.array([20.0, 15.0, 12.0, 8.0]),
        "hi": np.array([45.0, 40.0, 30.0, 25.0]),
    }


def recourse(x, demands, prob):
    short = np.maximum(demands - x, 0.0)
    surplus = np.maximum(x - demands, 0.0)
    return (short * prob["p"] - surplus * prob["s"]).sum(axis=1)


def solve_weighted(demands, weights, prob):
    """LP for weighted scenario recourse. demands (S,n), weights (S,n)."""
    demands = np.atleast_2d(demands)
    weights = np.atleast_2d(weights)
    S, n = demands.shape
    c, p, s, B = prob["c"], prob["p"], prob["s"], prob["B"]
    nx = n
    nu = S * n
    nv = S * n
    N = nx + nu + nv
    obj = np.zeros(N)
    obj[:nx] = c
    obj[nx:nx + nu] = (weights * p).reshape(-1)
    obj[nx + nu:] = (-weights * s).reshape(-1)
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


def solve_cvar(demands, alpha, prob):
    """SAA-based CVaR of total cost via Rockafellar-Uryasev LP."""
    demands = np.atleast_2d(demands)
    S, n = demands.shape
    c, p, s, B = prob["c"], prob["p"], prob["s"], prob["B"]
    nx = n
    nu = S * n
    nv = S * n
    i_eta = nx + nu + nv
    i_z = i_eta + 1
    N = i_z + S
    obj = np.zeros(N)
    obj[:nx] = c
    obj[i_eta] = 1.0
    obj[i_z:] = 1.0 / ((1 - alpha) * S)
    A_eq = lil_matrix((S * n, N))
    b_eq = demands.reshape(-1)
    for i in range(S):
        for j in range(n):
            row = i * n + j
            A_eq[row, j] = 1.0
            A_eq[row, nx + i * n + j] = 1.0
            A_eq[row, nx + nu + i * n + j] = -1.0
    # capacity + z_i >= Q_i - eta  ->  -z_i + Q_i - eta <= 0
    A_ub = lil_matrix((S + 1, N))
    b_ub = np.zeros(S + 1)
    A_ub[0, :nx] = 1.0
    b_ub[0] = B
    for i in range(S):
        row = i + 1
        A_ub[row, i_z + i] = -1.0
        A_ub[row, i_eta] = -1.0
        for j in range(n):
            A_ub[row, nx + i * n + j] = p[j]
            A_ub[row, nx + nu + i * n + j] = -s[j]
    bounds = [(0, None)] * (i_eta) + [(None, None)] + [(0, None)] * S
    res = linprog(obj, A_ub=A_ub.tocsr(), b_ub=b_ub,
                  A_eq=A_eq.tocsr(), b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:nx], float(res.fun), float(res.x[i_eta])


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(center - half), float(center + half))


def evaluate(x, D, prob, bootstrap_rng):
    total = x @ prob["c"] + recourse(x, D, prob)
    N = len(total)
    mean = float(total.mean())
    se = float(total.std(ddof=1) / np.sqrt(N))
    p95 = float(np.percentile(total, 95))
    # Bootstrap percentile CI for the 95th percentile (1000 replicates).
    boots = []
    for _ in range(1000):
        idx = bootstrap_rng.integers(0, N, N)
        boots.append(np.percentile(total[idx], 95))
    short_any = (D > x).any(axis=1)
    k = int(short_any.sum())
    ci_short = wilson_ci(k, N)
    tail = np.sort(total)[-max(1, int(0.05 * N)):]
    return {
        "production_sum": float(x.sum()),
        "capacity_slack": float(prob["B"] - x.sum()),
        "expected_total_cost": mean,
        "expected_cost_se": se,
        "expected_cost_ci95": [mean - 1.96 * se, mean + 1.96 * se],
        "p95_total_cost": p95,
        "p95_ci95_bootstrap": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "max_total_cost_sample": float(total.max()),
        "cvar95_out_of_sample": float(tail.mean()),
        "shortage_probability_any_product": float(short_any.mean()),
        "shortage_probability_ci95": list(ci_short),
        "shortage_probability_per_product": (D > x).mean(axis=0).tolist(),
        "expected_unmet_demand": float(np.maximum(D - x, 0).sum(axis=1).mean()),
        "worst_case_cost_at_hi": float(x @ prob["c"] + recourse(x, prob["hi"][None, :], prob)[0]),
    }


prob = make_problem()
lo, hi = prob["lo"], prob["hi"]
mean_d = 0.5 * (lo + hi)
n = len(lo)
rng = np.random.default_rng(20260101)

# --- solve the five policies ---
policies = {}
policies["Nominal"], obj_nom = solve_weighted(mean_d[None, :], np.ones((1, n)), prob)
S = 2000
D_saa = rng.uniform(lo, hi, size=(S, n))
policies["SAA"], obj_saa = solve_weighted(D_saa, np.full((S, n), 1.0 / S), prob)
policies["Robust"], obj_rob = solve_weighted(hi[None, :], np.ones((1, n)), prob)
# DRO: marginal mean+support ambiguity; endpoint weights from fixed mean.
w_hi = (mean_d - lo) / (hi - lo)
dem_dro = np.vstack([lo, hi])
weights_dro = np.vstack([1 - w_hi, w_hi])
policies["DRO"], obj_dro = solve_weighted(dem_dro, weights_dro, prob)
# CVaR 95%
policies["CVaR95"], obj_cvar, eta_cvar = solve_cvar(D_saa, 0.95, prob)

# --- common out-of-sample evaluation ---
D_eval = rng.uniform(lo, hi, size=(20000, n))
boot_rng = np.random.default_rng(777)
evaluation = {name: evaluate(x, D_eval, prob, boot_rng) for name, x in policies.items()}

# --- audits ---
audits = {}
audits["robust_objective_matches_worst_case"] = abs(obj_rob - evaluation["Robust"]["worst_case_cost_at_hi"])
# DRO objective equals directly computed weighted endpoint recourse at its x.
x_dro = policies["DRO"]
dro_direct = x_dro @ prob["c"] + float(np.sum(
    weights_dro * (np.maximum(dem_dro - x_dro, 0) * prob["p"]
                   - np.maximum(x_dro - dem_dro, 0) * prob["s"])))
audits["dro_objective_direct_difference"] = abs(obj_dro - dro_direct)
# CVaR objective check using eta and training recourse.
Q_train = x_dro @ prob["c"]  # placeholder to keep shapes explicit
x_cvar = policies["CVaR95"]
Q_cvar = recourse(x_cvar, D_saa, prob)
z = np.maximum(Q_cvar - eta_cvar, 0)
cvar_direct = x_cvar @ prob["c"] + eta_cvar + z.mean() / 0.05
audits["cvar_objective_direct_difference"] = abs(obj_cvar - cvar_direct)
audits["all_production_sums_within_capacity"] = all(
    evaluation[name]["production_sum"] <= prob["B"] + 1e-6 for name in policies)

# --- SAA convergence over scenario count and seeds ---
D_conv = np.random.default_rng(999).uniform(lo, hi, size=(5000, n))
saa_conv = []
for Sc in (100, 500, 1000, 2000, 5000):
    costs = []
    runtimes = []
    for seed in (11, 22, 33):
        rs = np.random.default_rng(seed)
        Ds = rs.uniform(lo, hi, size=(Sc, n))
        t0 = time.perf_counter()
        xs, _ = solve_weighted(Ds, np.full((Sc, n), 1.0 / Sc), prob)
        runtimes.append(time.perf_counter() - t0)
        costs.append(float(xs @ prob["c"] + recourse(xs, D_conv, prob).mean()))
    saa_conv.append({
        "S": Sc, "seeds": [11, 22, 33],
        "out_of_sample_expected_cost_mean": float(np.mean(costs)),
        "out_of_sample_expected_cost_std": float(np.std(costs)),
        "mean_runtime_s": float(np.mean(runtimes)),
    })
results_saa_conv = saa_conv

# --- capacity sensitivity ---
D_sens = np.random.default_rng(555).uniform(lo, hi, size=(5000, n))
D_saa_sens = np.random.default_rng(42).uniform(lo, hi, size=(2000, n))
capacity_sens = []
for Bval in (80.0, 100.0, 120.0, 140.0):
    prob_b = dict(prob)
    prob_b["B"] = Bval
    x_nom, _ = solve_weighted(mean_d[None, :], np.ones((1, n)), prob_b)
    x_saa, _ = solve_weighted(D_saa_sens, np.full((2000, n), 1 / 2000), prob_b)
    x_rob, _ = solve_weighted(hi[None, :], np.ones((1, n)), prob_b)
    x_dro, _ = solve_weighted(dem_dro, weights_dro, prob_b)
    row = {"B": Bval}
    for name, x in (("Nominal", x_nom), ("SAA", x_saa), ("Robust", x_rob), ("DRO", x_dro)):
        total = x @ prob_b["c"] + recourse(x, D_sens, prob_b)
        row[name] = {
            "expected_cost": float(total.mean()),
            "worst_case_at_hi": float(x @ prob_b["c"] + recourse(x, hi[None, :], prob_b)[0]),
            "production_sum": float(x.sum()),
        }
    capacity_sens.append(row)

# --- shortage-penalty sensitivity ---
penalty_sens = []
for gamma in (0.8, 1.0, 1.2):
    prob_g = dict(prob)
    prob_g["p"] = prob["p"] * gamma
    x_saa, _ = solve_weighted(D_saa_sens, np.full((2000, n), 1 / 2000), prob_g)
    x_rob, _ = solve_weighted(hi[None, :], np.ones((1, n)), prob_g)
    row = {"penalty_scale": gamma}
    for name, x in (("SAA", x_saa), ("Robust", x_rob)):
        total = x @ prob_g["c"] + recourse(x, D_sens, prob_g)
        row[name] = {
            "expected_cost": float(total.mean()),
            "worst_case_at_hi": float(x @ prob_g["c"] + recourse(x, hi[None, :], prob_g)[0]),
        }
    penalty_sens.append(row)

# --- correlated demands via a Gaussian copula ---
rho = 0.3
Sigma = np.full((n, n), rho)
np.fill_diagonal(Sigma, 1.0)
L = np.linalg.cholesky(Sigma)
rc = np.random.default_rng(2026)
Z = rc.normal(size=(5000, n)) @ L.T
U = ndtr(Z)
D_corr = lo + U * (hi - lo)
x_saa_corr, _ = solve_weighted(D_corr, np.full((5000, n), 1 / 5000), prob)
D_corr_eval = lo + ndtr(rc.normal(size=(10000, n)) @ L.T) * (hi - lo)
correlation = {}
for name, x in (("SAA_independent", policies["SAA"]),
                ("SAA_correlated", x_saa_corr),
                ("DRO", policies["DRO"]),
                ("Robust", policies["Robust"])):
    total = x @ prob["c"] + recourse(x, D_corr_eval, prob)
    correlation[name] = {
        "expected_cost_under_correlation": float(total.mean()),
        "p95_under_correlation": float(np.percentile(total, 95)),
        "shortage_probability_any": float((D_corr_eval > x).any(axis=1).mean()),
    }

# --- scaling test ---
scaling = []
for nprod in (4, 8, 16, 32, 64):
    rs = np.random.default_rng(nprod)
    pr = {
        "c": rs.uniform(2, 5, nprod),
        "p": rs.uniform(8, 15, nprod),
        "s": rs.uniform(0.5, 2, nprod),
        "lo": rs.uniform(5, 20, nprod),
        "hi": None,
        "B": 0.0,
    }
    pr["hi"] = pr["lo"] + rs.uniform(10, 30, nprod)
    pr["B"] = float((0.5 * (pr["lo"] + pr["hi"])).sum())
    Dsc = rs.uniform(pr["lo"], pr["hi"], size=(500, nprod))
    t0 = time.perf_counter()
    xs, _ = solve_weighted(Dsc, np.full((500, nprod), 1 / 500), pr)
    t_saa = time.perf_counter() - t0
    t0 = time.perf_counter()
    xr, _ = solve_weighted(pr["hi"][None, :], np.ones((1, nprod)), pr)
    t_rob = time.perf_counter() - t0
    scaling.append({"products": nprod, "scenarios": 500,
                    "saa_runtime_s": t_saa, "robust_runtime_s": t_rob,
                    "saa_production_sum": float(xs.sum()), "capacity": pr["B"]})

# --- figures ---
names = list(policies.keys())
X = np.array([policies[name] for name in names])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
width = 0.8 / len(names)
for k, name in enumerate(names):
    ax[0].bar(np.arange(n) + k * width, X[k], width, label=name)
ax[0].set_xticks(np.arange(n) + width * (len(names) - 1) / 2)
ax[0].set_xticklabels([f"product {j+1}" for j in range(n)])
ax[0].set_ylabel("Optimal production x* (units)")
ax[0].set_title("(a) Optimal first-stage decisions")
ax[0].legend(fontsize=8)
cost_samples = {name: policies[name] @ prob["c"] + recourse(policies[name], D_eval, prob)
                for name in names}
ax[1].boxplot([cost_samples[name] for name in names], tick_labels=names)
for k, name in enumerate(names, start=1):
    ax[1].plot(k, evaluation[name]["expected_total_cost"], "r+", ms=10, mew=2)
ax[1].set_ylabel("Total cost (cost units)")
ax[1].set_title("(b) Monte-Carlo cost distributions (+ = mean)")
ax[1].tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "robust_vs_saa.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for name in ("Nominal", "SAA", "Robust", "DRO"):
    ax[0].plot([r["B"] for r in capacity_sens],
               [r[name]["expected_cost"] for r in capacity_sens], "o-", label=name)
ax[0].set_xlabel("Capacity B")
ax[0].set_ylabel("Expected cost (Monte-Carlo)")
ax[0].set_title("(a) Capacity sensitivity")
ax[0].legend(fontsize=8)
ax[1].errorbar([r["S"] for r in saa_conv],
               [r["out_of_sample_expected_cost_mean"] for r in saa_conv],
               yerr=[r["out_of_sample_expected_cost_std"] for r in saa_conv],
               fmt="o-", capsize=4)
ax[1].set_xscale("log")
ax[1].set_xlabel("SAA scenarios S")
ax[1].set_ylabel("Out-of-sample expected cost")
ax[1].set_title("(b) SAA convergence over seeds")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "sensitivity_saa.png"), dpi=300)
plt.close(fig)

results = {
    "environment": {"python": "3.12.16", "numpy": np.__version__},
    "data": {"c": prob["c"].tolist(), "p": prob["p"].tolist(), "s": prob["s"].tolist(),
             "capacity": prob["B"], "demand_lo": lo.tolist(), "demand_hi": hi.tolist(),
             "demand_mean": mean_d.tolist(), "demand_model": "independent uniform marginals"},
    "policies": {name: policies[name].tolist() for name in names},
    "lp_objectives": {"nominal": obj_nom, "saa": obj_saa, "robust": obj_rob,
                      "dro": obj_dro, "cvar95": obj_cvar, "cvar_eta": eta_cvar},
    "monte_carlo_evaluation": evaluation,
    "audits": audits,
    "saa_convergence": saa_conv,
    "capacity_sensitivity": capacity_sens,
    "penalty_sensitivity": penalty_sens,
    "correlation_experiment": {"rho": rho, "results": correlation},
    "scaling": scaling,
}
with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps({"policies": results["policies"], "lp_objectives": results["lp_objectives"],
                  "audits": audits}, indent=2))
print("evaluation:")
for name in names:
    e = evaluation[name]
    print(name, "expected", round(e["expected_total_cost"], 3),
          "p95", round(e["p95_total_cost"], 3),
          "worst@hi", round(e["worst_case_cost_at_hi"], 3),
          "shortage", round(e["shortage_probability_any_product"], 4),
          "sum x", round(e["production_sum"], 4))
print("SAA convergence:", [(r["S"], round(r["out_of_sample_expected_cost_mean"], 3)) for r in saa_conv])
print("scaling:", [(r["products"], round(r["saa_runtime_s"], 3)) for r in scaling])
