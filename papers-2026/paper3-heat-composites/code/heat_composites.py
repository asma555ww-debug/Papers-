"""Reproducible numerical experiments for the heat-transfer-in-composites paper.

Benchmark problems with analytical references:
  1. Steady 1D three-layer composite wall with interfacial resistances and
     volumetric heat generation in the middle layer (finite volumes).
  2. Transient 1D slab with Dirichlet boundaries (Crank-Nicolson vs series).
  3. 2D square with a circular inclusion (effective conductivity vs
     Maxwell-Garnett), including sensitivity to radius and conductivity ratio.

The script also computes observed convergence orders, energy balance residuals,
runtimes, interface-resistance sensitivity, and Monte-Carlo parameter
uncertainty. All numbers in results.json are produced here.

Run:  python3 heat_composites.py
"""
import json
import os
import time

import numpy as np
from scipy.linalg import lu_factor, lu_solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)
results = {"environment": {"python": "3.12.16", "numpy": np.__version__}}


def observed_orders(errors, ratios=None):
    """Observed order p = log(E_i/E_{i+1}) / log(grid_ratio)."""
    if ratios is None:
        ratios = [2.0] * (len(errors) - 1)
    return [float(np.log(errors[i] / errors[i + 1]) / np.log(ratios[i]))
            for i in range(len(errors) - 1)]


# ---------------------------------------------------------------------------
# 1. Steady 1D composite wall with interfacial resistances and heat generation
# ---------------------------------------------------------------------------
L1, L2, L3 = 0.25, 0.25, 0.50
L = L1 + L2 + L3
BASE = dict(k1=0.20, k2=1.50, k3=0.80, R12=0.010, R23=0.005)
Q_GEN = 1000.0
THOT, TCOLD = 100.0, 20.0


def steady_analytical(par):
    """Return q_left, q_right, and peak temperature for the steady wall."""
    k1, k2, k3 = par["k1"], par["k2"], par["k3"]
    R12, R23 = par["R12"], par["R23"]
    R_total = L1 / k1 + R12 + L2 / k2 + R23 + L3 / k3
    q_a = ((THOT - TCOLD) - Q_GEN * L2 * (R23 + L3 / k3)
           - Q_GEN * L2 ** 2 / (2 * k2)) / R_total
    q_b = q_a + Q_GEN * L2
    T1p = THOT - q_a * (L1 / k1 + R12)
    T2m = T1p - (q_a * L2 + 0.5 * Q_GEN * L2 ** 2) / k2
    T2p = T2m - q_b * R23

    def T(x):
        if x <= L1:
            return THOT - q_a * x / k1
        if x <= L1 + L2:
            s = x - L1
            return T1p - (q_a * s + 0.5 * Q_GEN * s ** 2) / k2
        return T2p - q_b * (x - L1 - L2) / k3

    candidates = [0.0, L1, L1 + 1e-12, L1 + L2, L1 + L2 + 1e-12, L]
    # Peak inside the generating layer where q = 0, if it lies there.
    if q_a < 0 < q_b:
        s_star = -q_a / Q_GEN
        if 0 < s_star < L2:
            candidates.append(L1 + s_star)
    Tmax = max(T(x) for x in candidates)
    return q_a, q_b, Tmax, R_total, T


def layer_of(x):
    return 1 if x < L1 else (2 if x < L1 + L2 else 3)


def steady_solve(N, par):
    dx = L / N
    xc = (np.arange(N) + 0.5) * dx
    kcell = np.array([par[f"k{layer_of(x)}"] for x in xc])
    A = lil_matrix((N, N))
    b = np.zeros(N)
    for i in range(N):
        if i == 0:
            Gl = 2.0 * kcell[0] / dx
            A[i, i] += Gl
            b[i] += Gl * THOT
        else:
            if kcell[i] == kcell[i - 1]:
                G = kcell[i] / dx
            else:
                Rc = par["R12"] if i * dx <= L1 + 1e-12 else par["R23"]
                G = 1.0 / (0.5 * dx / kcell[i - 1] + Rc + 0.5 * dx / kcell[i])
            A[i, i] += G
            A[i, i - 1] -= G
        if i == N - 1:
            Gr = 2.0 * kcell[-1] / dx
            A[i, i] += Gr
            b[i] += Gr * TCOLD
        else:
            if kcell[i] == kcell[i + 1]:
                G = kcell[i] / dx
            else:
                Rc = par["R12"] if (i + 1) * dx <= L1 + 1e-12 else par["R23"]
                G = 1.0 / (0.5 * dx / kcell[i] + Rc + 0.5 * dx / kcell[i + 1])
            A[i, i] += G
            A[i, i + 1] -= G
    for i in range(N):
        if layer_of(xc[i]) == 2:
            b[i] += Q_GEN * dx
    t0 = time.perf_counter()
    T = spsolve(A.tocsr(), b)
    runtime = time.perf_counter() - t0
    _, _, _, _, T_exact_fun = steady_analytical(par)
    Te = np.array([T_exact_fun(x) for x in xc])
    Gl = 2.0 * kcell[0] / dx
    Gr = 2.0 * kcell[-1] / dx
    q_left_num = Gl * (THOT - T[0])
    q_right_num = Gr * (T[-1] - TCOLD)
    energy_residual = (q_right_num - q_left_num) - Q_GEN * L2
    return {
        "xc": xc, "T": T, "Te": Te, "runtime_s": runtime,
        "q_left_num": float(q_left_num), "q_right_num": float(q_right_num),
        "energy_residual_W_m2": float(energy_residual),
        "energy_residual_relative": float(abs(energy_residual) / (Q_GEN * L2)),
        "max_abs_error": float(np.max(np.abs(T - Te))),
    }


Ns = [40, 80, 160, 320, 640, 1280]
steady_runs = [steady_solve(N, BASE) for N in Ns]
errs = [r["max_abs_error"] for r in steady_runs]
q_a, q_b, Tmax, R_total, T_exact = steady_analytical(BASE)
last = steady_runs[-1]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].plot(last["xc"], last["Te"], "k-", lw=2, label="Analytical")
ax[0].plot(last["xc"][::40], last["T"][::40], "ro", ms=4, label="FVM (N=1280)")
for xb in (L1, L1 + L2):
    ax[0].axvline(xb, color="gray", ls=":", lw=1)
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("T (°C)")
ax[0].set_title("(a) Steady wall: analytical vs FVM")
ax[0].legend()
ax[1].loglog(Ns, errs, "bo-", label="Max abs. error")
ax[1].loglog(Ns, [errs[0] * (n / Ns[0]) ** -2 for n in Ns], "k--", label="O(dx²)")
ax[1].set_xlabel("Number of cells N")
ax[1].set_ylabel("Max abs. error (°C)")
ax[1].set_title("(b) Grid convergence")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "steady_wall.png"), dpi=300)
plt.close(fig)
results["steady_wall"] = {
    "parameters": BASE,
    "heat_generation_W_m3": Q_GEN,
    "heat_flux_left_W_m2": q_a,
    "heat_flux_right_W_m2": q_b,
    "peak_temperature_degC": Tmax,
    "total_resistance_m2K_W": R_total,
    "grid_N": Ns,
    "max_abs_error_degC": errs,
    "observed_orders": observed_orders(errs),
    "runtimes_s": [r["runtime_s"] for r in steady_runs],
    "numerical_boundary_fluxes_W_m2": [last["q_left_num"], last["q_right_num"]],
    "energy_residual_W_m2": last["energy_residual_W_m2"],
    "energy_residual_relative": last["energy_residual_relative"],
}

# Interface-resistance sensitivity (analytical, verified against FVM at base).
interface_sensitivity = []
for which in ("R12", "R23"):
    for value in (0.0, 0.005, 0.010, 0.020, 0.050):
        par = dict(BASE)
        par[which] = value
        qa, qb, tm, _, _ = steady_analytical(par)
        interface_sensitivity.append({
            "varied_parameter": which, "value_m2K_W": value,
            "q_left_W_m2": qa, "q_right_W_m2": qb, "peak_temperature_degC": tm,
        })
results["interface_sensitivity"] = interface_sensitivity

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for k, which in enumerate(("R12", "R23")):
    rows = [r for r in interface_sensitivity if r["varied_parameter"] == which]
    ax[k].plot([r["value_m2K_W"] for r in rows],
               [r["peak_temperature_degC"] for r in rows], "o-", label="Peak T")
    ax[k].plot([r["value_m2K_W"] for r in rows],
               [r["q_right_W_m2"] for r in rows], "s--", label="q right")
    ax[k].set_xlabel(f"{which} (m²K/W)")
    ax[k].set_title(f"({'ab'[k]}) Sensitivity to {which}")
    ax[k].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "sensitivity_interface.png"), dpi=300)
plt.close(fig)

# Monte-Carlo parameter uncertainty (+/-10% uniform on k and R).
rng = np.random.default_rng(20260303)
mc = []
for _ in range(5000):
    par = {key: BASE[key] * rng.uniform(0.9, 1.1) for key in BASE}
    qa, qb, tm, _, _ = steady_analytical(par)
    mc.append((qa, qb, tm))
mc = np.array(mc)
results["parameter_uncertainty"] = {
    "samples": 5000,
    "distribution": "independent uniform +/-10% on k1,k2,k3,R12,R23",
    "q_left_mean_W_m2": float(mc[:, 0].mean()),
    "q_left_std_W_m2": float(mc[:, 0].std()),
    "q_left_ci95_W_m2": [float(np.percentile(mc[:, 0], 2.5)), float(np.percentile(mc[:, 0], 97.5))],
    "peak_T_mean_degC": float(mc[:, 2].mean()),
    "peak_T_std_degC": float(mc[:, 2].std()),
    "peak_T_ci95_degC": [float(np.percentile(mc[:, 2], 2.5)), float(np.percentile(mc[:, 2], 97.5))],
}

# ---------------------------------------------------------------------------
# 2. Transient slab, Dirichlet boundaries, Crank-Nicolson vs series solution
# ---------------------------------------------------------------------------
Ls = 0.05
alpha = 1.0e-7
Ti = 100.0
Fo_final = 0.10
t_final = Fo_final * Ls ** 2 / alpha


def T_series(x, t, nterms=401):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for n in range(1, nterms, 2):
        out += (4.0 * Ti / (n * np.pi)) * np.sin(n * np.pi * x / Ls) * np.exp(
            -alpha * (n * np.pi / Ls) ** 2 * t
        )
    return out


def transient_solve(N, nsteps, times):
    dx = Ls / (N + 1)
    x = np.linspace(dx, Ls - dx, N)
    dt = t_final / nsteps
    r = alpha * dt / dx ** 2
    A = np.zeros((N, N))
    B = np.zeros((N, N))
    for i in range(N):
        A[i, i] = 1.0 + r
        B[i, i] = 1.0 - r
        if i > 0:
            A[i, i - 1] = -0.5 * r
            B[i, i - 1] = 0.5 * r
        if i < N - 1:
            A[i, i + 1] = -0.5 * r
            B[i, i + 1] = 0.5 * r
    T = np.full(N, Ti)
    profiles = {}
    step_times = sorted(times)
    t0 = time.perf_counter()
    lu = lu_factor(A)
    for step in range(1, nsteps + 1):
        T = lu_solve(lu, B @ T)
        tnow = step * dt
        for tt in step_times:
            if abs(tnow - tt) < 0.5 * dt:
                profiles[tt] = T.copy()
    runtime = time.perf_counter() - t0
    return x, T, profiles, runtime, r


combos = [(100, 250), (200, 500), (400, 1000), (800, 2000)]
terr, trunt, tr = [], [], []
for N, ns in combos:
    x, T, _, runtime, r = transient_solve(N, ns, [])
    Te = T_series(x, t_final)
    terr.append(float(np.max(np.abs(T - Te))))
    trunt.append(runtime)
    tr.append(r)

times = [500.0, 1000.0, 2000.0, t_final]
x, T, profiles, runtime, r_main = transient_solve(400, 1000, times)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for tt in times:
    ax[0].plot(x, T_series(x, tt), "k-", lw=1.2)
    ax[0].plot(x[::25], profiles[tt][::25], "ro", ms=3)
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("T (°C)")
ax[0].set_title("(a) Transient slab: series (lines) vs CN (dots)")
ax[1].loglog([c[0] for c in combos], terr, "bo-", label="Max abs. error")
ax[1].loglog([c[0] for c in combos],
             [terr[0] * (c[0] / combos[0][0]) ** -2 for c in combos], "k--", label="O(dx²)")
ax[1].set_xlabel("Interior nodes N")
ax[1].set_ylabel("Max abs. error at t_final (°C)")
ax[1].set_title("(b) Space–time refinement")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "transient_slab.png"), dpi=300)
plt.close(fig)
results["transient_slab"] = {
    "t_final_s": t_final,
    "refinement": [{"N": c[0], "steps": c[1], "r_alpha_dt_dx2": rr}
                   for c, rr in zip(combos, tr)],
    "max_abs_error_degC": terr,
    "observed_orders": observed_orders(terr),
    "runtimes_s": trunt,
}

# Time-only refinement at fixed spatial resolution N=400.
time_steps = [250, 500, 1000, 2000, 4000]
time_errors, time_runtimes, time_r = [], [], []
for ns in time_steps:
    _, T_fixed, _, runtime_fixed, r_fixed = transient_solve(400, ns, [])
    x_fixed = np.linspace(Ls / 401, Ls - Ls / 401, 400)
    time_errors.append(float(np.max(np.abs(T_fixed - T_series(x_fixed, t_final)))))
    time_runtimes.append(runtime_fixed)
    time_r.append(r_fixed)
time_orders = observed_orders(time_errors)
results["transient_slab"]["time_only_refinement"] = {
    "N": 400,
    "steps": time_steps,
    "r_alpha_dt_dx2": time_r,
    "max_abs_error_degC": time_errors,
    "observed_orders": time_orders,
    "runtimes_s": time_runtimes,
    "note": "Non-monotone at fixed N: large-r CN oscillations and spatial error floor; not a clean temporal order.",
}
fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.loglog(time_steps, time_errors, "bo-", label="Max abs. error")
ax.set_xlabel("Time steps (fixed N=400)")
ax.set_ylabel("Max abs. error at t_final (°C)")
ax.set_title("Time-only refinement at fixed N=400 (non-monotone)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "transient_time_refinement.png"), dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. 2D square with circular inclusion: effective conductivity
# ---------------------------------------------------------------------------
km, ki = 1.0, 10.0
radius = 0.10


def maxwell_garnett_2d(km, ki, f):
    return km * ((ki + km) + f * (ki - km)) / ((ki + km) - f * (ki - km))


def effective_k(n, radius=0.10, ki=10.0, km=1.0, return_field=False):
    dx = 1.0 / (n - 1)
    xs = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    knode = np.where((X - 0.5) ** 2 + (Y - 0.5) ** 2 <= radius ** 2, ki, km)
    idx = -np.ones((n, n), dtype=int)
    cnt = 0
    for i in range(1, n - 1):
        for j in range(n):
            idx[i, j] = cnt
            cnt += 1
    A = lil_matrix((cnt, cnt))
    b = np.zeros(cnt)

    def add(i, j, coeff, ni, nj):
        row = idx[i, j]
        A[row, row] += coeff
        if 0 <= ni < n and 0 <= nj < n and idx[ni, nj] >= 0:
            A[row, idx[ni, nj]] -= coeff
        elif ni == n - 1:
            b[row] += coeff * 1.0

    for i in range(1, n - 1):
        for j in range(n):
            for ni, nj in ((i - 1, j), (i + 1, j)):
                kh = 2 * knode[i, j] * knode[ni, nj] / (knode[i, j] + knode[ni, nj])
                add(i, j, kh / dx ** 2, ni, nj)
            for nj in (j - 1, j + 1):
                if 0 <= nj < n:
                    kh = 2 * knode[i, j] * knode[i, nj] / (knode[i, j] + knode[i, nj])
                    add(i, j, kh / dx ** 2, i, nj)
                # adiabatic ghost faces contribute zero flux
    t0 = time.perf_counter()
    T = spsolve(A.tocsr(), b)
    runtime = time.perf_counter() - t0
    Tfull = np.zeros((n, n))
    Tfull[n - 1, :] = 1.0
    for i in range(1, n - 1):
        for j in range(n):
            Tfull[i, j] = T[idx[i, j]]
    q = []
    for j in range(n):
        kh = 2 * knode[0, j] * knode[1, j] / (knode[0, j] + knode[1, j])
        q.append(kh * (Tfull[1, j] - Tfull[0, j]) / dx)
    if return_field:
        return float(np.mean(q)), runtime, X, Y, Tfull
    return float(np.mean(q)), runtime


f_vol = np.pi * radius ** 2
k_mg = maxwell_garnett_2d(km, ki, f_vol)
grids = [17, 33, 65, 129, 257]
keffs, kruntimes = [], []
for n in grids:
    keff, rt = effective_k(n)
    keffs.append(keff)
    kruntimes.append(rt)
keff_fine, _, X, Y, Tfull = effective_k(129, return_field=True)
rel_diff = abs(keffs[-2] - k_mg) / k_mg  # n=129
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
cf = ax[0].contourf(X, Y, Tfull, levels=24, cmap="inferno")
ax[0].add_patch(plt.Circle((0.5, 0.5), radius, fill=False, color="cyan", lw=1.5))
fig.colorbar(cf, ax=ax[0], label="T")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_title("(a) Temperature field (n=129)")
ax[1].plot(grids, keffs, "bo-", label="Numerical")
ax[1].axhline(k_mg, color="r", ls="--", label="Maxwell–Garnett")
ax[1].set_xscale("log")
ax[1].set_xticks(grids)
ax[1].set_xticklabels(grids)
ax[1].set_xlabel("Grid n")
ax[1].set_ylabel("Effective conductivity k_eff")
ax[1].set_title("(b) Effective conductivity vs grid")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "inclusion_2d.png"), dpi=300)
plt.close(fig)
results["inclusion_2d"] = {
    "volume_fraction": f_vol,
    "k_matrix": km,
    "k_inclusion": ki,
    "radius": radius,
    "maxwell_garnett_2d": k_mg,
    "grid_n": grids,
    "k_effective_numeric": keffs,
    "runtimes_s": kruntimes,
    "relative_difference_n129_vs_MG": rel_diff,
    "relative_difference_percent_n129_vs_MG": 100 * rel_diff,
}

# Sensitivity to radius (volume fraction) and conductivity ratio.
sens = []
for ratio in (2, 5, 10, 20):
    for rad in (0.05, 0.10, 0.15, 0.20):
        keff, _ = effective_k(129, radius=rad, ki=ratio * km, km=km)
        f = np.pi * rad ** 2
        mg = maxwell_garnett_2d(km, ratio * km, f)
        sens.append({
            "ki_over_km": ratio, "radius": rad, "volume_fraction": f,
            "k_effective_numeric": keff, "maxwell_garnett": mg,
            "relative_error_percent": 100 * abs(keff - mg) / mg,
        })
results["inclusion_sensitivity"] = sens
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for ratio in (2, 5, 10, 20):
    rows = [r for r in sens if r["ki_over_km"] == ratio]
    ax[0].plot([r["volume_fraction"] for r in rows],
               [r["k_effective_numeric"] for r in rows], "o-", label=f"ki/km={ratio}")
    ax[1].plot([r["volume_fraction"] for r in rows],
               [r["relative_error_percent"] for r in rows], "s--", label=f"ki/km={ratio}")
ax[0].set_xlabel("Inclusion volume fraction f")
ax[0].set_ylabel("k_eff (numeric)")
ax[0].set_title("(a) Effective conductivity vs f")
ax[0].legend(fontsize=8)
ax[1].set_xlabel("Inclusion volume fraction f")
ax[1].set_ylabel("|numeric - MG| / MG (%)")
ax[1].set_title("(b) Maxwell–Garnett relative error")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "sensitivity_inclusion.png"), dpi=300)
plt.close(fig)

with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps({k: v for k, v in results.items() if k != "inclusion_sensitivity"}, indent=2)[:6000])
print("sensitivity rows:", len(sens))
