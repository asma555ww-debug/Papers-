"""Real numerical experiments for the heat-transfer-in-composites paper.

Three standard benchmark problems with known analytical references:
  1. Steady 1D three-layer composite wall with interfacial (Kapitza) resistances.
  2. Transient 1D slab (Dirichlet BC) versus the eigenfunction series solution.
  3. 2D square with a circular conductive inclusion; effective conductivity
     versus the 2D Maxwell-Garnett estimate.

All numbers written to results.json are produced by this script.
Run:  python3 heat_composites.py
"""
import json
import os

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
results = {}

# ---------------------------------------------------------------------------
# 1. Steady 1D composite wall with interfacial resistances
# ---------------------------------------------------------------------------
L1, L2, L3 = 0.25, 0.25, 0.50
L = L1 + L2 + L3
k1, k2, k3 = 0.20, 1.50, 0.80          # W/(m.K)
R12, R23 = 0.010, 0.005                # m2.K/W interfacial resistances
THOT, TCOLD = 100.0, 20.0              # degC


def layer_of(x):
    if x < L1:
        return 1
    if x < L1 + L2:
        return 2
    return 3


def k_of(x):
    return {1: k1, 2: k2, 3: k3}[layer_of(x)]


Q_GEN = 1000.0  # volumetric heat generation in the middle layer (W/m3)

R_layer = [L1 / k1, L2 / k2, L3 / k3]
R_total = R_layer[0] + R12 + R_layer[1] + R23 + R_layer[2]
# Analytical flux at the left of the generating layer (source in layer 2 only)
q_a = ((THOT - TCOLD) - Q_GEN * L2 * (R23 + L3 / k3) - Q_GEN * L2 ** 2 / (2 * k2)) / R_total
q_b = q_a + Q_GEN * L2


def T_exact(x):
    """Analytical steady temperature at position x (interior points only)."""
    if x <= L1:
        return THOT - q_a * x / k1
    T1p = THOT - q_a * (L1 / k1 + R12)
    if x <= L1 + L2:
        s = x - L1
        return T1p - (q_a * s + 0.5 * Q_GEN * s ** 2) / k2
    T2m = T1p - (q_a * L2 + 0.5 * Q_GEN * L2 ** 2) / k2
    T2p = T2m - q_b * R23
    return T2p - q_b * (x - L1 - L2) / k3


def steady_solve(N):
    """Finite-volume solve on N cells; interfaces aligned with faces (N%4==0)."""
    dx = L / N
    xc = (np.arange(N) + 0.5) * dx
    kcell = np.array([k_of(x) for x in xc])
    A = lil_matrix((N, N))
    b = np.zeros(N)
    for i in range(N):
        # left face conductance
        if i == 0:
            Gl = 2.0 * kcell[0] / dx
            A[i, i] += Gl
            b[i] += Gl * THOT
        else:
            if kcell[i] == kcell[i - 1]:
                G = kcell[i] / dx
            else:
                Rc = R12 if i * dx <= L1 + 1e-12 else R23
                G = 1.0 / (0.5 * dx / kcell[i - 1] + Rc + 0.5 * dx / kcell[i])
            A[i, i] += G
            A[i, i - 1] -= G
        # right face conductance
        if i == N - 1:
            Gr = 2.0 * kcell[-1] / dx
            A[i, i] += Gr
            b[i] += Gr * TCOLD
        else:
            if kcell[i] == kcell[i + 1]:
                G = kcell[i] / dx
            else:
                Rc = R12 if (i + 1) * dx <= L1 + 1e-12 else R23
                G = 1.0 / (0.5 * dx / kcell[i] + Rc + 0.5 * dx / kcell[i + 1])
            A[i, i] += G
            A[i, i + 1] -= G
    for i in range(N):
        if layer_of(xc[i]) == 2:
            b[i] += Q_GEN * dx
    T = spsolve(A.tocsr(), b)
    Te = np.array([T_exact(x) for x in xc])
    return xc, T, Te


Ns = [40, 80, 160, 320, 640]
errs = []
for N in Ns:
    xc, T, Te = steady_solve(N)
    errs.append(float(np.max(np.abs(T - Te))))

xc, T, Te = steady_solve(640)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(xc, Te, "k-", lw=2, label="Analytical")
ax[0].plot(xc[::20], T[::20], "ro", ms=4, label="FVM (N=640)")
for xb in (L1, L1 + L2):
    ax[0].axvline(xb, color="gray", ls=":", lw=1)
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("T (°C)")
ax[0].set_title("Steady composite wall with interface resistances")
ax[0].legend()
ax[1].loglog(Ns, errs, "bo-")
ax[1].loglog(Ns, [errs[0] * (n / Ns[0]) ** -2 for n in Ns], "k--", label="O(dx²)")
ax[1].set_xlabel("Number of cells N")
ax[1].set_ylabel("Max abs. error (°C)")
ax[1].set_title("Grid convergence")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "steady_wall.png"), dpi=300)
plt.close(fig)
results["steady_wall"] = {
    "heat_flux_left_W_m2": q_a,
    "heat_flux_right_W_m2": q_b,
    "heat_generation_middle_layer_W_m3": Q_GEN,
    "total_resistance_m2K_W": R_total,
    "grid_N": Ns,
    "max_abs_error_degC": errs,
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
    lu = lu_factor(A)
    for step in range(1, nsteps + 1):
        T = lu_solve(lu, B @ T)
        tnow = step * dt
        for tt in step_times:
            if abs(tnow - tt) < 0.5 * dt:
                profiles[tt] = T.copy()
    return x, T, profiles


combos = [(100, 250), (200, 500), (400, 1000), (800, 2000)]
terr = []
for N, ns in combos:
    x, T, _ = transient_solve(N, ns, [])
    Te = T_series(x, t_final)
    terr.append(float(np.max(np.abs(T - Te))))

times = [500.0, 1000.0, 2000.0, t_final]
x, T, profiles = transient_solve(400, 1000, times)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for tt in times:
    ax[0].plot(x, T_series(x, tt), "k-", lw=1.2)
    ax[0].plot(x[::25], profiles[tt][::25], "ro", ms=3)
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("T (°C)")
ax[0].set_title("Transient slab: series (lines) vs Crank– Nicolson (dots)")
ax[1].loglog([c[0] for c in combos], terr, "bo-")
ax[1].loglog([c[0] for c in combos], [terr[0] * (c[0] / combos[0][0]) ** -2 for c in combos], "k--", label="O(dx²)")
ax[1].set_xlabel("Interior nodes N")
ax[1].set_ylabel("Max abs. error at t_final (°C)")
ax[1].set_title("Space–time refinement")
ax[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "transient_slab.png"), dpi=300)
plt.close(fig)
results["transient_slab"] = {
    "t_final_s": t_final,
    "refinement": [{"N": c[0], "steps": c[1]} for c in combos],
    "max_abs_error_degC": terr,
}

# ---------------------------------------------------------------------------
# 3. 2D square with circular inclusion: effective conductivity
# ---------------------------------------------------------------------------
km, ki = 1.0, 10.0
radius = 0.10
f_vol = np.pi * radius ** 2
k_mg = km * ((ki + km) + f_vol * (ki - km)) / ((ki + km) - f_vol * (ki - km))


def effective_k(n):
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

    def add(i, j, coeff_i, coeff_nb, ni, nj, rhs=0.0):
        row = idx[i, j]
        A[row, row] += coeff_i
        if 0 <= ni < n and 0 <= nj < n and idx[ni, nj] >= 0:
            A[row, idx[ni, nj]] -= coeff_nb
        elif ni == n - 1:
            b[row] += coeff_nb * 1.0
        # ni==0 is Dirichlet T=0 -> no contribution

    for i in range(1, n - 1):
        for j in range(n):
            row = idx[i, j]
            # left/right faces
            for ni, nj in ((i - 1, j), (i + 1, j)):
                kh = 2 * knode[i, j] * knode[ni, nj] / (knode[i, j] + knode[ni, nj])
                G = kh / dx ** 2
                add(i, j, G, G, ni, nj)
            # top/bottom faces with adiabatic ghost nodes
            for nj in (j - 1, j + 1):
                if 0 <= nj < n:
                    kh = 2 * knode[i, j] * knode[i, nj] / (knode[i, j] + knode[i, nj])
                    G = kh / dx ** 2
                    add(i, j, G, G, i, nj)
                else:
                    # adiabatic: ghost node mirrored -> no net flux
                    pass
            # diagonal dominance fix for adiabatic boundaries: add missing flux as self term
            if j == 0 or j == n - 1:
                A[row, row] += 0.0  # zero-flux faces contribute nothing
    T = spsolve(A.tocsr(), b)
    Tfull = np.zeros((n, n))
    Tfull[0, :] = 0.0
    Tfull[n - 1, :] = 1.0
    for i in range(1, n - 1):
        for j in range(n):
            Tfull[i, j] = T[idx[i, j]]
    # effective conductivity from average flux through the left boundary
    q = []
    for j in range(n):
        kh = 2 * knode[0, j] * knode[1, j] / (knode[0, j] + knode[1, j])
        q.append(kh * (Tfull[1, j] - Tfull[0, j]) / dx)
    return float(np.mean(q)), X, Y, Tfull


keffs = []
for n in (33, 65, 129):
    keff, X, Y, Tfull = effective_k(n)
    keffs.append(keff)
    if n == 129:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        cf = ax.contourf(X, Y, Tfull, levels=24, cmap="inferno")
        ax.add_patch(plt.Circle((0.5, 0.5), radius, fill=False, color="cyan", lw=1.5))
        fig.colorbar(cf, ax=ax, label="T")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("2D composite with circular inclusion (n=129)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "inclusion_2d.png"), dpi=300)
        plt.close(fig)
results["inclusion_2d"] = {
    "volume_fraction": f_vol,
    "k_matrix": km,
    "k_inclusion": ki,
    "maxwell_garnett_2d": k_mg,
    "grid_n": [33, 65, 129],
    "k_effective_numeric": keffs,
}

with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)

print(json.dumps(results, indent=2))
