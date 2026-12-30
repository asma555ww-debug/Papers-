"""Independent P1 finite-element check for the 2D circular-inclusion benchmark.

Solves div(k grad T)=0 on a unit square with left T=0, right T=1, and
adiabatic top/bottom boundaries. Material is assigned per triangle by its
centroid (a different geometry approximation from the FDM nodal mask).
The effective conductivity is computed from left-boundary reactions.

Run:  python3 fem_inclusion.py
"""
import json
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)


def fem_solve(n=65, km=1.0, ki=10.0, radius=0.10):
    xs = np.linspace(0.0, 1.0, n)
    N = n * n

    def idx(i, j):
        return i * n + j

    K = lil_matrix((N, N))
    for i in range(n - 1):
        for j in range(n - 1):
            triangles = [
                ((i, j), (i + 1, j), (i + 1, j + 1)),
                ((i, j), (i + 1, j + 1), (i, j + 1)),
            ]
            for tri in triangles:
                coords = np.array([[xs[p[0]], xs[p[1]]] for p in tri])
                centroid = coords.mean(axis=0)
                inside = (centroid[0] - 0.5) ** 2 + (centroid[1] - 0.5) ** 2 <= radius ** 2
                k = ki if inside else km
                x, y = coords[:, 0], coords[:, 1]
                det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
                area = abs(det) / 2.0
                grads = np.array([
                    [y[1] - y[2], x[2] - x[1]],
                    [y[2] - y[0], x[0] - x[2]],
                    [y[0] - y[1], x[1] - x[0]],
                ]) / det
                Ke = k * area * (grads @ grads.T)
                nodes = [idx(*p) for p in tri]
                for a in range(3):
                    for b in range(3):
                        K[nodes[a], nodes[b]] += Ke[a, b]

    fixed = set()
    T = np.zeros(N)
    for j in range(n):
        fixed.add(idx(0, j))
        fixed.add(idx(n - 1, j))
        T[idx(n - 1, j)] = 1.0
    free = np.array([i for i in range(N) if i not in fixed], dtype=int)
    K = K.tocsr()
    rhs = -K[free, :] @ T
    t0 = time.perf_counter()
    T[free] = spsolve(K[free][:, free], rhs)
    runtime = time.perf_counter() - t0
    reaction = K @ T
    left_nodes = [idx(0, j) for j in range(n)]
    k_eff = float(-reaction[left_nodes].sum())  # L=1, DeltaT=1
    return k_eff, runtime, T.reshape(n, n), xs


def maxwell_garnett_2d(km, ki, f):
    return km * ((ki + km) + f * (ki - km)) / ((ki + km) - f * (ki - km))


# Homogeneous validation: k_eff must equal 1.
hom_k, hom_rt, _, _ = fem_solve(n=33, km=1.0, ki=1.0, radius=0.10)

# Base case and grid refinement.
km, ki, radius = 1.0, 10.0, 0.10
f = np.pi * radius ** 2
mg = maxwell_garnett_2d(km, ki, f)
fem_results = {}
fields = {}
for n in (33, 65, 129, 257):
    keff, rt, Tfield, xs = fem_solve(n=n, km=km, ki=ki, radius=radius)
    fem_results[n] = {"k_eff": keff, "runtime_s": rt}
    fields[n] = (Tfield, xs)

# Compare with the FDM results stored by heat_composites.py.
with open(os.path.join(HERE, "..", "results.json")) as fh:
    fdm = json.load(fh)["inclusion_2d"]
fdm_map = {n: k for n, k in zip(fdm["grid_n"], fdm["k_effective_numeric"])}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
Tfield, xs = fields[129]
X, Y = np.meshgrid(xs, xs, indexing="ij")
cf = ax[0].contourf(X, Y, Tfield, levels=24, cmap="viridis")
ax[0].add_patch(plt.Circle((0.5, 0.5), radius, fill=False, color="red", lw=1.5))
fig.colorbar(cf, ax=ax[0], label="T")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_title("(a) P1 FEM temperature field (n=129)")
labels = ["FDM", "P1 FEM", "Maxwell–Garnett"]
fdm_fine = fdm_map[257]
fem_fine = fem_results[257]["k_eff"]
ax[1].bar(labels, [fdm_fine, fem_fine, mg], color=["tab:blue", "tab:orange", "tab:green"])
ax[1].set_ylabel("Effective conductivity k_eff")
ax[1].set_title("(b) Fine-grid comparison (n=257)")
for i, v in enumerate([fdm_fine, fem_fine, mg]):
    ax[1].text(i, v, f"{v:.6f}", ha="center", va="bottom", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fem_inclusion.png"), dpi=300)
plt.close(fig)

results = {
    "homogeneous_check": {"n": 33, "k_eff": hom_k, "expected": 1.0, "runtime_s": hom_rt},
    "base_case": {
        "km": km, "ki": ki, "radius": radius, "volume_fraction": f,
        "maxwell_garnett": mg,
        "fem": {str(n): fem_results[n] for n in fem_results},
        "fdm": {str(n): fdm_map[n] for n in fdm_map},
        "fem_relative_difference_vs_mg_percent_n257": 100 * abs(fem_fine - mg) / mg,
        "fdm_relative_difference_vs_mg_percent_n257": 100 * abs(fdm_fine - mg) / mg,
    },
}
with open(os.path.join(HERE, "..", "fem_results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
