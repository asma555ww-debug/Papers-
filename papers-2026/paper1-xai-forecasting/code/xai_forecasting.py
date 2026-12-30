"""Real numerical experiments for the XAI / nonlinear forecasting paper.

A synthetic nonlinear autoregressive series is generated:
    y_t = 0.4 y_{t-1} + 0.6 tanh(y_{t-1}) + eps_t,   eps_t ~ N(0, 0.3^2)

Three forecasters are trained on lag features (y_{t-1}, y_{t-2}, y_{t-3}):
  1. Linear AR ridge regression.
  2. Quadratic polynomial (NARX) ridge regression.
  3. A one-hidden-layer tanh MLP trained with Adam (numpy implementation).

Then:
  - split-conformal 90% prediction intervals are built on a calibration set
    and evaluated on a held-out test set (coverage and width);
  - exact Shapley values (interventional, background dataset) are computed
    for the polynomial model by enumerating all feature coalitions.

All numbers are produced by this script; the data are synthetic and labelled
as such. Run:  python3 xai_forecasting.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
os.makedirs(FIGS, exist_ok=True)

rng = np.random.default_rng(7)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
T = 6000
y = np.zeros(T)
for t in range(1, T):
    y[t] = 0.4 * y[t - 1] + 0.6 * np.tanh(2.0 * y[t - 1]) + rng.normal(0.0, 0.5)
y = y[500:]  # burn-in

X = np.column_stack([y[2:-1], y[1:-2], y[0:-3]])
Y = y[3:]
N = len(Y)
n_train, n_cal = 3000, 1000
X_tr, Y_tr = X[:n_train], Y[:n_train]
X_cal, Y_cal = X[n_train:n_train + n_cal], Y[n_train:n_train + n_cal]
X_te, Y_te = X[n_train + n_cal:], Y[n_train + n_cal:]

x_mean, x_std = X_tr.mean(0), X_tr.std(0)
y_mean, y_std = Y_tr.mean(), Y_tr.std()
Xs_tr = (X_tr - x_mean) / x_std
Xs_cal = (X_cal - x_mean) / x_std
Xs_te = (X_te - x_mean) / x_std
ys_tr = (Y_tr - y_mean) / y_std


def ridge_fit(Xf, yf, lam):
    Xa = np.column_stack([np.ones(len(Xf)), Xf])
    reg = lam * np.eye(Xa.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ yf)
    return w


def ridge_pred(w, Xf):
    return np.column_stack([np.ones(len(Xf)), Xf]) @ w


def poly_features(Xf):
    a, b, c = Xf[:, 0], Xf[:, 1], Xf[:, 2]
    return np.column_stack([a, b, c, a * a, b * b, c * c, a * b, a * c, b * c])


w_lin = ridge_fit(Xs_tr, ys_tr, 1e-6)
P_tr = poly_features(Xs_tr)
w_poly = ridge_fit(P_tr, ys_tr, 1e-4)


def mse_original(pred_std):
    pred = pred_std * y_std + y_mean
    return float(np.mean((pred - Y_te) ** 2))


pred_lin = ridge_pred(w_lin, Xs_te)
pred_poly = ridge_pred(w_poly, poly_features(Xs_te))

# ---------------------------------------------------------------------------
# MLP with one tanh hidden layer, trained with Adam
# ---------------------------------------------------------------------------
H = 16
W1 = rng.normal(0, 0.3, size=(3, H))
b1 = np.zeros(H)
W2 = rng.normal(0, 0.3, size=H)
b2 = 0.0
params = [W1, b1, W2, np.array(b2)]
m = [np.zeros_like(p_) for p_ in params]
v = [np.zeros_like(p_) for p_ in params]
beta1, beta2, eps, lr = 0.9, 0.999, 1e-8, 0.01
batch = 256
epochs = 400
step = 0
for epoch in range(epochs):
    perm = rng.permutation(len(Xs_tr))
    for start in range(0, len(Xs_tr), batch):
        idx = perm[start:start + batch]
        Xb, yb = Xs_tr[idx], ys_tr[idx]
        z1 = Xb @ W1 + b1
        a1 = np.tanh(z1)
        pred = a1 @ W2 + b2
        err = pred - yb
        dpred = 2.0 * err / len(Xb)
        dW2 = a1.T @ dpred
        db2 = dpred.sum()
        da1 = np.outer(dpred, W2)
        dz1 = da1 * (1.0 - a1 ** 2)
        dW1 = Xb.T @ dz1
        db1 = dz1.sum(0)
        grads = [dW1, db1, dW2, np.array(db2)]
        step += 1
        for k in range(4):
            m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
            v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
            mhat = m[k] / (1 - beta1 ** step)
            vhat = v[k] / (1 - beta2 ** step)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)
        W1, b1, W2, b2 = params
        b2 = float(b2)


def mlp_predict(Xs):
    return np.tanh(Xs @ W1 + b1) @ W2 + b2


pred_mlp = mlp_predict(Xs_te)

mses = {
    "Linear AR (ridge)": mse_original(pred_lin),
    "Quadratic NARX (ridge)": mse_original(pred_poly),
    "MLP (1 hidden layer)": mse_original(pred_mlp),
}

# ---------------------------------------------------------------------------
# Split-conformal intervals for the MLP
# ---------------------------------------------------------------------------
cal_pred = mlp_predict(Xs_cal) * y_std + y_mean
resid_cal = np.abs(Y_cal - cal_pred)
alpha = 0.10
q = float(np.quantile(resid_cal, 1 - alpha, method="higher"))
test_pred = pred_mlp * y_std + y_mean
covered = np.abs(Y_te - test_pred) <= q
coverage = float(covered.mean())
avg_width = 2 * q

# ---------------------------------------------------------------------------
# Exact Shapley values for the polynomial model (interventional)
# ---------------------------------------------------------------------------
background = Xs_tr[:200]
x0 = Xs_te[0]


def value(S):
    total = 0.0
    for b in background:
        xb = b.copy()
        for i in S:
            xb[i] = x0[i]
        total += ridge_pred(w_poly, poly_features(xb[None, :]))[0]
    return total / len(background)


import itertools
n_feat = 3
shapley = np.zeros(n_feat)
for i in range(n_feat):
    others = [j for j in range(n_feat) if j != i]
    for r in range(len(others) + 1):
        for S in itertools.combinations(others, r):
            S = set(S)
            weight = (len(S) * 1.0)  # placeholder, replaced below
            from math import factorial
            wgt = factorial(len(S)) * factorial(n_feat - len(S) - 1) / factorial(n_feat)
            shapley[i] += wgt * (value(S | {i}) - value(S))

# mean absolute Shapley over 50 test points for global importance
abs_shap = np.zeros(n_feat)
for x0 in Xs_te[:50]:
    def value2(S, x0=x0):
        total = 0.0
        for b in background:
            xb = b.copy()
            for i in S:
                xb[i] = x0[i]
            total += ridge_pred(w_poly, poly_features(xb[None, :]))[0]
        return total / len(background)
    for i in range(n_feat):
        others = [j for j in range(n_feat) if j != i]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                from math import factorial
                wgt = factorial(len(S)) * factorial(n_feat - len(S) - 1) / factorial(n_feat)
                abs_shap[i] += wgt * abs(value2(set(S) | {i}) - value2(set(S)))
abs_shap /= 50.0

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
seg = slice(0, 300)
ax[0].plot(Y_te[seg], "k-", lw=1.2, label="Actual")
ax[0].plot(test_pred[seg], "r--", lw=1.2, label="MLP forecast")
ax[0].fill_between(np.arange(300), test_pred[seg] - q, test_pred[seg] + q,
                   color="orange", alpha=0.25, label="90% conformal interval")
ax[0].set_title("One-step forecasts with conformal intervals")
ax[0].legend(fontsize=8)

ax[1].bar(mses.keys(), mses.values(), color=["tab:blue", "tab:orange", "tab:green"])
ax[1].set_ylabel("Test MSE")
ax[1].set_title("Forecast accuracy comparison")
ax[1].tick_params(axis="x", rotation=20)

ax[2].bar(["lag 1", "lag 2", "lag 3"], shapley, color="tab:purple")
ax[2].axhline(0, color="k", lw=0.8)
ax[2].set_ylabel("Shapley value (standardized units)")
ax[2].set_title("Exact Shapley attribution, test point 1")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "xai_forecasting.png"), dpi=300)
plt.close(fig)

results = {
    "data_generating_process": "y_t = 0.4 y_{t-1} + 0.6 tanh(2 y_{t-1}) + N(0, 0.5^2); synthetic",
    "split": {"train": n_train, "calibration": n_cal, "test": int(len(Y_te))},
    "test_mse": mses,
    "conformal": {"nominal_coverage": 0.90, "empirical_coverage": coverage,
                  "quantile_q": q, "average_interval_width": avg_width},
    "shapley_test_point_1": shapley.tolist(),
    "mean_abs_shapley_50_points": abs_shap.tolist(),
}
with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
