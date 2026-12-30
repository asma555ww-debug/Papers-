"""Reproducible experiments for the XAI / nonlinear forecasting paper.

Main study uses real daily wind-speed observations (NOAA/GHCN, AWND in mph)
from three stations already stored in the repository:
  Buffalo   USW00014733 (awnd_raw.csv)
  Boston    USW00014739 (awnd_USW00014739.csv)
  New York  USW00094728 (awnd_USW00094728.csv)

Forecast task (indexing fixed throughout): at origin t, features are
    x_t = (y_t, y_{t-1}, ..., y_{t-L+1})
and the target is y_{t+H} for horizons H in {1,7,30} days.
Splits are time ordered and samples are built inside each split to avoid leakage.

Models: persistence, linear AR ridge, quadratic NARX ridge, and a one-hidden-layer
tanh MLP trained with Adam. Uncertainty: global split-conformal versus
rolling-window conformal intervals (a time-adaptive heuristic; no exact
distribution-free guarantee is claimed under temporal dependence).

Additional studies: multi-seed MLP uncertainty, moving-block bootstrap for paired
model comparison, lag and coverage-level sensitivity, exact interventional
Shapley values for the MLP, and a synthetic regime-shift stress test.

Run:  python3 xai_forecasting.py
"""
import itertools
import json
import os
from math import factorial

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
DATA_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "..", "windpaper", "data"))
os.makedirs(FIGS, exist_ok=True)

STATIONS = {
    "Buffalo": "awnd_raw.csv",
    "Boston": "awnd_USW00014739.csv",
    "New York": "awnd_USW00094728.csv",
}


def load_station(filename):
    """Select the longest recent daily window satisfying the quality rule.

    Quality rule: missing fraction <= 5% and longest consecutive missing gap <= 7 days.
    Candidate windows are tried from longest to shortest; if none qualifies, return None.
    """
    df = pd.read_csv(os.path.join(DATA_DIR, filename))
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["AWND"] = pd.to_numeric(df["AWND"], errors="coerce")
    df = df.set_index("DATE").sort_index()
    df = df[~df.index.duplicated(keep="first")].asfreq("D")
    for tail in (5000, 4000, 3000, 2000, 1500, 1000):
        d = df.tail(tail)
        n_days = int(len(d))
        if n_days == 0:
            continue
        miss = d["AWND"].isna().to_numpy()
        n_missing = int(miss.sum())
        max_run = run = 0
        for v in miss:
            run = run + 1 if v else 0
            max_run = max(max_run, run)
        missing_fraction = n_missing / n_days
        if missing_fraction <= 0.05 and max_run <= 7:
            d = d.copy()
            d["AWND"] = d["AWND"].interpolate(method="time", limit_direction="both")
            d = d.dropna()
            return d.index, d["AWND"].to_numpy(float), n_missing, n_days, int(max_run), int(tail)
    return None


def make_samples(y, H, L):
    """Samples inside one split: origin i, features y_i..y_{i-L+1}, target y_{i+H}."""
    N = len(y)
    idx = np.arange(L - 1, N - H)
    X = np.column_stack([y[idx - k] for k in range(L)])
    Y = y[idx + H]
    return X, Y, idx


def ridge_fit(Xf, yf, lam):
    Xa = np.column_stack([np.ones(len(Xf)), Xf])
    reg = lam * np.eye(Xa.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ yf)


def ridge_pred(w, Xf):
    return np.column_stack([np.ones(len(Xf)), Xf]) @ w


def poly_features(Xf):
    cols = [Xf, Xf ** 2]
    for i in range(Xf.shape[1]):
        for j in range(i + 1, Xf.shape[1]):
            cols.append((Xf[:, i] * Xf[:, j])[:, None])
    return np.column_stack(cols)


def train_mlp(X, y, seed=42, epochs=200, hidden=16, lr=0.01, batch=256):
    rng = np.random.default_rng(seed)
    L = X.shape[1]
    W1 = rng.normal(0, 0.3, size=(L, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.3, size=hidden)
    b2 = np.array(0.0)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for start in range(0, len(X), batch):
            idx = perm[start:start + batch]
            Xb, yb = X[idx], y[idx]
            a1 = np.tanh(Xb @ W1 + b1)
            pred = a1 @ W2 + b2
            dpred = 2.0 * (pred - yb) / len(Xb)
            dW2 = a1.T @ dpred
            db2 = dpred.sum()
            dz1 = np.outer(dpred, W2) * (1.0 - a1 ** 2)
            grads = [Xb.T @ dz1, dz1.sum(0), dW2, np.array(db2)]
            step += 1
            for k in range(4):
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                params[k] -= lr * (m[k] / (1 - beta1 ** step)) / (
                    np.sqrt(v[k] / (1 - beta2 ** step)) + eps)
            W1, b1, W2, b2 = params
    return {"W1": W1, "b1": b1, "W2": W2, "b2": float(b2)}


def mlp_predict(model, X):
    return np.tanh(X @ model["W1"] + model["b1"]) @ model["W2"] + model["b2"]


def point_metrics(y_true, pred):
    err = y_true - pred
    return {"MSE": float(np.mean(err ** 2)), "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2)))}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(center - half), float(center + half)]


def conformal_q(resids, alpha):
    m = len(resids)
    rank = int(np.ceil((m + 1) * (1 - alpha)))
    rank = min(max(rank, 1), m)
    return float(np.partition(resids, rank - 1)[rank - 1])


def interval_metrics(y_true, pred, q):
    lower, upper = pred - q, pred + q
    covered = (y_true >= lower) & (y_true <= upper)
    width = upper - lower
    alpha = 0.10
    score = width + (2 / alpha) * (lower - y_true) * (y_true < lower) \
        + (2 / alpha) * (y_true - upper) * (y_true > upper)
    k = int(covered.sum())
    return {
        "coverage": float(covered.mean()),
        "coverage_ci95_wilson": wilson_ci(k, len(y_true)),
        "mean_width": float(width.mean()),
        "mean_interval_score": float(score.mean()),
        "q_mean": float(np.mean(q)),
    }, lower, upper


def global_conformal(pred_cal, y_cal, pred_test, y_test, alpha=0.10):
    q = conformal_q(np.abs(y_cal - pred_cal), alpha)
    metrics, lower, upper = interval_metrics(y_test, pred_test, np.full(len(y_test), q))
    metrics["method"] = "global split-conformal"
    return metrics, lower, upper


def rolling_conformal(pred_cal, y_cal, pred_test, y_test, W=365, alpha=0.10):
    pool = list(np.abs(y_cal - pred_cal))
    res_test = np.abs(y_test - pred_test)
    qs, lowers, uppers = [], [], []
    for i in range(len(y_test)):
        window = pool[-W:]
        q = conformal_q(np.asarray(window), alpha)
        qs.append(q)
        lowers.append(pred_test[i] - q)
        uppers.append(pred_test[i] + q)
        pool.append(res_test[i])
    qs = np.array(qs)
    metrics, lower, upper = interval_metrics(y_test, pred_test, qs)
    metrics["method"] = f"rolling conformal (W={W})"
    return metrics, lower, upper, qs


def standardize_split(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te):
    xm, xs = X_tr.mean(0), X_tr.std(0)
    xs[xs == 0] = 1.0
    ym, ys = Y_tr.mean(), Y_tr.std()
    ys = ys if ys > 0 else 1.0
    return ((X_tr - xm) / xs, (Y_tr - ym) / ys,
            (X_cal - xm) / xs, (Y_cal - ym) / ys,
            (X_te - xm) / xs, (Y_te - ym) / ys,
            xm, xs, ym, ys)


def fit_and_predict(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te, seed=42):
    (Xs_tr, ys_tr, Xs_cal, ys_cal, Xs_te, ys_te,
     xm, xs, ym, ys) = standardize_split(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te)
    w_lin = ridge_fit(Xs_tr, ys_tr, 1e-6)
    w_poly = ridge_fit(poly_features(Xs_tr), ys_tr, 1e-4)
    mlp = train_mlp(Xs_tr, ys_tr, seed=seed)
    to_orig = lambda p: p * ys + ym
    return {
        "Linear AR": to_orig(ridge_pred(w_lin, Xs_te)),
        "Quadratic NARX": to_orig(ridge_pred(w_poly, poly_features(Xs_te))),
        "MLP": to_orig(mlp_predict(mlp, Xs_te)),
    }, {
        "Linear AR": (w_lin, xm, xs, ym, ys),
        "Quadratic NARX": (w_poly, xm, xs, ym, ys),
        "MLP": mlp,
    }, (Xs_cal, ys_cal, Xs_te, ys_te, xm, xs, ym, ys)


def shapley_mlp(model, x0, background):
    n_feat = len(x0)

    def value(S):
        Xb = background.copy()
        if S:
            Xb[:, list(S)] = x0[list(S)]
        return float(mlp_predict(model, Xb).mean())

    phi = np.zeros(n_feat)
    for i in range(n_feat):
        others = [j for j in range(n_feat) if j != i]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                S = set(S)
                wgt = factorial(len(S)) * factorial(n_feat - len(S) - 1) / factorial(n_feat)
                phi[i] += wgt * (value(S | {i}) - value(S))
    return phi


def block_bootstrap_diff(e_mlp, e_lin, block=30, B=5000, seed=123):
    diff = e_mlp - e_lin
    N = len(diff)
    rng = np.random.default_rng(seed)
    nblocks = int(np.ceil(N / block))
    starts = rng.integers(0, N - block + 1, size=(B, nblocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :N]
    means = diff[idx].mean(axis=1)
    return {
        "mean_abs_error_difference_MLP_minus_linear": float(diff.mean()),
        "block_bootstrap_ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "block_length": block, "replicates": B,
    }


# ---------------------------------------------------------------------------
# Load real data
# ---------------------------------------------------------------------------
data_info = {}
series = {}
included_stations = []
for name, filename in STATIONS.items():
    res = load_station(filename)
    if res is None:
        data_info[name] = {
            "file": filename, "included": False, "units": "mph",
            "exclusion_reason": "no recent window satisfying missing<=5% and max gap<=7 days",
        }
        continue
    dates, y, n_missing, n_days, max_run, tail_used = res
    missing_fraction = n_missing / n_days
    data_info[name] = {
        "file": filename, "station_rows_used": int(len(y)),
        "start": str(dates[0].date()), "end": str(dates[-1].date()),
        "window_days_used": int(tail_used),
        "missing_daily_values": n_missing, "days_in_window": n_days,
        "missing_fraction": missing_fraction,
        "max_consecutive_missing_days": max_run,
        "included": True, "units": "mph", "exclusion_reason": None,
    }
    series[name] = (dates, y)
    included_stations.append(name)

# ---------------------------------------------------------------------------
# Main experiment: 3 stations x 3 horizons
# ---------------------------------------------------------------------------
main_results = {}
main_cache = {}
for station, (dates, y) in series.items():
    n = len(y)
    n_tr, n_cal = int(0.70 * n), int(0.15 * n)
    splits = {"train": y[:n_tr], "cal": y[n_tr:n_tr + n_cal], "test": y[n_tr + n_cal:]}
    for H in (1, 7, 30):
        L = 3
        X_tr, Y_tr, _ = make_samples(splits["train"], H, L)
        X_cal, Y_cal, _ = make_samples(splits["cal"], H, L)
        X_te, Y_te, idx_te = make_samples(splits["test"], H, L)
        preds, models, extra = fit_and_predict(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te)
        preds["Persistence"] = X_te[:, 0]
        metrics = {name: point_metrics(Y_te, pred) for name, pred in preds.items()}
        Xs_cal, ys_cal, Xs_te, ys_te, xm, xs, ym, ys = extra
        mlp = models["MLP"]
        pred_cal = mlp_predict(mlp, Xs_cal) * ys + ym
        pred_test = preds["MLP"]
        glob, _, _ = global_conformal(pred_cal, Y_cal, pred_test, Y_te)
        roll, lower, upper, qs = rolling_conformal(pred_cal, Y_cal, pred_test, Y_te)
        key = f"{station}_H{H}"
        main_results[key] = {
            "point_metrics": metrics,
            "conformal_global": glob,
            "conformal_rolling": roll,
            "test_samples": int(len(Y_te)),
        }
        main_cache[key] = {
            "Y_te": Y_te, "pred_mlp": pred_test, "lower": lower, "upper": upper,
            "X_te_raw": X_te, "idx_te": idx_te, "preds": preds,
            "X_tr_raw": X_tr, "Y_tr_raw": Y_tr, "mlp": mlp,
            "pred_cal": pred_cal, "Y_cal": Y_cal, "xm": xm, "xs": xs, "ym": ym, "ys": ys,
        }

# ---------------------------------------------------------------------------
# Real seasonal regime evaluation for H=1 (Buffalo and Boston)
# ---------------------------------------------------------------------------
seasonal_results = {}
for station in included_stations:
    key = f"{station}_H1"
    c = main_cache[key]
    dates, _ = series[station]
    n = len(dates)
    n_tr, n_cal = int(0.70 * n), int(0.15 * n)
    origin_idx = n_tr + n_cal + c["idx_te"]
    target_dates = dates[origin_idx + 1]  # H = 1
    months = target_dates.month
    masks = {
        "winter_DJF": np.isin(months, [12, 1, 2]),
        "summer_JJA": np.isin(months, [6, 7, 8]),
    }
    q_global = conformal_q(np.abs(c["Y_cal"] - c["pred_cal"]), 0.10)
    pred = c["pred_mlp"]
    ytrue = c["Y_te"]

    def seasonal_cov(mask, lower, upper):
        if mask.sum() == 0:
            return None
        covered = (ytrue >= lower) & (ytrue <= upper)
        k = int(covered[mask].sum())
        nm = int(mask.sum())
        return {"coverage": float(covered[mask].mean()),
                "ci95_wilson": wilson_ci(k, nm), "n": nm}

    seasonal_results[station] = {
        season: {
            "global": seasonal_cov(mask, pred - q_global, pred + q_global),
            "rolling": seasonal_cov(mask, c["lower"], c["upper"]),
        }
        for season, mask in masks.items()
    }

# ---------------------------------------------------------------------------
# Buffalo H=1 additional studies
# ---------------------------------------------------------------------------
key = "Buffalo_H1"
cache = main_cache[key]
Y_te = cache["Y_te"]
pred_mlp = cache["pred_mlp"]
pred_lin = cache["preds"]["Linear AR"]

# Multi-seed MLP uncertainty (Buffalo H=1)
dates, y = series["Buffalo"]
n = len(y)
n_tr, n_cal = int(0.70 * n), int(0.15 * n)
X_tr, Y_tr, _ = make_samples(y[:n_tr], 1, 3)
X_cal, Y_cal, _ = make_samples(y[n_tr:n_tr + n_cal], 1, 3)
X_te, Y_te_seed, _ = make_samples(y[n_tr + n_cal:], 1, 3)
seed_study = []
for seed in (1, 2, 3, 4, 5):
    preds_s, _, _ = fit_and_predict(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te_seed, seed=seed)
    seed_study.append({"seed": seed, **point_metrics(Y_te_seed, preds_s["MLP"])})
seed_study_summary = {
    "MSE_mean": float(np.mean([r["MSE"] for r in seed_study])),
    "MSE_std": float(np.std([r["MSE"] for r in seed_study])),
}

# Paired block-bootstrap comparison (main MLP vs linear AR)
boot = block_bootstrap_diff(np.abs(Y_te - pred_mlp), np.abs(Y_te - pred_lin))

# Lag sensitivity
lag_sensitivity = []
for L in (2, 3, 5):
    dates, y = series["Buffalo"]
    n = len(y)
    n_tr, n_cal = int(0.70 * n), int(0.15 * n)
    X_tr, Y_tr, _ = make_samples(y[:n_tr], 1, L)
    X_cal, Y_cal, _ = make_samples(y[n_tr:n_tr + n_cal], 1, L)
    X_te, Y_teL, _ = make_samples(y[n_tr + n_cal:], 1, L)
    preds_L, _, _ = fit_and_predict(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_teL, seed=42)
    lag_sensitivity.append({
        "lags": L,
        "Linear AR_MSE": point_metrics(Y_teL, preds_L["Linear AR"])["MSE"],
        "MLP_MSE": point_metrics(Y_teL, preds_L["MLP"])["MSE"],
    })

# Coverage-level sensitivity for the main Buffalo H=1 MLP
alpha_sensitivity = []
cache_key = "Buffalo_H1"
# Recompute calibration predictions for the main model from cached standardized data.
main_extra = main_cache[key]
# Use stored calibration predictions and test predictions.
for alpha in (0.05, 0.10, 0.20):
    # rolling function uses alpha for quantile and interval score; interval_metrics
    # currently hard-codes alpha=0.10 for the score, so score is only compared at 0.10.
    pool = list(np.abs(main_extra["Y_cal"] - main_extra["pred_cal"]))
    res_test = np.abs(Y_te - pred_mlp)
    qs = []
    for i in range(len(Y_te)):
        q = conformal_q(np.asarray(pool[-365:]), alpha)
        qs.append(q)
        pool.append(res_test[i])
    qs = np.array(qs)
    lower, upper = pred_mlp - qs, pred_mlp + qs
    covered = (Y_te >= lower) & (Y_te <= upper)
    alpha_sensitivity.append({
        "alpha": alpha, "nominal_coverage": 1 - alpha,
        "empirical_coverage": float(covered.mean()),
        "coverage_ci95_wilson": wilson_ci(int(covered.sum()), len(Y_te)),
        "mean_width": float((2 * qs).mean()),
    })

# Exact Shapley values for the MLP (the best forecaster)
mlp_main = main_cache[key]["mlp"]
Xm, xs = main_cache[key]["xm"], main_cache[key]["xs"]
X_tr_std = (main_cache[key]["X_tr_raw"] - Xm) / xs
background = X_tr_std[:200]
x0 = (main_cache[key]["X_te_raw"][0] - Xm) / xs
shap_point = shapley_mlp(mlp_main, x0, background)
mean_abs_shap = []
for x0_i in main_cache[key]["X_te_raw"][:50]:
    phi = shapley_mlp(mlp_main, (x0_i - Xm) / xs, background)
    mean_abs_shap.append(np.abs(phi))
mean_abs_shap = np.mean(mean_abs_shap, axis=0)

# Shapley background-size stability and cross-station comparison
shap_stability = []
for bg_size in (50, 200):
    vals = []
    for x0_i in main_cache[key]["X_te_raw"][:20]:
        phi = shapley_mlp(mlp_main, (x0_i - Xm) / xs, X_tr_std[:bg_size])
        vals.append(np.abs(phi))
    shap_stability.append({"background_size": bg_size,
                           "mean_abs_shapley": np.mean(vals, axis=0).tolist()})
shap_stations = {}
for station in included_stations:
    c = main_cache[f"{station}_H1"]
    xm_s, xs_s = c["xm"], c["xs"]
    bg = (c["X_tr_raw"] - xm_s) / xs_s
    model_s = c["mlp"]
    vals = []
    for x0_i in c["X_te_raw"][:20]:
        phi = shapley_mlp(model_s, (x0_i - xm_s) / xs_s, bg[:200])
        vals.append(np.abs(phi))
    shap_stations[station] = np.mean(vals, axis=0).tolist()
lag_corr = spearmanr(main_cache[key]["X_tr_raw"]).correlation

# ---------------------------------------------------------------------------
# Synthetic regime-shift stress test (clearly labelled synthetic)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(99)
T = 4000
y = np.zeros(T)
for t in range(1, T):
    sigma = 0.5 if t < 3600 else 1.0
    y[t] = 0.4 * y[t - 1] + 0.6 * np.tanh(2 * y[t - 1]) + rng.normal(0, sigma)
y = y[200:]
n = len(y)
n_tr, n_cal = int(0.70 * n), int(0.15 * n)
X_tr, Y_tr, _ = make_samples(y[:n_tr], 1, 3)
X_cal, Y_cal, _ = make_samples(y[n_tr:n_tr + n_cal], 1, 3)
X_te, Y_te, idx_te = make_samples(y[n_tr + n_cal:], 1, 3)
preds_s, _, extra_s = fit_and_predict(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te, seed=42)
Xs_cal, ys_cal, Xs_te, ys_te, xm, xs, ym, ys = extra_s
# Recover the MLP by retraining deterministically with the same seed.
(Xs_tr, ys_tr, _, _, _, _, _, _, _, _) = standardize_split(X_tr, Y_tr, X_cal, Y_cal, X_te, Y_te)
mlp_shift = train_mlp(Xs_tr, ys_tr, seed=42)
pred_cal = mlp_predict(mlp_shift, Xs_cal) * ys + ym
pred_test = preds_s["MLP"]
# Classify test samples by target time relative to the shift at original t=3600.
shift_origin = 3600 - 200  # after burn-in removal
target_idx = idx_te + 1 + (n_tr + n_cal)
post = target_idx >= shift_origin
# Compute pre/post coverage explicitly for both methods.
def coverage_subset(y_true, pred, q, mask):
    if mask.sum() == 0:
        return None
    return float(((y_true >= pred - q) & (y_true <= pred + q))[mask].mean())

q_global = conformal_q(np.abs(Y_cal - pred_cal), 0.10)
pool = list(np.abs(Y_cal - pred_cal))
qs_roll = []
for i in range(len(Y_te)):
    qs_roll.append(conformal_q(np.asarray(pool[-365:]), 0.10))
    pool.append(np.abs(Y_te[i] - pred_test[i]))
qs_roll = np.array(qs_roll)
regime_shift = {
    "description": "synthetic series; noise sigma changes from 0.5 to 1.0 inside the test period",
    "global_coverage_pre_shift": coverage_subset(Y_te, pred_test, q_global, ~post),
    "global_coverage_post_shift": coverage_subset(Y_te, pred_test, q_global, post),
    "rolling_coverage_pre_shift": coverage_subset(Y_te, pred_test, qs_roll, ~post),
    "rolling_coverage_post_shift": coverage_subset(Y_te, pred_test, qs_roll, post),
}

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
seg = slice(0, 300)
ax[0].plot(Y_te[seg] if False else main_cache[key]["Y_te"][seg], "k-", lw=1.2, label="Actual")
ax[0].plot(pred_mlp[seg], "r--", lw=1.2, label="MLP forecast")
ax[0].fill_between(np.arange(300), main_cache[key]["lower"][seg], main_cache[key]["upper"][seg],
                   color="orange", alpha=0.25, label="Rolling 90% interval")
ax[0].set_xlabel("Test origin (index)")
ax[0].set_ylabel("Wind speed (mph)")
ax[0].set_title("(a) Buffalo, H=1: forecast and rolling interval")
ax[0].legend(fontsize=8)

models_order = ["Persistence", "Linear AR", "Quadratic NARX", "MLP"]
for k, H in enumerate((1, 7, 30)):
    rmse = [main_results[f"Buffalo_H{H}"]["point_metrics"][m]["RMSE"] for m in models_order]
    ax[1].bar(np.arange(len(models_order)) + k * 0.25, rmse, 0.25, label=f"H={H}")
ax[1].set_xticks(np.arange(len(models_order)) + 0.25)
ax[1].set_xticklabels(models_order, rotation=20)
ax[1].set_ylabel("Test RMSE (mph)")
ax[1].set_title("(b) Buffalo: accuracy by horizon")
ax[1].legend(fontsize=8)

for method, color in (("conformal_global", "tab:blue"), ("conformal_rolling", "tab:green")):
    cov = [main_results[f"Buffalo_H{H}"][method]["coverage"] for H in (1, 7, 30)]
    ax[2].plot([1, 7, 30], cov, "o-", color=color, label=method)
ax[2].axhline(0.90, color="k", ls="--", lw=1)
ax[2].set_xlabel("Horizon H (days)")
ax[2].set_ylabel("Empirical coverage")
ax[2].set_title("(c) Buffalo: 90% interval coverage")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "xai_forecasting.png"), dpi=300)
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ax[0].bar(["lag 1", "lag 2", "lag 3"], shap_point, color="tab:purple")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].set_ylabel("Shapley value (standardized MLP output)")
ax[0].set_title("(a) Exact Shapley, Buffalo H=1 test point 1")
for k_station, station in enumerate(included_stations):
    ax[1].bar(np.arange(3) + k_station * 0.25,
              shap_stations[station], 0.25, label=station)
ax[1].set_xticks(np.arange(3) + 0.25)
ax[1].set_xticklabels(["lag 1", "lag 2", "lag 3"])
ax[1].set_ylabel("Mean |Shapley| (20 test points)")
ax[1].set_title("(b) Shapley attribution by station, H=1")
ax[1].legend(fontsize=8)
ax[2].bar(["Global\npre", "Global\npost", "Rolling\npre", "Rolling\npost"],
          [regime_shift["global_coverage_pre_shift"], regime_shift["global_coverage_post_shift"],
           regime_shift["rolling_coverage_pre_shift"], regime_shift["rolling_coverage_post_shift"]],
          color=["tab:blue", "tab:blue", "tab:green", "tab:green"])
ax[2].axhline(0.90, color="k", ls="--", lw=1)
ax[2].set_ylabel("Empirical coverage")
ax[2].set_title("(c) Synthetic regime-shift stress test")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "xai_diagnostics.png"), dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
results = {
    "environment": {"python": "3.12.16", "numpy": np.__version__, "pandas": pd.__version__},
    "data": data_info,
    "forecast_indexing": "at origin t: x_t=(y_t,...,y_{t-L+1}), target y_{t+H}",
    "main_results": main_results,
    "buffalo_H1_multi_seed": seed_study,
    "buffalo_H1_multi_seed_summary": seed_study_summary,
    "buffalo_H1_block_bootstrap": boot,
    "lag_sensitivity": lag_sensitivity,
    "coverage_level_sensitivity": alpha_sensitivity,
    "shapley": {
        "test_point_1": shap_point.tolist(),
        "mean_abs_50_points": mean_abs_shap.tolist(),
        "background_stability": shap_stability,
        "by_station_H1": shap_stations,
        "lag_spearman_correlation": np.asarray(lag_corr).tolist(),
        "definition": "interventional, background dataset, exact coalition enumeration for the MLP",
    },
    "regime_shift_synthetic": regime_shift,
    "seasonal_regime_real_data": seasonal_results,
}
with open(os.path.join(HERE, "..", "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps({"data": data_info,
                  "Buffalo_H1_metrics": main_results["Buffalo_H1"],
                  "multi_seed": seed_study,
                  "bootstrap": boot,
                  "shapley_point": shap_point.tolist(),
                  "regime_shift": regime_shift}, indent=2)[:7000])
