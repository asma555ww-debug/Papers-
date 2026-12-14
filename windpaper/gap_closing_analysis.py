"""Gap-closing analyses for the wind paper.

1. Mean-vs-variance decomposition of the 23 May 1997 second-moment shift.
2. Pettitt test for a mean step (on seasonally adjusted anomalies).
3. ICSS on seasonally adjusted anomaly squares (break persistence).
4. Alternative null calibration: stationary bootstrap (destroys any break,
   preserves local dependence) cross-check of the 1997 ICSS p-value.
5. p-value stability in B (1,000 vs 5,000).
6. Circular block bootstrap CI sensitivity to block length (256/512/1024).
"""
import csv, json
import numpy as np
import wavelets as w

rng = np.random.default_rng(1997)

with open('data/awnd_raw.csv') as f:
    rows = list(csv.DictReader(f))
x = np.array([float(r['AWND']) for r in rows])
dates = [r['DATE'] for r in rows]
mon = np.array([int(d[5:7]) for d in dates])
n = len(x)
t_break = 4891
out = {}

# ---------------- 1. decomposition of the 1997 second-moment change ------
pre, post = x[:t_break], x[t_break:]
m1, m2 = pre.mean(), post.mean()
v1, v2 = pre.var(ddof=1), post.var(ddof=1)
e1, e2 = m1 ** 2 + v1, m2 ** 2 + v2
out['decomp'] = {
    'mean_pre': float(m1), 'mean_post': float(m2),
    'var_pre': float(v1), 'var_post': float(v2),
    'E2_pre': float(e1), 'E2_post': float(e2),
    'delta_E2': float(e2 - e1),
    'mean_part': float(m2 ** 2 - m1 ** 2),
    'var_part': float(v2 - v1),
}
d = out['decomp']
d['mean_share_pct'] = 100 * d['mean_part'] / d['delta_E2']
d['var_share_pct'] = 100 * d['var_part'] / d['delta_E2']
d['var_ratio'] = float(v2 / v1)
d['E2_ratio'] = float(e2 / e1)

# ---------------- 2. Pettitt mean-change test on anomalies ----------------
clim = np.array([np.mean(x[mon == m]) for m in range(1, 13)])
anom = x - clim[mon - 1]
ranks = np.argsort(np.argsort(anom)) + 1.0
cs = np.cumsum(ranks)
K = np.max(np.abs(2 * cs[:n - 1] - np.arange(1, n) * (n + 1)))
# exact-ish p via asymptotic approximation (valid for large n)
p_pet = 2.0 * np.exp(-6.0 * K ** 2 / (n ** 3 + n ** 2))
out['pettitt'] = {'K': float(K), 'p': float(p_pet),
                  't_at_K': int(np.argmax(np.abs(2 * cs[:n - 1] - np.arange(1, n) * (n + 1))))}

# ---------------- 3. ICSS on anomaly squares ------------------------------
cps_anom = w.icss_detect(anom, B=1000, alpha=0.05, min_seg=256)
out['icss_anom'] = cps_anom

# ---------------- 4. stationary-bootstrap null cross-check ----------------
# resample anomaly squares in exponential blocks (mean 512 d): destroys any
# break, preserves local dependence; calibrate the raw-scan statistic.
d2 = x ** 2
k_obs, stat_obs = w.icss_scan(d2)
sb = []
for _ in range(1000):
    idx = []
    p = rng.integers(0, n)
    while len(idx) < n:
        L = int(rng.geometric(1 / 512))
        idx.extend((p + np.arange(L)) % n)
        p = (p + L) % n
    r = d2[np.array(idx[:n])]
    sb.append(w.icss_scan(r)[1])
sb = np.array(sb)
p_stat = float((np.sum(sb >= stat_obs) + 1) / (len(sb) + 1))
out['stationary_bootstrap'] = {'stat': float(stat_obs), 'B': 1000, 'p': p_stat,
                               'shift_p_analysis': 0.003996003996003996}

# ---------------- 5. p-value stability in B --------------------------------
cps_B5k = w.icss_detect(x, B=5000, alpha=0.05, min_seg=256)
out['icss_B5000'] = cps_B5k

# ---------------- 6. CBB block-length sensitivity --------------------------
h, g = w.modwt_filters('sym4')
J = 10
sens = {}
for b in (256, 512, 1024):
    jmax = 6 if b == 512 else (5 if b == 256 else 7)
    boot = w.circ_block_bootstrap_wvar(x, h, g, J, B=500, bmax=b, jmax=jmax)
    sens[b] = {str(j): [float(v) for v in boot[j]] for j in sorted(boot)}
out['cbb_block_sensitivity'] = sens
W, V = w.modwt(x, h, g, J)
nu = {q['j']: q['nu2'] for q in w.wvar(W, len(h), J)}
out['nu2_point'] = {str(j): float(nu[j]) for j in range(1, 8)}

print(json.dumps(out, indent=1, default=float))
json.dump(out, open('gap_closing_results.json', 'w'), indent=1, default=float)
