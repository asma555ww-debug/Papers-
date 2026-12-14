"""Monte Carlo validation of the ICSS circular-shift bootstrap calibration.

Design A (size): stationary AR(1) matched to the Buffalo daily record
(lag-1 autocorrelation and marginal variance), no variance break.
Design B (size, seasonal heteroscedasticity): AR(1) with deterministic
annual variance modulation, no break.
Design C (power): as A with a genuine variance break at t=4891 (23 May
1997) of ratio 1.256 as measured in the record.
"""
import json
import numpy as np
import wavelets as w

rng = np.random.default_rng(2024)

import csv
with open('data/awnd_raw.csv') as f:
    rows = list(csv.DictReader(f))
x = np.array([float(r['AWND']) for r in rows])
n = len(x)
phi = float(np.corrcoef(x[:-1], x[1:])[0, 1])
sd = float(np.std(x))

t_break, ratio = 4891, float(np.sqrt(28.19858720098139 / 22.442797223599403))

def sim_null(n, phi, sd, seasonal=False):
    e = rng.standard_normal(n)
    y = np.empty(n)
    y[0] = e[0]
    for t in range(1, n):
        y[t] = phi * y[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
    y = y * sd
    if seasonal:
        t = np.arange(n)
        amp = 0.18
        y = y * (1 + amp * np.cos(2 * np.pi * (t - 15) / 365.25))
    return y

def run(design, reps, B=500):
    det = 0
    near = 0
    near100 = 0
    dists = []
    ps = []
    for _ in range(reps):
        if design == 'C':
            y = sim_null(n, phi, sd)
            y[t_break:] = y[t_break:] * ratio
        elif design == 'B':
            y = sim_null(n, phi, sd, seasonal=True)
        else:
            y = sim_null(n, phi, sd)
        cps = w.icss_detect(y, B=B, alpha=0.05, min_seg=256)
        ps.append(min((c['p'] for c in cps), default=1.0))
        if cps:
            det += 1
            if design == 'C':
                d = min(abs(c['t'] - t_break) for c in cps)
                dists.append(d)
                if d <= 100:
                    near100 += 1
                if d <= 30:
                    near += 1
    rate = det / reps
    return {'design': design, 'reps': reps, 'detect_rate': rate,
            'near_break_30d': near / reps if design == 'C' else None,
            'near_break_100d': near100 / reps if design == 'C' else None,
            'median_dist': float(np.median(dists)) if dists else None,
            'median_min_p': float(np.median(ps))}

out = [run('A', 300), run('B', 300), run('C', 200)]
out.append({'phi': phi, 'sd': sd, 'ratio': ratio ** 2, 't_break': t_break, 'n': n})
print(json.dumps(out, indent=1))
json.dump(out, open('icss_mc_validation.json', 'w'), indent=1)
