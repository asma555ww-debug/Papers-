"""Adaptive multiscale wavelet analysis of observed daily wind speed.

Real data: GHCN-Daily (NOAA NCEI) daily average wind speed (AWND, m/s),
GHCND-USW00014733 (Buffalo, NY), 1984-01-01..2024-12-31, complete record.

Methods: MODWT with the LA(8) filter, MODWT wavelet variance with
asymptotic-normal, chi-square and circular-block-bootstrap confidence
intervals; Inclan-Tiao ICSS change-point detection on MODWT details with
circular-shift bootstrap calibration; seasonal wavelet variance; trend
analysis of annual statistics (Theil-Sen + Mann-Kendall + bootstrap).
"""
import csv, json, math, datetime as dt
import numpy as np
import pywt

rng = np.random.default_rng(20250101)
DATA = '/workspace/papers/windpaper/data'
OUT = '/workspace/papers/windpaper'

# ------------------------------------------------------------------ data
def load_awnd(path):
    rows = list(csv.DictReader(open(path)))
    recs = {}
    for r in rows:
        if r['AWND']:
            recs[r['DATE']] = float(r['AWND'])
    d0 = dt.date(1984, 1, 1); d1 = dt.date(2024, 12, 31)
    dates = [d0 + dt.timedelta(days=i) for i in range((d1 - d0).days + 1)]
    x = np.array([recs[d.isoformat()] for d in dates])
    return dates, x

# ------------------------------------------------------------------ MODWT
def modwt_filters(wavelet='sym4'):
    """Returns (hs, gw): MODWT scaling (low-pass) and wavelet (high-pass)
    filters, each of unit energy / sqrt(2) as required by the MODWT."""
    w = pywt.Wavelet(wavelet)
    hs = np.array(w.dec_lo) / math.sqrt(2.0)
    gw = np.array(w.dec_hi) / math.sqrt(2.0)
    return hs, gw

def _circ_conv_fft(x, f):
    n = len(x)
    return np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(f, n), n)

def _circ_corr_fft(x, f):
    n = len(x)
    return np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(f, n)), n)

def modwt(x, hs, gw, J):
    """MODWT pyramid. W[j-1]: wavelet coefficients at level j (high-pass);
    V[j-1]: scaling coefficients after level j (low-pass)."""
    n = len(x)
    W = np.zeros((J, n)); V = np.zeros((J, n))
    v = x.astype(float)
    for j in range(1, J + 1):
        Lj = (2 ** (j - 1)) * (len(hs) - 1) + 1
        gsj = np.zeros(Lj); gsj[::2 ** (j - 1)] = gw
        hsj = np.zeros(Lj); hsj[::2 ** (j - 1)] = hs
        W[j - 1] = _circ_conv_fft(v, gsj)
        v = _circ_conv_fft(v, hsj)
        V[j - 1] = v
    return W, V

def modwt_mra(x, hs, gw, J):
    """Multiresolution analysis (Percival & Mofjeld 1997): details d_1..d_J
    and smooth s_J via cascaded synthesis; sum(d_j) + s_J = x exactly."""
    n = len(x)
    W, V = modwt(x, hs, gw, J)

    def upsample(f, j):
        Lj = (2 ** (j - 1)) * (len(f) - 1) + 1
        fj = np.zeros(Lj); fj[::2 ** (j - 1)] = f
        return fj

    D = np.zeros((J, n))
    for j in range(1, J + 1):
        u = W[j - 1].copy()
        for k in range(j, 0, -1):
            u = _circ_corr_fft(u, upsample(gw if k == j else hs, k))
        D[j - 1] = u
    u = V[J - 1].copy()
    for k in range(J, 0, -1):
        u = _circ_corr_fft(u, upsample(hs, k))
    S = u
    assert np.allclose(D.sum(axis=0) + S - x, 0, atol=1e-6), 'MRA sum check'
    return D, S

def wvar(W, L, Jmax=None):
    """MODWT wavelet variance (unbiased, circular boundary)."""
    n = W.shape[1]
    out = []
    for j in range(1, W.shape[0] + 1):
        Lj = (2 ** j - 1) * (L - 1) + 1
        if Lj >= n:
            break
        w = W[j - 1, Lj:]
        out.append({'j': j, 'tau': 2.0 ** j, 'Lj': Lj, 'M': len(w),
                    'nu2': float(np.mean(w ** 2))})
    return out

def ci_from_w(w):
    """Asymptotic-normal and chi-square CIs from a vector of coefficients."""
    M = len(w)
    nu2 = float(np.mean(w ** 2))
    Z = w ** 2 - nu2
    F = np.fft.rfft(Z, 2 * M)
    ac = np.fft.irfft(F * np.conj(F))[:M] / M
    tau = np.arange(M)
    wts = 1.0 - tau / M
    sig2 = float(ac[0] + 2.0 * np.sum(wts[1:] * ac[1:]))
    se = math.sqrt(max(sig2, 1e-300) / M)
    z = 1.959963984540054
    dof = 2.0 * nu2 ** 2 * M / sig2 if sig2 > 0 else float(M)
    dof = max(dof, 2.0)
    from scipy.stats import chi2
    lo_chi = dof * nu2 / chi2.ppf(0.975, dof)
    hi_chi = dof * nu2 / chi2.ppf(0.025, dof)
    return {'nu2': nu2, 'se': se, 'dof': float(dof),
            'lo_norm': nu2 - z * se, 'hi_norm': nu2 + z * se,
            'lo_chi': float(lo_chi), 'hi_chi': float(hi_chi)}

def wvar_ci(W, j, L):
    n = W.shape[1]
    Lj = (2 ** j - 1) * (L - 1) + 1
    return ci_from_w(W[j - 1, Lj:])

def circ_block_bootstrap_wvar(x, h, g, J, B=1000, bmax=512, jmax=None):
    """Circular block bootstrap: percentile CIs for the wavelet variance.
    Valid for levels j <= jmax where bmax covers the filter bandwidth L_j."""
    n = len(x)
    jmax = jmax or J
    nu_boot = {j: [] for j in range(1, jmax + 1)}
    b = bmax
    nb = int(math.ceil(n / b))
    for _ in range(B):
        starts = rng.integers(0, n, nb)
        xb = np.concatenate([x[(s + np.arange(b)) % n] for s in starts])[:n]
        Wb, _ = modwt(xb, h, g, jmax)
        v = wvar(Wb, len(h), jmax)
        for q in v:
            nu_boot[q['j']].append(q['nu2'])
    out = {}
    for j in nu_boot:
        a = np.array(nu_boot[j])
        out[j] = (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return out

# ------------------------------------------------------- ICSS change points
def icss_scan(d2):
    """Inclan-Tiao D(s) scan on a series of squares. Returns (k*, IT stat)."""
    n = len(d2)
    cs = np.cumsum(d2)
    tot = cs[-1]
    s = np.arange(1, n)          # candidate splits k=1..n-1
    D = cs[:-1] / tot - s / n
    k = s[np.argmax(np.abs(D))]
    return int(k), float(np.sqrt(n) * np.max(np.abs(D)))

def icss_detect(x, B=2000, alpha=0.05, min_seg=64):
    """Recursive ICSS with circular-shift bootstrap calibration.
    Returns list of change-point indices (0-based, index = first day of
    the new regime) with p-values."""
    cps = []
    def recur(lo, hi):
        n = hi - lo
        if n < 2 * min_seg:
            return
        k, stat = icss_scan(x[lo:hi] ** 2)
        # bootstrap null via circular shifts
        seg = x[lo:hi]
        d2s = seg ** 2
        cnt = 0
        for _ in range(B):
            sh = rng.integers(0, n)
            r = np.roll(d2s, sh)
            _, sb = icss_scan(r)
            if sb >= stat:
                cnt += 1
        p = (cnt + 1) / (B + 1)
        if p < alpha:
            m = lo + k
            cps.append({'t': m, 'p': p, 'stat': stat,
                        'v1': float(np.mean(seg[:k] ** 2)),
                        'v2': float(np.mean(seg[k:] ** 2))})
            recur(lo, m)
            recur(m, hi)
    recur(0, len(x))
    cps.sort(key=lambda q: q['t'])
    return cps

# ------------------------------------------------------------ trends
def theil_sen(y):
    y = np.asarray(y, float)
    n = len(y)
    i, j = np.triu_indices(n, k=1)
    slopes = (y[j] - y[i]) / (j - i)
    sl = float(np.median(slopes))
    return sl, float(np.median(y) - sl * (n - 1) / 2.0)

def mann_kendall(y):
    n = len(y)
    s = 0.0
    for i in range(n - 1):
        s += np.sum(np.sign(y[i + 1:] - y[i]))
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = (s - np.sign(s)) / math.sqrt(var) if s != 0 else 0.0
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(z)))
    return float(z), float(p)

def mann_kendall_hr(y):
    """Mann-Kendall with the Hamed & Rao (1998) variance correction for
    serial dependence. Returns (z, p_raw, p_corr, n_eff)."""
    from scipy.stats import norm, rankdata
    y = np.asarray(y, float)
    n = len(y)
    s = 0.0
    for i in range(n - 1):
        s += np.sum(np.sign(y[i + 1:] - y[i]))
    _, cnt = np.unique(y, return_counts=True)
    cnt = cnt[cnt > 1]
    tie = np.sum(cnt * (cnt - 1) * (2 * cnt + 5)) if len(cnt) else 0.0
    var = (n * (n - 1) * (2 * n + 5) - tie) / 18.0
    z = (s - np.sign(s)) / math.sqrt(var) if s != 0 else 0.0
    p_raw = 2 * (1 - norm.cdf(abs(z)))
    sl, ic = theil_sen(y)
    t = np.arange(n)
    rk = rankdata(y - (sl * t + ic))
    rho = [float(np.corrcoef(rk[:-k], rk[k:])[0, 1]) for k in range(1, n - 1)]
    keep = [r for r in rho if abs(r) > 1.96 / math.sqrt(n)]
    if keep:
        rho = np.array(rho)
        ks = np.arange(1, n - 1)
        mask = np.abs(rho) > 1.96 / math.sqrt(n)
        ratio = 1.0 + (2.0 / (n * (n - 1) * (n - 2))) * np.sum(
            (n - ks[mask]) * (n - ks[mask] - 1) * (n - ks[mask] - 2)
            * np.array(rho)[mask])
        ratio = max(ratio, 1.0)
    else:
        ratio = 1.0
    n_eff = n / ratio
    zc = (s - np.sign(s)) / math.sqrt(var * ratio) if s != 0 else 0.0
    p_corr = 2 * (1 - norm.cdf(abs(zc)))
    return float(z), float(p_raw), float(p_corr), float(n_eff)

# ------------------------------------------------------------ seasonal
SEASONS = {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8], 'SON': [9, 10, 11]}

def seasonal_wvar(W, dates, j, L, season):
    Lj = (2 ** j - 1) * (L - 1) + 1
    mon = np.array([d.month for d in dates])
    msk = np.zeros(len(dates), bool)
    for m in SEASONS[season]:
        msk |= (mon == m)
    msk[:Lj] = False
    w = W[j - 1][msk]
    return float(np.mean(w ** 2)), int(msk.sum())
