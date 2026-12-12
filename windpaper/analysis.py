"""Full analysis driver: produces results.json and all figures."""
import json, math, datetime as dt
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from wavelets import (load_awnd, modwt_filters, modwt, modwt_mra, wvar, wvar_ci,
                      mann_kendall_hr,
                      ci_from_w, circ_block_bootstrap_wvar, icss_detect,
                      theil_sen, mann_kendall, seasonal_wvar, rng)

DATA = '/workspace/papers/windpaper/data'
OUT = '/workspace/papers/windpaper'
J = 10
BANDS = {1: '2–4 d', 2: '4–8 d', 3: '8–16 d', 4: '16–32 d', 5: '32–64 d',
         6: '64–128 d', 7: '128–256 d', 8: '256–512 d', 9: '0.7–1.4 yr',
         10: '1.4–2.8 yr'}

plt.rcParams.update({'font.size': 10, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'axes.linewidth': 0.7})


def run_station(path, label):
    dates, x = load_awnd(path)
    n = len(x)
    h, g = modwt_filters('sym4')
    W, V = modwt(x, h, g, J)
    var_total = float(np.var(x, ddof=1))
    res = {'label': label, 'n': n, 'mean': float(x.mean()),
           'sd': float(x.std(ddof=1)), 'var': var_total,
           'min': float(x.min()), 'max': float(x.max())}
    # wavelet variance + CIs
    wv = []
    for q in wvar(W, len(h), J):
        j = q['j']
        ci = wvar_ci(W, j, len(h))
        wv.append({**q, **ci})
    res['wvar'] = wv
    # bootstrap CIs + shares (block bootstrap only where block length 512 d
    # covers the level-j filter bandwidth, i.e. j <= 6 / tau <= 64 d)
    boot = circ_block_bootstrap_wvar(x, h, g, J, B=1000, bmax=512, jmax=6)
    nu = np.array([q['nu2'] for q in wv])
    for k, q in enumerate(wv):
        j = q['j']
        q['ci_boot'] = boot.get(j)
        q['share'] = 100.0 * q['nu2'] / var_total
    # bootstrap shares (joint resampling)
    res['icss_raw'] = icss_detect(x, B=1000, alpha=0.05, min_seg=256)
    # ICSS on selected details
    det = {}
    for j in (3, 5, 6, 8, 9):
        Lj = (2 ** j - 1) * (len(h) - 1) + 1
        det[j] = icss_detect(W[j - 1, Lj:], B=1000, alpha=0.05,
                             min_seg=min(4 * 2 ** j, 1024))
    res['icss_details'] = det
    # seasonal wavelet variance
    seas = {}
    for season in ('DJF', 'MAM', 'JJA', 'SON'):
        seas[season] = {}
        for j in range(1, 9):
            nu2, cnt = seasonal_wvar(W, dates, j, len(h), season)
            Lj = (2 ** j - 1) * (len(h) - 1) + 1
            mon = np.array([d.month for d in dates])
            msk = np.zeros(n, bool)
            for m in {'DJF': [12, 1, 2], 'MAM': [3, 4, 5], 'JJA': [6, 7, 8],
                      'SON': [9, 10, 11]}[season]:
                msk |= (mon == m)
            msk[:Lj] = False
            ci = ci_from_w(W[j - 1][msk])
            seas[season][j] = {'nu2': nu2, 'ci': (ci['lo_norm'], ci['hi_norm'])}
    res['seasonal'] = seas
    # annual statistics + trends
    yrs = np.array([d.year for d in dates])
    years = np.arange(1984, 2025)
    a_mean = np.array([x[yrs == y].mean() for y in years])
    syn = np.zeros(len(years))
    for j in (2, 3, 4):
        Lj = (2 ** j - 1) * (len(h) - 1) + 1
        d2 = W[j - 1] ** 2
        for k, y in enumerate(years):
            m = (yrs == y) & (np.arange(n) >= Lj)
            syn[k] += d2[m].mean()
    sl1, ic1 = theil_sen(a_mean)
    z1, p1 = mann_kendall(a_mean)
    z1c, p1r, p1c, n1e = mann_kendall_hr(a_mean)
    sl2, ic2 = theil_sen(syn)
    z2, p2 = mann_kendall(syn)
    z2c, p2r, p2c, n2e = mann_kendall_hr(syn)
    r1_annual = float(np.corrcoef(a_mean[:-1], a_mean[1:])[0, 1])
    r1_syn = float(np.corrcoef(syn[:-1], syn[1:])[0, 1])
    # moving-block bootstrap (null/residual scheme) CIs for the TS slopes
    def ts_boot(y, b=5, B=2000):
        n = len(y); nb = int(math.ceil(n / b))
        tt = np.arange(n)
        sl, ic = theil_sen(y)
        resid = y - (sl * tt + ic)
        slopes = []
        for _ in range(B):
            starts = rng.integers(0, n, nb)
            rb = np.concatenate([resid[(s + np.arange(b)) % n]
                                 for s in starts])[:n]
            slopes.append(theil_sen(rb)[0])
        q = np.percentile(slopes, [2.5, 97.5])
        return float(sl - q[1]), float(sl - q[0])
    res['annual'] = {'years': years.tolist(), 'mean': a_mean.tolist(),
                     'syn': syn.tolist(),
                     'mean_ts': (sl1, ic1), 'mean_mk': (z1, p1),
                     'mean_mk_hr': (z1c, p1c, n1e),
                     'syn_ts': (sl2, ic2), 'syn_mk': (z2, p2),
                     'syn_mk_hr': (z2c, p2c, n2e),
                     'r1_mean': r1_annual, 'r1_syn': r1_syn,
                     'mean_ts_boot': ts_boot(a_mean), 'syn_ts_boot': ts_boot(syn)}
    # monthly climatology
    mon = np.array([d.month for d in dates])
    clim = {}
    for m in range(1, 13):
        vals = x[mon == m]
        bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(2000)]
        clim[m] = {'mean': float(vals.mean()),
                   'ci': (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))}
    res['clim'] = clim
    res['_W'] = None
    return res, dates, x, W, (h, g)


def fit_slope(res):
    """Adaptive subrange slope: log2 nu_j^2 vs j over the synoptic subrange."""
    wv = res['wvar']
    js = np.array([q['j'] for q in wv if 2 <= q['j'] <= 6], float)
    ys = np.array([q['nu2'] for q in wv if 2 <= q['j'] <= 6])
    A = np.vstack([js, np.ones_like(js)]).T
    coef, res_, *_ = np.linalg.lstsq(A, np.log2(ys), rcond=None)
    # bootstrap CI via the chi-square dof structure
    dofs = np.array([q['dof'] for q in wv if 2 <= q['j'] <= 6])
    slopes = []
    for _ in range(2000):
        pert = ys * np.array([d + rng.standard_normal() * math.sqrt(2 * d)
                              for d in dofs]) / dofs
        c, *_ = np.linalg.lstsq(A, np.log2(np.maximum(pert, 1e-12)), rcond=None)
        slopes.append(c[0])
    return float(coef[0]), (float(np.percentile(slopes, 2.5)),
                            float(np.percentile(slopes, 97.5)))


def fig_overview(res, dates, x):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6))
    ax = axes[0]
    ax.plot(dates, x, lw=0.25, color='0.55', label='daily AWND')
    yrs = [d for d in dates if d.month == 1 and d.day == 1 and d.year > 1984]
    ay = res['annual']['years']; am = res['annual']['mean']
    ax.plot([dt.date(int(y), 7, 1) for y in ay], am, 'o-', ms=3, lw=1.4,
            color='C0', label='annual mean')
    ax.set_ylabel(r'wind speed (m s$^{-1}$)')
    ax.legend(frameon=False, fontsize=8, loc='upper right', ncol=2)
    ax.set_title('(a) Daily mean wind speed, Buffalo NY (GHCND-USW00014733), 1984–2024',
                 fontsize=9.5)
    ax = axes[1]
    mm = [res['clim'][m]['mean'] for m in range(1, 13)]
    lo = [res['clim'][m]['ci'][0] for m in range(1, 13)]
    hi = [res['clim'][m]['ci'][1] for m in range(1, 13)]
    ax.errorbar(range(1, 13), mm, yerr=[np.array(mm) - lo, np.array(hi) - mm],
                fmt='o-', ms=4, lw=1.2, capsize=2.5, color='C1')
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax.set_ylabel(r'm s$^{-1}$')
    ax.set_title('(b) Monthly climatology with 95% bootstrap CIs', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig1_overview.pdf')
    plt.close(fig)


def fig_mra(dates, x, W, filt):
    h, g = filt
    D, S = modwt_mra(x, h, g, J)
    rows = [('raw', x), ('s10', S)] + [('d%d' % j, D[j - 1]) for j in range(J, 0, -1)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.2, 7.4), sharex=True)
    t = np.array(dates)
    for ax, (lab, y) in zip(axes, rows):
        ax.plot(t, y, lw=0.3, color='C0' if lab.startswith('d') else 'C3')
        ax.set_ylabel(lab, fontsize=8, rotation=0, ha='right', va='center')
        ax.set_yticks([])
        if lab.startswith('d'):
            ax.axhline(0, color='0.8', lw=0.4)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig2_mra.pdf')
    plt.close(fig)


def fig_wvar(res):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    wv = res['wvar']
    tau = [q['tau'] for q in wv]
    nu = [q['nu2'] for q in wv]
    lo = [q['lo_chi'] for q in wv]
    hi = [q['hi_chi'] for q in wv]
    ax.fill_between(tau, lo, hi, alpha=0.25, color='C0',
                    label=r'95\% CI ($\chi^2$)')
    tq = [(q['tau'], q['nu2'], q['ci_boot']) for q in wv if q['ci_boot']]
    ax.errorbar([t for t, _, _ in tq], [n for _, n, _ in tq],
                yerr=[np.array([n for _, n, _ in tq])
                      - np.array([c[0] for _, _, c in tq]),
                      np.array([c[1] for _, _, c in tq])
                      - np.array([n for _, n, _ in tq])],
                fmt='o', ms=4.5, lw=1.1, capsize=2.5, color='C0',
                label=r'95\% CI (block bootstrap, $\tau_j\leq 64$ d)')
    slope, (slo, shi) = fit_slope(res)
    tt = np.array([2.0, 64.0])
    ax.plot(tt, nu[1] * (tt / 2.0) ** slope, 'k--', lw=0.9,
            label=r'fitted slope $%.2f$ $[%.2f,\ %.2f]$' % (slope, slo, shi))
    ax.plot(tt, nu[1] * (tt / 2.0) ** (2 / 3), ':', color='C2', lw=1.0,
            label=r'reference $\tau^{2/3}$ ($-5/3$ law)')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'scale $\tau_j$ (days)')
    ax.set_ylabel(r'wavelet variance $\hat{\nu}_j^2$ (m$^2$ s$^{-2}$)')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25, lw=0.4, which='both')
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig3_wvar.pdf')
    plt.close(fig)


def fig_changes(res, dates, x, W):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
    t = np.array(dates)
    panels = [(8, '256–512 d'), (6, '64–128 d'), (3, '8–16 d')]
    for ax, (j, lab) in zip(axes, panels):
        Lj = (2 ** j - 1) * 7 + 1
        w2 = W[j - 1] ** 2
        win = 4 * 2 ** j
        e = np.arange(Lj, len(x) - win, win // 2)
        r = np.array([w2[i:i + win].mean() for i in e])
        tt = t[e + win // 2]
        ax.plot(tt, r / r.mean(), lw=1.1, color='C0')
        for cp in res['icss_details'][j]:
            d0 = dates[cp['t']]
            ax.axvline(d0, color='C3', lw=1.0, ls='--')
            ax.annotate(d0.isoformat()[:7], (d0, ax.get_ylim()[1] * 0.86),
                        rotation=90, fontsize=6.5, ha='right', color='C3')
        ax.set_ylabel(r'$\hat{\nu}_{%d}^2/\bar{\nu}$' % j, fontsize=8)
        ax.text(0.01, 0.86, 'band %s' % lab, transform=ax.transAxes, fontsize=8)
        ax.grid(alpha=0.25, lw=0.4)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[0].set_title('Windowed band variance and ICSS change points '
                      '(red dashed), Buffalo NY', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig4_changes.pdf')
    plt.close(fig)


def fig_seasonal(res):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bands = [2, 3, 4, 5, 6, 7]
    seas = ['DJF', 'MAM', 'JJA', 'SON']
    w = 0.2
    cols = {'DJF': 'C0', 'MAM': 'C2', 'JJA': 'C3', 'SON': 'C1'}
    for s, season in enumerate(seas):
        xs = [b + (s - 1.5) * w for b in bands]
        ys = [res['seasonal'][season][b]['nu2'] for b in bands]
        lo = [res['seasonal'][season][b]['nu2'] - res['seasonal'][season][b]['ci'][0]
              for b in bands]
        hi = [res['seasonal'][season][b]['ci'][1] - res['seasonal'][season][b]['nu2']
              for b in bands]
        ax.bar(xs, ys, width=w * 0.9, color=cols[season], alpha=0.85,
               label=season, yerr=[lo, hi], error_kw=dict(capsize=1.5, lw=0.7))
    ax.set_yscale('log')
    ax.set_xticks(bands)
    ax.set_xticklabels([BANDS[b] for b in bands], fontsize=8)
    ax.set_xlabel('band')
    ax.set_ylabel(r'wavelet variance (m$^2$ s$^{-2}$)')
    ax.legend(frameon=False, fontsize=8, ncol=4)
    ax.grid(alpha=0.25, lw=0.4, axis='y')
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig5_seasonal.pdf')
    plt.close(fig)


def fmt_p(p):
    return ('$p<10^{-4}$' if p < 1e-4 else '$p=%.3f$' % p)


def fig_trend(res):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True)
    yrs = res['annual']['years']
    ax = axes[0]
    ax.plot(yrs, res['annual']['mean'], 'o-', ms=3.5, lw=1.1, color='C0')
    sl, ic = res['annual']['mean_ts']
    xx = np.array([yrs[0], yrs[-1]])
    ax.plot(xx, ic + sl * (xx - yrs[0]), 'k--', lw=1)
    b = res['annual']['mean_ts_boot']
    ax.text(0.02, 0.05, 'Theil–Sen: %.3f m s$^{-1}$ yr$^{-1}$ '
            r'[95\%% CI: %.3f, %.3f], MK %s'
            % (sl, b[0], b[1], fmt_p(res['annual']['mean_mk'][1])),
            transform=ax.transAxes, fontsize=8)
    ax.set_ylabel(r'm s$^{-1}$')
    ax.set_title('(a) Annual mean daily wind speed', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.4)
    ax = axes[1]
    ax.plot(yrs, res['annual']['syn'], 'o-', ms=3.5, lw=1.1, color='C2')
    sl, ic = res['annual']['syn_ts']
    ax.plot(xx, ic + sl * (xx - yrs[0]), 'k--', lw=1)
    b = res['annual']['syn_ts_boot']
    ax.text(0.02, 0.05, 'Theil–Sen: %.4f m$^2$ s$^{-2}$ yr$^{-1}$ '
            r'[95\%% CI: %.4f, %.4f], MK %s'
            % (sl, b[0], b[1], fmt_p(res['annual']['syn_mk'][1])),
            transform=ax.transAxes, fontsize=8)
    ax.set_ylabel(r'm$^2$ s$^{-2}$')
    ax.set_title('(b) Annual synoptic-band variance (4–32 d)', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_xticks(yrs[::5])
    fig.tight_layout()
    fig.savefig(f'{OUT}/figs/fig6_trend.pdf')
    plt.close(fig)


if __name__ == '__main__':
    res, dates, x, W, filt = run_station(f'{DATA}/awnd_raw.csv', 'Buffalo NY')
    # filter sensitivity + replication station
    sens = {}
    for wl, nm in (('sym4', 'LA(8)'), ('db2', 'D(4)'), ('haar', 'Haar')):
        h2, g2 = modwt_filters(wl)
        W2, _ = modwt(x, h2, g2, J)
        v = wvar(W2, len(h2), J)
        tot = float(np.var(x, ddof=1))
        sens[nm] = {q['j']: {'share': 100 * q['nu2'] / tot, 'nu2': q['nu2']}
                    for q in v}
    res['sensitivity'] = sens
    res2, dates2, x2, W2, _ = run_station(f'{DATA}/awnd_USW00014739.csv',
                                          'Boston MA')
    res['replication'] = {'label': res2['label'], 'n': res2['n'],
                          'mean': res2['mean'], 'sd': res2['sd'],
                          'wvar_shares': {BANDS[q['j']]: q['share']
                                          for q in res2['wvar']},
                          'icss_j8': res2['icss_details'].get(8, []),
                          'icss_j9': res2['icss_details'].get(9, [])}
    res['slope'] = fit_slope(res)
    for k in list(res.keys()):
        if k.startswith('_'):
            del res[k]
    json.dump(res, open(f'{OUT}/results.json', 'w'), indent=1, default=str)
    # figures
    fig_overview(res, dates, x)
    fig_mra(dates, x, W, filt)
    fig_wvar(res)
    fig_changes(res, dates, x, W)
    fig_seasonal(res)
    fig_trend(res)
    print('done')
