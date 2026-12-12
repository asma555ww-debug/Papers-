"""Figures for Paper 9, from results9.json only. Output: figs/*.pdf."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = json.load(open('/workspace/papers/paper9/results9.json'))
FIG = '/workspace/papers/paper9/figs'

RULES = [('disc', 'discrepancy', 'o', 'C0'),
         ('lep', 'Lepskii', 's', 'C1'),
         ('gcv', 'GCV', '^', 'C2'),
         ('lc', 'L-curve', 'D', 'C3')]
REP = 2  # delta_rel = 0.01
Q0 = np.ones(16)  # Test A prior


def style():
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'mathtext.fontset': 'cm'})


def fig_error_curves():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, key, xlab in ((axes[0], 'A', r'Test A: $\|q_\alpha^\delta-q^\dagger\|_{L^2}$'),
                          (axes[1], 'B', r'Test B: $\|u_\alpha^\delta-u^\dagger\|_{\ell^2}$')):
        R = D[key]
        alphas = np.array(R['alphas'])
        recs = R['deltas']
        for rec in recs:
            ax.loglog(alphas, rec['errs'], '-', color='0.78', lw=0.8, zorder=1)
        rec = recs[REP]
        io = rec['i_oracle']
        ax.loglog(alphas, rec['errs'], 'k-', lw=1.8, zorder=3,
                  label=r'error at $\delta_{\rm rel}=10^{-2}$')
        ax.loglog([alphas[io]], [rec['errs'][io]], '*', color='k', ms=13,
                  zorder=5, label='oracle')
        for rk, rname, mk, col in RULES:
            i = rec['i_' + rk]
            if i is None:
                continue
            ax.loglog([alphas[i]], [rec['errs'][i]], mk, color=col, ms=7.5,
                      zorder=4, label=rname)
        ax.set_xlabel(r'$\alpha$')
        ax.set_ylabel(xlab)
        ax.grid(True, which='both', alpha=0.25, lw=0.4)
        ax.legend(fontsize=8, frameon=False, loc='upper right' if key == 'A'
                  else 'upper left')
    axes[0].set_title('(a) heat conductivity', fontsize=10)
    axes[1].set_title('(b) Hammerstein equation', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG + '/fig_error_curves.pdf')
    plt.close(fig)


def fig_recon():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    R = D['A']
    x = np.array(R['x'])
    qstar = np.array(R['qstar'])
    rec = R['deltas'][REP]
    qs = np.array(R['recons'][str(rec['delta_rel'])])
    dr = rec['delta_rel']
    ax = axes[0]
    ax.plot(x, qstar, 'k-', lw=1.8, label=r'$q^\dagger$')
    for rk, rname, _, col in RULES:
        i = rec['i_' + rk]
        if i is None:
            continue
        ax.plot(x, qs[i], '--', color=col, lw=1.4,
                label=r'$q_{\alpha}^{\delta}$, %s' % rname)
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$q(x)$')
    ax.set_title(r'(a) Test A, $\delta_{\rm rel}=%.1f$%%' % (100 * dr), fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25, lw=0.4)
    R = D['B']
    x = np.array(R['x'])
    ustar = np.array(R['ustar'])
    rec = R['deltas'][REP]
    us = np.array(R['recons'][str(rec['delta_rel'])])
    dr = rec['delta_rel']
    ax = axes[1]
    ax.plot(x, ustar, 'k-', lw=1.8, label=r'$u^\dagger$')
    for rk, rname, _, col in RULES:
        i = rec['i_' + rk]
        if i is None:
            continue
        ax.plot(x, us[i], '--', color=col, lw=1.4,
                label=r'$u_{\alpha}^{\delta}$, %s' % rname)
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$u(t)$')
    ax.set_title(r'(b) Test B, $\delta_{\rm rel}=%.1f$%%' % (100 * dr), fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='upper right')
    ax.grid(True, alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(FIG + '/fig_recon.pdf')
    plt.close(fig)


def fig_error_vs_delta():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, key in ((axes[0], 'A'), (axes[1], 'B')):
        R = D[key]
        dr = [r['delta_rel'] for r in R['deltas']]
        for rk, rname, mk, col in RULES:
            e = [r['e_' + rk] for r in R['deltas']]
            ax.loglog(dr, e, mk + '-', color=col, ms=6, label=rname)
        eo = [r['e_oracle'] for r in R['deltas']]
        ax.loglog(dr, eo, '*-', color='k', ms=10, label='oracle')
        ax.set_xlabel(r'$\delta_{\rm rel}$')
        ax.set_ylabel(r'reconstruction error')
        ax.grid(True, which='both', alpha=0.25, lw=0.4)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_title('(a) heat conductivity', fontsize=10)
    axes[1].set_title('(b) Hammerstein equation', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG + '/fig_error_vs_delta.pdf')
    plt.close(fig)


def fig_lcurve():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    R = D['A']
    alphas = np.array(R['alphas'])
    recs = R['deltas']
    for ax, idx, ttl in ((axes[0], 1, r'(a) $\delta_{\rm rel}=0.5\%$: clear corner'),
                         (axes[1], 3, r'(b) $\delta_{\rm rel}=2\%$: corner smeared out')):
        rec = recs[idx]
        lx = np.log(np.maximum(rec['resids'], 1e-300))
        qs = np.array(R['recons'][str(rec['delta_rel'])])
        ly = np.log(np.maximum(np.linalg.norm(qs - Q0, axis=1), 1e-300))
        ax.plot(lx, ly, 'o-', color='C3', ms=4.5, lw=1.2)
        i = rec['i_lc']
        ax.plot(lx[i], ly[i], 'D', color='k', ms=8, label='selected corner')
        for a, xi, yi in zip(alphas, lx, ly):
            ax.annotate(r'$10^{%+.0f}$' % np.log10(a), (xi, yi),
                        textcoords='offset points', xytext=(4, -11), fontsize=6.5)
        ax.set_xlabel(r'$\log\|F(q_\alpha^\delta)-g^\delta\|$')
        ax.set_ylabel(r'$\log\|q_\alpha^\delta-q_0\|$')
        ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.grid(True, alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig(FIG + '/fig_lcurve.pdf')
    plt.close(fig)


if __name__ == '__main__':
    fig_error_curves()
    fig_recon()
    fig_error_vs_delta()
    fig_lcurve()
    print('figures written to', FIG)
