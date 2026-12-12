"""Numerical experiments for the adaptive wavelet-type solver paper."""
import json, math, os, sys, time
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
sys.path.insert(0, '/workspace/papers/paper8')
from femfrac import (QuadMesh, graded_mesh, solve_time, energy_and_l2_error,
                     estimator, quad_points_cell)

LAM = 2 * math.pi ** 2
T1 = 1.0
RES = {}
try:
    RES = json.load(open('/workspace/papers/paper8/results.json'))
except Exception:
    pass


def ml_values(alpha, ts):
    f = lambda s: s ** (alpha - 1) / (s ** alpha + LAM)
    out = []
    for t in ts:
        out.append(1.0 if t <= 0 else float(mp.invertlaplace(f, float(t), method='talbot')))
    return np.array(out)


def make_exact(alpha, ml):
    ue = lambda x, y: ml * np.sin(math.pi * x) * np.sin(math.pi * y)
    def due(x, y):
        return (ml * math.pi * np.cos(math.pi * x) * np.sin(math.pi * y),
                ml * math.pi * np.sin(math.pi * x) * np.cos(math.pi * y))
    return ue, due


U0FUNC = lambda x, y: np.sin(math.pi * x) * np.sin(math.pi * y)


def dorfler(eta_c, theta):
    tot = float((eta_c ** 2).sum())
    if tot <= 0:
        return np.arange(len(eta_c))
    idx = np.argsort(eta_c)[::-1]
    s, m = 0.0, 0
    for k in idx:
        s += eta_c[k] ** 2
        m += 1
        if s >= theta * tot:
            break
    return idx[:m]


# ---------------------------------------------------------------- sanity
def sanity():
    mesh = QuadMesh(4)
    assemb = mesh.assemble()
    pts = np.array(list(mesh.nodes.keys()))
    u = np.zeros(assemb['nfree'])
    for nid, g in mesh.dof_of.items():
        x, y = pts[nid]
        u[g] = math.sin(math.pi * x) * math.sin(math.pi * y)
    Bu = assemb['B'] @ u
    Mu = assemb['M'] @ u
    msk = Mu > 1e-8
    ratio = (Bu[msk] / Mu[msk])
    print('sanity eigen ratio mean %.6f (expect ~%.4f)' % (ratio.mean(), 2 * math.pi ** 2))
    ml = ml_values(0.5, [0.01])[0]
    ref = math.exp(LAM ** 2 * 0.01) * math.erfc(LAM * math.sqrt(0.01))
    print('ML check alpha=0.5: talbot %.10e vs erfc-form %.10e' % (ml, ref))
    return abs(ml - ref) / ref


# ---------------------------------------------------------------- test 1
def stage_time():
    """Temporal convergence on graded vs uniform meshes, spatial mesh fixed."""
    out = {}
    mesh = QuadMesh(6)
    assemb = mesh.assemble()
    for alpha in (0.5, 0.75, 0.9):
        r = (2 - alpha) / alpha
        rec = {'alpha': alpha, 'r': r, 'graded': [], 'uniform': []}
        for kind in ('graded', 'uniform'):
            rr = r if kind == 'graded' else 1.0
            t0 = time.time()
            tg = graded_mesh(T1, 1600, rr)
            refs = solve_time(mesh, assemb, tg, alpha, U0FUNC)[-1]
            print('  alpha=%.2f %s reference N=1600 (%.1fs)' % (alpha, kind, time.time() - t0))
            for N in (100, 200, 400, 800):
                t0 = time.time()
                tg = graded_mesh(T1, N, rr)
                U = solve_time(mesh, assemb, tg, alpha, U0FUNC)
                e = float(np.sqrt(np.sum(assemb['M'] @ (U[-1] - refs) * (U[-1] - refs))))
                rec[kind].append({'N': N, 'err': e})
                print('  alpha=%.2f %s N=%4d err=%.4e  (%.1fs)' % (alpha, kind, N, e, time.time() - t0))
        out['a%.2f' % alpha] = rec
    return out


def stage_space():
    """Spatial convergence + estimator efficiency, alpha=0.75, N=400."""
    alpha, N = 0.75, 400
    tg = graded_mesh(T1, N, (2 - alpha) / alpha)
    mref = QuadMesh(7)
    aref = mref.assemble()
    Uref = solve_time(mref, aref, tg, alpha, U0FUNC)[-1]
    # nodal grid of reference for interpolation (uniform level 7)
    G = 1 << 7
    nodref = np.zeros((G + 1, G + 1))
    valsref = mref.node_values(Uref, aref)
    for (x, y), nid in mref.nodes.items():
        nodref[int(round(x * G)), int(round(y * G))] = valsref[nid]
    def ref_at(x, y):
        fx = np.clip(x * G, 0, G - 1e-12); fy = np.clip(y * G, 0, G - 1e-12)
        i = fx.astype(int); j = fy.astype(int)
        tx = fx - i; ty = fy - j
        return ((1 - tx) * (1 - ty) * nodref[i, j] + tx * (1 - ty) * nodref[i + 1, j]
                + tx * ty * nodref[i + 1, j + 1] + (1 - tx) * ty * nodref[i, j + 1])
    out = []
    for J in (3, 4, 5, 6):
        mesh = QuadMesh(J)
        assemb = mesh.assemble()
        U = solve_time(mesh, assemb, tg, alpha, U0FUNC)[-1]
        ue, due = make_exact(alpha, ml_values(alpha, [T1])[0])
        eH1, eL2 = energy_and_l2_error(mesh, assemb, U, ue, due)
        eL2ref = l2_error_against(mesh, assemb, U, ref_at)
        eta, eta_c, _ = estimator(mesh, assemb, U)
        out.append({'J': J, 'cells': len(mesh.cells), 'dofs': assemb['nfree'],
                    'eH1': eH1, 'eL2': eL2, 'eL2_vs_ref': eL2ref, 'eta': eta,
                    'index_H1': eta / eH1})
        print('  space J=%d cells=%5d eH1=%.3e eL2=%.3e eta=%.3e I=%.2f'
              % (J, len(mesh.cells), eH1, eL2, eta, eta / eH1))
    return out


def l2_error_against(mesh, assemb, U, uref):
    vals = mesh.node_values(U, assemb)
    e2 = 0.0
    for (l, i, j), geo in assemb['cellgeo'].items():
        xs, ys, w = quad_points_cell(geo)
        x0, y0, h, ids = geo
        xi = (xs[:, None] - x0) / h; eta = (ys[None, :] - y0) / h
        v = [vals[q] for q in ids]
        uh = (v[0] * (1 - xi) * (1 - eta) + v[1] * xi * (1 - eta)
              + v[2] * xi * eta + v[3] * (1 - xi) * eta)
        e2 += np.sum(w * (uref(xs[:, None], ys[None, :]) - uh) ** 2)
    return math.sqrt(e2)


def stage_adaptive1():
    alpha, N, theta = 0.75, 200, 0.4
    tg = graded_mesh(T1, N, (2 - alpha) / alpha)
    ue, due = make_exact(alpha, ml_values(alpha, [T1])[0])
    mesh = QuadMesh(2)
    out = []
    for sweep in range(10):
        assemb = mesh.assemble()
        U = solve_time(mesh, assemb, tg, alpha, U0FUNC)[-1]
        eH1, eL2 = energy_and_l2_error(mesh, assemb, U, ue, due)
        eta, eta_c, _ = estimator(mesh, assemb, U)
        out.append({'sweep': sweep, 'cells': len(mesh.cells), 'dofs': assemb['nfree'],
                    'eH1': eH1, 'eL2': eL2, 'eta': eta, 'index_H1': eta / eH1,
                    'maxlevel': max(k[0] for k in mesh.cells)})
        print('  adaptive1 sweep=%d cells=%5d eH1=%.3e eta=%.3e I=%.2f'
              % (sweep, len(mesh.cells), eH1, eta, eta / eH1))
        if max(k[0] for k in mesh.cells) >= 8:
            break
        mesh.mark_refine([assemb['keys'][k] for k in dorfler(eta_c, theta)])
    return out


# ---------------------------------------------------------------- test 2
SIG2 = 0.004
U02 = lambda x, y: np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * SIG2))


def stage_test2():
    alpha, N, theta, T = 0.5, 400, 0.4, 0.1
    r = (2 - alpha) / alpha
    tg = graded_mesh(T, N, r)
    res = {'alpha': alpha, 'N': N, 'T': T, 'uniform': [], 'adaptive': []}
    t0 = time.time()
    reffile = '/workspace/papers/paper8/ref_test2.npy'
    if os.path.exists(reffile):
        nodref = np.load(reffile)
        G = nodref.shape[0] - 1
        print('  reference loaded from file (G=%d)' % G)
    else:
        mref = QuadMesh(8)
        aref = mref.assemble()
        Uref = solve_time(mref, aref, tg, alpha, U02)[-1]
        G = 1 << 8
        nodref = np.zeros((G + 1, G + 1))
        valsref = mref.node_values(Uref, aref)
        for (x, y), nid in mref.nodes.items():
            nodref[int(round(x * G)), int(round(y * G))] = valsref[nid]
        np.save(reffile, nodref)
        print('  reference done (%.0fs), cells=%d' % (time.time() - t0, len(mref.cells)))

    def ref_at(x, y):
        fx = np.clip(x * G, 0, G - 1e-12); fy = np.clip(y * G, 0, G - 1e-12)
        i = fx.astype(int); j = fy.astype(int)
        tx = fx - i; ty = fy - j
        return ((1 - tx) * (1 - ty) * nodref[i, j] + tx * (1 - ty) * nodref[i + 1, j]
                + tx * ty * nodref[i + 1, j + 1] + (1 - tx) * ty * nodref[i, j + 1])

    for J in (2, 3, 4, 5, 6):
        mesh = QuadMesh(J)
        assemb = mesh.assemble()
        U = solve_time(mesh, assemb, tg, alpha, U02)[-1]
        eL2 = l2_error_against(mesh, assemb, U, ref_at)
        eta, eta_c, _ = estimator(mesh, assemb, U)
        res['uniform'].append({'J': J, 'cells': len(mesh.cells), 'dofs': assemb['nfree'],
                               'eL2': eL2, 'eta': eta})
        print('  test2 uniform J=%d cells=%5d eL2=%.3e' % (J, len(mesh.cells), eL2))

    mesh = QuadMesh(2)
    for sweep in range(11):
        assemb = mesh.assemble()
        U = solve_time(mesh, assemb, tg, alpha, U02)[-1]
        eL2 = l2_error_against(mesh, assemb, U, ref_at)
        eta, eta_c, _ = estimator(mesh, assemb, U)
        res['adaptive'].append({'sweep': sweep, 'cells': len(mesh.cells),
                                'dofs': assemb['nfree'], 'eL2': eL2, 'eta': eta,
                                'maxlevel': max(k[0] for k in mesh.cells)})
        print('  test2 adaptive sweep=%d cells=%5d eL2=%.3e eta=%.3e'
              % (sweep, len(mesh.cells), eL2, eta))
        if max(k[0] for k in mesh.cells) >= 8:
            break
        mesh.mark_refine([assemb['keys'][k] for k in dorfler(eta_c, theta)])
    res['final_cells'] = sorted(mesh.cells.keys())
    return res


def stage_test2_refonly():
    """Compute and cache the depth-8 reference solution for test2."""
    import os
    alpha, N, T = 0.5, 400, 0.1
    tg = graded_mesh(T, N, (2 - alpha) / alpha)
    reffile = '/workspace/papers/paper8/ref_test2.npy'
    if os.path.exists(reffile):
        print('reference already cached')
        return
    t0 = time.time()
    mref = QuadMesh(8)
    aref = mref.assemble()
    Uref = solve_time(mref, aref, tg, alpha, U02)[-1]
    G = 1 << 8
    nodref = np.zeros((G + 1, G + 1))
    valsref = mref.node_values(Uref, aref)
    for (x, y), nid in mref.nodes.items():
        nodref[int(round(x * G)), int(round(y * G))] = valsref[nid]
    np.save(reffile, nodref)
    print('  reference done (%.0fs), cells=%d' % (time.time() - t0, len(mref.cells)))


def stage_test3():
    """Forced problem u = t^2 sin(pi x) sin(pi y): validates the f-convolution."""
    alpha = 0.75
    gam3 = math.gamma(3 - alpha)
    T = 1.0
    ue = lambda t: (lambda x, y: t * t * np.sin(math.pi * x) * np.sin(math.pi * y))
    def f(t, x, y):
        return (2 * t ** (2 - alpha) / gam3 + LAM * t * t) * np.sin(math.pi * x) * np.sin(math.pi * y)
    mesh = QuadMesh(6)
    assemb = mesh.assemble()
    out = []
    u0zero = lambda x, y: np.zeros_like(x)
    for N in (50, 100, 200, 400, 800):
        tg = graded_mesh(T, N, 1.0)
        U = solve_time(mesh, assemb, tg, alpha, u0zero,
                       fcell=lambda t, x, y: f(t, x, y))[-1]
        eL2 = math.sqrt(np.sum(assemb['M'] @ (U - (T * T) * np.sin(math.pi * np.array(
            [p[0] for p in sorted(mesh.nodes.keys())][:0]) if False else 0)) if False else 0))
        # proper L2 error vs exact
        ueT = ue(T)
        e2 = 0.0
        vals = mesh.node_values(U, assemb)
        for (l, i, j), geo in assemb['cellgeo'].items():
            xs, ys, w = quad_points_cell(geo)
            x0, y0, h, ids = geo
            xi = (xs[:, None] - x0) / h; eta = (ys[None, :] - y0) / h
            v = [vals[q] for q in ids]
            uh = (v[0] * (1 - xi) * (1 - eta) + v[1] * xi * (1 - eta)
                  + v[2] * xi * eta + v[3] * (1 - xi) * eta)
            ex = ueT(xs[:, None], ys[None, :])
            e2 += np.sum(w * (ex - uh) ** 2)
        eL2 = math.sqrt(e2)
        out.append({'N': N, 'eL2': eL2})
        print('  test3 N=%d eL2=%.4e' % (N, eL2))
    return out


# ---------------------------------------------------------------- figures
def fig_time(res):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'mathtext.fontset': 'cm'})
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    cols = {0.5: 'C0', 0.75: 'C1', 0.9: 'C2'}
    for key, rec in res.items():
        a = rec['alpha']
        Ng = [d['N'] for d in rec['graded']]; eg = [d['err'] for d in rec['graded']]
        Nu = [d['N'] for d in rec['uniform']]; eu = [d['err'] for d in rec['uniform']]
        ax.loglog(Nu, eu, 's--', color=cols[a], mfc='white',
                  label=r'$\alpha=%.2f$, uniform' % a)
        ax.loglog(Ng, eg, 'o-', color=cols[a], label=r'$\alpha=%.2f$, graded $r=%.2f$' % (a, rec['r']))
    # reference slopes
    nn = np.array([100., 1600.])
    for slope, txt, y0, dx in ((0.5, r'$N^{-0.5}$', 3e-3, 1.6), (1.5, r'$N^{-1.5}$', 3e-4, 3.5)):
        ax.loglog(nn, y0 * (nn / nn[0]) ** (-slope), 'k:', lw=0.9)
        ax.text(nn[-1] * dx / 2.2, y0 * (nn[-1] / nn[0]) ** (-slope), txt, fontsize=9)
    ax.set_xlabel(r'number of time steps $N$')
    ax.set_ylabel(r'$\|U_N - U_{1600}\|_{L^2(\Omega)}$')
    ax.legend(fontsize=7.5, ncol=2, frameon=False)
    ax.grid(True, which='both', alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig('/workspace/papers/paper8/figs/fig_time.pdf')
    plt.close(fig)


def fig_efficiency(space, adap):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'mathtext.fontset': 'cm'})
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    e = [d['eH1'] for d in space]; eta = [d['eta'] for d in space]
    ax.loglog(e, eta, 's', color='C0', label='uniform refinement')
    ax.loglog([d['eH1'] for d in adap], [d['eta'] for d in adap], 'o',
              color='C3', label='adaptive algorithm')
    lims = [min(min(e), min(d['eH1'] for d in adap)) * 0.6,
            max(max(e), max(d['eH1'] for d in adap)) * 1.6]
    ax.loglog(lims, lims, 'k:', lw=0.9)
    ax.text(lims[0] * 1.3, lims[0] * 1.6, r'$\eta = \|e\|_{H^1}$', fontsize=9)
    for d in space:
        ax.annotate('%.1f' % d['index_H1'], (d['eH1'], d['eta']),
                    textcoords='offset points', xytext=(4, -10), fontsize=7.5, color='C0')
    ax.set_xlabel(r'energy error $\|\nabla(u-U)\|_{L^2(\Omega)}$')
    ax.set_ylabel(r'estimator $\eta$')
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    ax.grid(True, which='both', alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig('/workspace/papers/paper8/figs/fig_efficiency.pdf')
    plt.close(fig)


def fig_test2(res):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'mathtext.fontset': 'cm'})
    cells = res['final_cells']
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7))
    nodref = np.load('/workspace/papers/paper8/ref_test2.npy')
    G = nodref.shape[0] - 1
    # (a) quadtree coloured by solution value
    ax = axes[0]
    patches, cols = [], []
    for (l, i, j) in cells:
        h = 2.0 ** (-l)
        val = nodref[int(round((i + 0.5) * h * G)), int(round((j + 0.5) * h * G))]
        patches.append(Rectangle((i * h, j * h), h, h))
        cols.append(val)
    pc = PatchCollection(patches, cmap='viridis', edgecolor='k', linewidth=0.15)
    pc.set_array(np.array(cols))
    ax.add_collection(pc)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    cb = fig.colorbar(pc, ax=ax, fraction=0.046)
    cb.set_label(r'$U(x,y,T)$')
    ax.set_title(r'(a) adaptive approximation at $t=T$', fontsize=10)
    ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
    # (b) level map
    ax = axes[1]
    patches, cols = [], []
    for (l, i, j) in cells:
        h = 2.0 ** (-l)
        patches.append(Rectangle((i * h, j * h), h, h))
        cols.append(l)
    pc = PatchCollection(patches, cmap='plasma', edgecolor='k', linewidth=0.15)
    pc.set_array(np.array(cols, float))
    ax.add_collection(pc)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
    cb = fig.colorbar(pc, ax=ax, fraction=0.046)
    cb.set_label('refinement level')
    ax.set_title(r'(b) adaptive dyadic partition', fontsize=10)
    ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
    fig.tight_layout()
    fig.savefig('/workspace/papers/paper8/figs/fig_test2_mesh.pdf')
    plt.close(fig)


def fig_test2_conv(res):
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif',
                         'mathtext.fontset': 'cm'})
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    du = [d['dofs'] for d in res['uniform']]; eu = [d['eL2'] for d in res['uniform']]
    da = [d['dofs'] for d in res['adaptive']]; ea = [d['eL2'] for d in res['adaptive']]
    ax.loglog(du, eu, 's-', color='C0', mfc='white', label='uniform refinement')
    ax.loglog(da, ea, 'o-', color='C3', label='adaptive algorithm')
    x0, y0 = du[0], eu[0]
    xs = np.array([min(du[0], da[0]), max(du[-1], da[-1]) * 1.2])
    ax.loglog(xs, y0 * (xs / x0) ** (-1.0), 'k:', lw=0.9)
    ax.text(xs[-1] * 0.55, y0 * (xs[-1] / x0) ** (-1.0) * 1.4, r'$\mathrm{dofs}^{-1}$', fontsize=9)
    ax.loglog(xs, y0 * 0.3 * (xs / x0) ** (-0.5), 'k--', lw=0.9)
    ax.text(xs[-1] * 0.45, y0 * 0.3 * (xs[-1] / x0) ** (-0.5) * 0.6, r'$\mathrm{dofs}^{-1/2}$', fontsize=9)
    ax.set_xlabel(r'degrees of freedom')
    ax.set_ylabel(r'$\|U - U_{\mathrm{ref}}\|_{L^2(\Omega)}$ at $t=T$')
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, which='both', alpha=0.25, lw=0.4)
    fig.tight_layout()
    fig.savefig('/workspace/papers/paper8/figs/fig_test2_conv.pdf')
    plt.close(fig)


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if stage in ('sanity', 'all'):
        RES['sanity'] = sanity()
    if stage in ('test1', 'all'):
        RES['time'] = stage_time()
        json.dump(RES, open('/workspace/papers/paper8/results.json', 'w'), indent=1)
    if stage in ('test1b', 'all'):
        RES['space'] = stage_space()
        RES['adaptive1'] = stage_adaptive1()
        RES['test3'] = stage_test3()
        json.dump(RES, open('/workspace/papers/paper8/results.json', 'w'), indent=1)
    if stage in ('ref2',):
        stage_test2_refonly()
    if stage in ('test2', 'all'):
        RES['test2'] = stage_test2()
        json.dump(RES, open('/workspace/papers/paper8/results.json', 'w'), indent=1)
    if stage in ('figs', 'all'):
        import os
        os.makedirs('/workspace/papers/paper8/figs', exist_ok=True)
        fig_time(RES['time'])
        fig_efficiency(RES['space'], RES['adaptive1'])
        fig_test2(RES['test2'])
        fig_test2_conv(RES['test2'])
        print('figures written')
