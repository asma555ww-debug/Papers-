import json

d = json.load(open('results/paper2.json'))

def fmt(e):
    if e == 0: return '0'
    m, ex = f'{e:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex):+d}}}$'

specs = [
    ('NL_smooth',      'tab:N1', 'Nonlinear problem, smooth solution $u^*(x)=e^x\\cos 2x+x^3$, $\\alpha=\\tfrac12$, $g(u)=u+\\tfrac1{10}u^3$ (uniform mesh): errors, a posteriori estimator $\\eta_N$, effectivity index $\\mathrm{eff}=\\lVert u-u_N\\rVert_{L^2}/\\eta_N$, Newton iterations.'),
    ('NL_sing_unif',   'tab:N2', 'Nonlinear problem, singular solution $u^*(x)=x^{1/2}+x^2$, $\\alpha=\\tfrac12$ (uniform mesh): order saturation at $\\alpha+\\tfrac12$.'),
    ('NL_sing_graded', 'tab:N3', 'Nonlinear problem, singular solution, graded mesh $\\gamma=12$, $\\alpha=\\tfrac12$: order recovery.'),
]

out = []
for key, lab, cap in specs:
    r = d[key]
    out.append(f"\\begin{{table}}[htbp]\\centering\\small\n\\caption{{{cap}}}\\label{{{lab}}}\n")
    out.append("\\begin{tabular}{rrrrrrrr}\n\\toprule\n$M$ & $K$ & $N$ & $\\lVert u-u_N\\rVert_{L^2}$ & rate & $\\lVert u-u_N\\rVert_{\\infty}$ & $\\eta_N$ & $\\mathrm{eff}$\\\\\n\\midrule\n")
    allrows = r['rows']
    for i, row in enumerate(allrows):
        prev = allrows[i-1]['l2'] if i > 0 and allrows[i-1]['M'] == row['M'] else None
        rt = '--' if (row['rate'] is None or prev is None or prev <= 1e-13) else f"{row['rate']:.2f}"
        out.append(f"{row['M']} & {row['K']} & {row['N']} & {fmt(row['l2'])} & {rt} & {fmt(row['linf'])} & {fmt(row['eta'])} & {row['eff']:.2f}\\\\\n")
        if i + 1 < len(allrows) and allrows[i+1]['M'] != row['M']:
            out.append("\\midrule\n")
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

open('../paper2/tables.tex', 'w').write(''.join(out))
print('tables written:', len(''.join(out)), 'bytes')

# ---- the adaptive-loop tables (regenerated from paper2_adaptive.json) ----
import math
ad = json.load(open('results/paper2_adaptive.json'))
ms = {m['name']: m for m in ad['multistart']}

# tab:newton: residual history + halvings of the cold zero start (replaces the
# plain history table: identical data, halvings column added)
z = ms['zero']
out.append("\\begin{table}[htbp]\\centering\\small\n")
out.append("\\caption{Damped Newton residual history and halving counts for $M=3$, $K=4$ (nonlinear problem, smooth solution), cold start $c^{(0)}=0$: local quadratic convergence, undamped from the first step.}\\label{tab:newton}\n")
out.append("\\begin{tabular}{crr}\n\\toprule\nIteration $j$ & $\\lVert F_N(c^{(j)})\\rVert_{\\infty}$ & halvings\\\\\n\\midrule\n")
for j, e in enumerate(z['hist']):
    hv = str(z['halvings'][j]) if j < len(z['halvings']) else '--'
    out.append(f"{j} & {fmt(e)} & {hv}\\\\\n")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

# tab:multistart
name_tex = {'zero': '$0$ (cold start)', 'half': '$\\tfrac12\\mathbf{1}$', 'ones': '$\\mathbf{1}$',
            'random': 'pseudo-random in $[-1,1]^N$', 'large': '$5\\,\\mathbf{1}$'}
out.append("\\begin{table}[htbp]\\centering\\small\n")
out.append("\\caption{Multi-start behaviour of the damped Newton iteration ($M=3$, $K=4$, smooth solution, tolerance $10^{-12}$, backtracking cap $10$): local convergence from moderate starts, stagnation at merit-function critical points from far starts (Proposition~\\ref{prop:damped}(iii)).}\\label{tab:multistart}\n")
out.append("\\begin{tabular}{lrrrl}\n\\toprule\nStarting vector $c^{(0)}$ & iterations & total halvings & final $\\lVert F_N\\rVert_{\\infty}$ & converged\\\\\n\\midrule\n")
for nm in ['zero', 'half', 'ones', 'random', 'large']:
    m = ms[nm]
    it = f"{min(m['iters'], 40)} (cap)" if not m['converged'] else str(m['iters'])
    fin = fmt(m['final'])
    out.append(f"{name_tex[nm]} & {it} & {sum(m['halvings'])} & {fin} & {'yes' if m['converged'] else 'no'}\\\\\n")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

# tab:adaptive: rate against N
rowsA = ad['adaptive']
out.append("\\begin{table}[htbp]\\centering\\small\n")
out.append("\\caption{Complete run of the adaptive Algorithm~\\ref{alg:adaptive} ($u^*=x^{1/2}+x^2$, $\\alpha=\\tfrac12$, $M=4$, uniform start with $4$ elements, D\\\"orfler $\\vartheta=0.5$, $\\mathrm{tol}=10^{-5}$): elements $E$, degrees of freedom $N$, estimator $\\eta_N$, true $L^2$ error with rate against $N$, effectivity index, Newton iterations and halving counts. The loop discovers the endpoint grading automatically; the final iteration meets the tolerance.}\\label{tab:adaptive}\n")
out.append("\\begin{tabular}{crrrrrcrr}\n\\toprule\n$k$ & $E$ & $N$ & $\\eta_N$ & $\\lVert u-u_N\\rVert_{L^2}$ & rate$_N$ & $\\mathrm{eff}$ & Newton its & halvings\\\\\n\\midrule\n")
for i, r in enumerate(rowsA):
    if i == 0:
        rt = '--'
    else:
        p = rowsA[i-1]
        rt = f"{math.log2(p['l2']/r['l2'])/math.log2(r['N']/p['N']):.1f}"
    hv = '[' + ','.join(str(h) for h in r['halvings']) + ']'
    out.append(f"{r['iter']} & {r['nel']:>2} & {r['N']:>2} & {fmt(r['eta'])} & {fmt(r['l2'])} & {rt:>4} & {r['eff']:.3f} & {r['newtonIters']} & {hv}\\\\\n")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

open('../paper2/tables.tex', 'w').write(''.join(out))
print('tables written (incl. adaptive):', len(''.join(out)), 'bytes')
