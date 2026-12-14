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

h = d['NL_newton_hist']['hist']
out.append("\\begin{table}[htbp]\\centering\\small\n")
out.append("\\caption{Damped Newton residual history for $M=3$, $K=4$ (nonlinear problem, smooth solution): the residual exponents exhibit local quadratic convergence until the roundoff floor is reached.}\\label{tab:newton}\n")
out.append("\\begin{tabular}{cr}\n\\toprule\nIteration $j$ & $\\lVert F_N(u^{(j)})\\rVert_{\\infty}$\\\\\n\\midrule\n")
for j, e in enumerate(h):
    out.append(f"{j} & {fmt(e)}\\\\\n")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

open('../paper2/tables.tex', 'w').write(''.join(out))
print('tables written:', len(''.join(out)), 'bytes')
