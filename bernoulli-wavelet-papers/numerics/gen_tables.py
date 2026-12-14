import json

r1 = json.load(open('results/paper1.json'))
r2 = json.load(open('results/paper1_supp.json'))
r1.update(r2)

KS = [4, 5, 6, 7]

def fmt(e):
    if e == 0: return '0'
    m, ex = f'{e:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex):+d}}}$'

def rate_str(row, prev):
    if row['rate'] is None or prev is None or prev <= 1e-13:
        return '--'
    return f"{row['rate']:.2f}"

specs = [
    ('E1_smooth',     'tab:E1',  'Smooth solution, $\\alpha=\\tfrac12$ (uniform mesh).'),
    ('E1b_alpha',     'tab:E1b', 'Smooth solution, $\\alpha=0.3$, $M=4$ (uniform mesh).'),
    ('E2_sing_a0.5',  'tab:E2a', 'Singular solution $u^*=x^{1/2}+x^2$, uniform mesh, $\\alpha=\\tfrac12$.'),
    ('E2_sing_a0.3',  'tab:E2b', 'Singular solution $u^*=x^{0.3}+x^2$, uniform mesh, $\\alpha=0.3$.'),
    ('E3_graded_a0.5','tab:E3a', 'Singular solution, graded mesh $\\gamma=6$, $\\alpha=\\tfrac12$ ($\\gamma\\alpha=3$).'),
    ('E3_graded_a0.3','tab:E3b', 'Singular solution, graded mesh $\\gamma=10$, $\\alpha=0.3$ ($\\gamma\\alpha=3$).'),
    ('E4_graded_g5',  'tab:E4a', 'Singular solution, graded mesh $\\gamma=5$, $\\alpha=\\tfrac12$ ($\\gamma\\alpha=2.5<M$).'),
    ('E4_graded_g12', 'tab:E4b', 'Singular solution, graded mesh $\\gamma=12$, $\\alpha=\\tfrac12$ ($\\gamma\\alpha=6\\ge M$).'),
]

out = []
for key, lab, cap in specs:
    r = r1[key]
    rows = [row for row in r['rows'] if row['K'] in KS]
    out.append(f"\\begin{{table}}[htbp]\\centering\\small\n\\caption{{{cap}}}\\label{{{lab}}}\n")
    out.append("\\begin{tabular}{rrrrrrr}\n\\toprule\n$M$ & $K$ & $N$ & $\\lVert u-u_N\\rVert_{L^2}$ & rate & $\\lVert u-u_N\\rVert_{\\infty}$ & $\\kappa_\\infty(A)$\\\\\n\\midrule\n")
    prev_by_M = {}
    # need previous error (K=3) for rate at K=4: recompute from full rows
    allrows = r['rows']
    for i, row in enumerate(allrows):
        if row['K'] not in KS: continue
        prev = allrows[i-1]['l2'] if i > 0 and allrows[i-1]['M'] == row['M'] else None
        rt = '--' if (row['rate'] is None or prev is None or prev <= 1e-13) else f"{row['rate']:.2f}"
        out.append(f"{row['M']} & {row['K']} & {row['N']} & {fmt(row['l2'])} & {rt} & {fmt(row['linf'])} & {fmt(row['cond'])}\\\\\n")
        if row['K'] == 7:
            out.append("\\midrule\n")
    if out[-1] == "\\midrule\n": out.pop()
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

open('../paper1/tables.tex', 'w').write(''.join(out))
print('tables written:', len(''.join(out)), 'bytes')
