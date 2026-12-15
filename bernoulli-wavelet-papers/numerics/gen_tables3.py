import json

r1 = json.load(open('results/paper3.json'))
rc = json.load(open('results/paper3_cond.json'))

def fmt(e):
    if e == 0: return '0'
    m, ex = f'{e:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex):+d}}}$'

out = []

def conv_table(key, lab, cap):
    r = r1[key]
    out.append(f"\\begin{{table}}[htbp]\\centering\\small\n\\caption{{{cap}}}\\label{{{lab}}}\n")
    out.append("\\begin{tabular}{rrrrrrr}\n\\toprule\n$M$ & $K$ & $N=(M2^K)^2$ & $\\lVert u-u_N\\rVert_{L^2([0,1]^2)}$ & rate & $\\lVert u-u_N\\rVert_{\\infty}$ & $\\kappa_\\infty(A)$\\\\\n\\midrule\n")
    rows = r['rows']
    prev = None
    for row in rows:
        if prev is not None and prev['M'] == row['M'] and prev['l2'] > 0:
            rt = f"{row.get('p'):.2f}" if row.get('p') is not None else '--'
        else:
            rt = '--'
        kap = rc[f"{key}_M{row['M']}_K{row['K']}"]['cond']
        out.append(f"{row['M']} & {row['K']} & {row['N']} & {fmt(row['l2'])} & {rt} & {fmt(row['linf'])} & {fmt(kap)}\\\\\n")
        if row is not rows[-1] and rows[rows.index(row)+1]['M'] != row['M']:
            out.append("\\midrule\n")
        prev = row
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")

conv_table('E1_smooth', 'tab:E1smooth',
           'E1: smooth solution $u^*=\\sin(\\pi x_1x_2)+\\tfrac12 x_1x_2$, uniform mesh, $\\alpha=\\tfrac12$.')
conv_table('E2_uniform', 'tab:E2uniform',
           'E2: weakly singular solution $u^*=(x_1x_2)^{1/2}+(x_1x_2)^2$, uniform mesh, $\\alpha=\\tfrac12$.')
conv_table('E3_graded', 'tab:E3graded',
           'E3: weakly singular solution, graded partition ($\\gamma=4$) in both variables, $\\alpha=\\tfrac12$.')

# spectra table
keys = [
    ('E4a_fred_sep', 'Fredholm part, separable smooth kernel'),
    ('E4a_fred_nonsep', 'Fredholm part, non-separable smooth kernel'),
    ('E4b_vol_sep', 'Singular Volterra part, separable kernel'),
    ('E4b_vol_nonsep', 'Singular Volterra part, non-separable kernel'),
]
out.append("\\begin{table}[htbp]\\centering\\small\n")
out.append("\\caption{E4: normalized singular values $\\sigma_k/\\sigma_1$ of the discrete operator matrices ($M=2$, $K=3$, $N=256$) and numerical ranks at tolerance $10^{-13}$.}\\label{tab:E4spectra}\n")
out.append("\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n")
out.append("Discrete operator & $\\sigma_2/\\sigma_1$ & $\\sigma_4/\\sigma_1$ & $\\sigma_8/\\sigma_1$ & $\\sigma_{16}/\\sigma_1$ & $\\sigma_{32}/\\sigma_1$ & $\\sigma_{64}/\\sigma_1$ & $\\sigma_{128}/\\sigma_1$ & $\\sigma_{256}/\\sigma_1$ & rank\\\\\n\\midrule\n")
for key, name in keys:
    r = r1[key]
    tail = r['svratios_tail']
    vals = [tail['2'], tail['4'], tail['8'], tail['16'], tail['32'], tail['64'], tail['128'], tail['256']]
    out.append(f"{name} & " + ' & '.join(fmt(v) for v in vals) + f" & {r['rank13']}\\\\\n")
out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

open('../paper3/tables.tex', 'w').write(''.join(out))
print('tables written:', len(''.join(out)), 'bytes')
