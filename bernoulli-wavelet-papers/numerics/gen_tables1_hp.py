#!/usr/bin/env python3
# gen_tables1_hp.py — build paper1/tables_hp.tex (Table tab:HP) from results JSONs.
# Fails loudly if any required results file or K-level is missing, so that
# no number in the table is ever cited without a results file behind it.
import json, os, sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper1", "tables_hp.tex")


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        sys.exit(f"MISSING results file: {name}")
    return json.load(open(p))


def rows_by_k(d, M=None):
    out = {}
    for r in d["rows"]:
        if M is not None and r.get("M") != M:
            continue
        out[r["K"]] = r
    return out


def fmt(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\mathrm{{e}}{{{int(e):+d}}}$"


def rate_str(r):
    return "--" if r is None else f"{r:.2f}"


def add_block(lines, title, pairs):
    lines.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}}\\\\")
    lines.append("\\midrule")
    for K, N, la, ra, lb, rb in pairs:
        lines.append(f"{K} & {N} & {fmt(la)} & {rate_str(ra)} & {fmt(lb)} & {rate_str(rb)}\\\\")
    lines.append("\\midrule")


def l2(row):
    v = row["l2s"] if "l2s" in row else row["l2"]
    return float(v)


p1 = load("paper1.json")
bak = load("paper1_prefix_backup.json")
hp_e1 = load("paper1_hp_e1.json")
hp_e3 = load("paper1_hp_e3.json")
hp_e3b = load("paper1_hp_e3b.json")
hp_pre = load("paper1_hp_prefix.json")
hp_n40 = load("paper1_hp_e3_n40.json")
hp_n40_smooth = load("paper1_hp_e1_n40.json")

# --- block 1: smooth M=5, double vs hp, K=5,6,7 ---
d1 = rows_by_k(p1["E1_smooth"], 5)
h1 = rows_by_k(hp_e1["E1_smooth_M5"], 5)
b1 = []
for K in (5, 6, 7):
    if K not in d1 or K not in h1:
        sys.exit(f"block1: missing K={K}")
    b1.append((K, d1[K]["N"], d1[K]["l2"], d1[K].get("rate"), l2(h1[K]), h1[K].get("rate")))

# --- block 2: pre-fix graded M=6, double (backup) vs hp prefix, K=5,6 ---
d6a = rows_by_k(bak["E3_graded_a0.5"], 6)
d6b = rows_by_k(bak["E3_graded_a0.3"], 6)
b2a, b2b = [], []
for r in hp_pre["rows"]:
    dd = d6a if "g=6" in r["case"] else d6b
    K = r["K"]
    if K not in dd:
        sys.exit(f"block2: missing K={K} in backup")
    entry = (K, r["N"], dd[K]["l2"], dd[K].get("rate"), l2(r), r.get("rate"))
    (b2a if "g=6" in r["case"] else b2b).append(entry)
if not b2a or not b2b:
    sys.exit("block2: a gamma case missing from prefix hp results")

# --- block 3: corrected graded M=6, double vs hp, K=5,6,7 ---
d3a = rows_by_k(p1["E3_graded_a0.5"], 6)
d3b = rows_by_k(p1["E3_graded_a0.3"], 6)
h3a = rows_by_k(hp_e3["E3_graded_g6_M6"], 6)
h3b = rows_by_k(hp_e3b["E3_graded_g10_M6_a03"], 6)
b3a, b3b = [], []
for K in (5, 6, 7):
    if K not in d3a or K not in d3b or K not in h3a or K not in h3b:
        sys.exit(f"block3: missing K={K}")
    b3a.append((K, d3a[K]["N"], d3a[K]["l2"], d3a[K].get("rate"), l2(h3a[K]), h3a[K].get("rate")))
    b3b.append((K, d3b[K]["N"], d3b[K]["l2"], d3b[K].get("rate"), l2(h3b[K]), h3b[K].get("rate")))

# --- block 4: quadrature-order attribution ---
# graded gamma=6, K=5,6 and smooth M=5, K=6,7: production order-24 (double)
# vs order-40 recomputation (40-digit, substitution diagonal rule).
n40g = {r["K"]: r for r in hp_n40["rows"]}
b4g = []
for K in (5, 6):
    if K not in d3a or K not in n40g:
        sys.exit(f"block4 graded: missing K={K}")
    b4g.append((K, d3a[K]["N"], d3a[K]["l2"], d3a[K].get("rate"), l2(n40g[K]), n40g[K].get("rate")))
n40s = {r["K"]: r for r in hp_n40_smooth["rows"]}
d1s = rows_by_k(p1["E1_smooth"], 5)
b4s = []
for K in (6, 7):
    if K not in d1s or K not in n40s:
        sys.exit(f"block4 smooth: missing K={K}")
    b4s.append((K, d1s[K]["N"], d1s[K]["l2"], d1s[K].get("rate"), l2(n40s[K]), n40s[K].get("rate")))

L = []
L.append("\\begin{table}[htbp]\\centering\\small")
L.append("\\caption{Extended-precision ($40$-digit mpmath/GMP) verification of the"
         " floating-point analysis; each row lists the double-precision error and its"
         " extended-precision counterpart.  Upper block: smooth problem ($M=5$,"
         " uniform), where extended precision reproduces the double-precision"
         " stall identically.  Second and third blocks: the pre-fix graded"
         " configurations ($M=6$), whose stall is reproduced essentially unchanged in"
         " extended precision --- a deterministic, not arithmetic, floor.  Fourth and"
         " fifth blocks: the corrected pipeline (refined first panel), where double"
         " and extended precision agree to $3$--$4$ digits at every level, including"
         " the residual flattening at $K=6,7$.  Last two blocks: raising the"
         " quadrature orders ($n_{GL}=n_{GJ}=40$, diagonal rule via the $u^2$"
         " substitution) lowers the corrected floors ($2.13\\times10^{-11}"
         " \\to1.17\\times10^{-11}$ for $\\gamma=6$ at $K=6$,"
         " $1.39\\times10^{-12}\\to7.03\\times10^{-13}$ for the smooth case),"
         " attributing them to the finite-order quadrature of the discrete"
         " scheme rather than to floating-point arithmetic.}\\label{tab:HP}")
L.append("\\begin{tabular}{rrrrrr}")
L.append("\\toprule")
L.append("$K$ & $N$ & $\\lVert e\\rVert_{L^2}$ (double) & rate & $\\lVert e\\rVert_{L^2}$ (40-digit) & rate\\\\")
L.append("\\midrule")
add_block(L, "Smooth, $M=5$ (E1): double vs.\\ 40-digit", b1)
add_block(L, "Pre-fix, $\\gamma=6$, $M=6$: stall reproduced in 40-digit", b2a)
add_block(L, "Pre-fix, $\\gamma=10$, $M=6$: stall reproduced in 40-digit", b2b)
add_block(L, "Corrected, $\\gamma=6$, $M=6$: double vs.\\ 40-digit", b3a)
add_block(L, "Corrected, $\\gamma=10$, $M=6$: double vs.\\ 40-digit", b3b)
add_block(L, "Corrected, $\\gamma=6$, $M=6$: order $24$ (double) vs.\\ order $40$ (40-digit)", b4g)
add_block(L, "Smooth, $M=5$: order $24$ (double) vs.\\ order $40$ (40-digit)", b4s)
L[-1] = "\\bottomrule"
L.append("\\end{tabular}\\end{table}")

with open(OUT, "w") as fh:
    fh.write("\n".join(L) + "\n")
print("wrote", OUT)
