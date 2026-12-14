#!/usr/bin/env python3
# hp_paper1_n40.py — attribution tests with corrected high-order quadrature.
# Usage: python3 hp_paper1_n40.py {e3|e1}
#   e3: graded gamma=6, alpha=1/2, M=6, K=5,6  (scheme nGL=nGJ=40 + data nGL=40)
#   e1: smooth, alpha=1/2, M=5, K=6,7          (scheme nGL=nGJ=40 + data nGL=40)
# Output: results/paper1_hp_<case>_n40.json
import json, time, importlib.util, sys, os
from mpmath import mp, mpf
import mpmath
_here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hp", os.path.join(_here, "hp_paper1.py"))
hp = importlib.util.module_from_spec(spec); spec.loader.exec_module(hp)
sys.path.insert(0, _here)
import hp_collocate40 as c40
mp.prec = 140

which = sys.argv[1] if len(sys.argv) > 1 else "e3"
if which == "e3":
    res = {"label": "graded g=6 a=0.5 M=6 hp, scheme+data nGL=nGJ=40 (substitution diag)", "rows": []}
    uSing = lambda x: x ** mpf('0.5') + x * x
    uSing.falpha = mpf('0.5')
    M, Ks, gamma = 6, [5, 6], 6
    uS = uSing
else:
    res = {"label": "smooth a=0.5 M=5 hp, scheme+data nGL=nGJ=40 (substitution diag)", "rows": []}
    uS = lambda x: mp.exp(x) * mp.cos(2 * x) + x ** 3
    M, Ks, gamma = 5, [6, 7], None
gs = hp.gs_bernoulli(M)
prev = None
for K in Ks:
    t0 = time.time()
    bas = hp.Basis(K, M, gs, gamma=gamma)
    f = lambda x: c40.applyT40(uS, x, mpf('0.5'), 1, mpf('-0.5'), panels=2048, nGL=40,
                               falpha=getattr(uS, "falpha", 0))
    cvec, _, A = c40.collocate40(K, M, gs, mpf('0.5'), 1, mpf('-0.5'), f, bas, nGL=40, nGJ=40)
    l2, linf = hp.errors(cvec, bas, uS)
    rate = None if prev is None else float(mpmath.log(prev / l2) / mpmath.log(2))
    res["rows"].append({"K": K, "N": bas.n, "l2": float(l2), "l2s": hp.mpmath.nstr(l2, 12),
                        "rate": rate, "secs": round(time.time() - t0, 1)})
    prev = l2
    print(f"K={K} N={bas.n} l2={hp.mpmath.nstr(l2, 8)} rate={rate} ({res['rows'][-1]['secs']}s)", flush=True)
    json.dump(res, open(f"results/paper1_hp_{which}_n40.json", "w"), indent=1)
print("saved", which)
