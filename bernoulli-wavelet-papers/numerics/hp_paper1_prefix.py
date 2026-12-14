#!/usr/bin/env python3
# hp_paper1_prefix.py — pre-fix (plain first panel, no falpha refinement)
# high-precision recomputation of the graded M=6 stall cases, K=5,6 only.
# Output: results/paper1_hp_prefix.json
import json, time, importlib.util
from mpmath import mp, mpf
import mpmath

spec = importlib.util.spec_from_file_location("hp", "hp_paper1.py")
hp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hp)
mp.prec = 140

res = {"label": "pre-fix graded M=6 hp (plain first panel)", "rows": []}
uSing = lambda x: x ** mpf('0.5') + x * x
uS03 = lambda x: x ** mpf('0.3') + x * x
M = 6
for label, alpha, gamma, uS in [
        ("graded g=6 a=0.5", mpf('0.5'), 6, uSing),
        ("graded g=10 a=0.3", mpf('0.3'), 10, uS03)]:
    gs = hp.gs_bernoulli(M)
    prev = None
    for K in [5, 6]:
        t0 = time.time()
        bas = hp.Basis(K, M, gs, gamma=gamma)
        f = lambda x: hp.applyT(uS, x, alpha, 1, mpf('-0.5'), panels=2048)
        cvec, _, A = hp.collocate(K, M, gs, alpha, 1, mpf('-0.5'), f, bas, nGL=24, nGJ=24)
        l2, linf = hp.errors(cvec, bas, uS)
        rate = None if prev is None else float(mpmath.log(prev / l2) / mpmath.log(2))
        res["rows"].append({"case": label, "K": K, "N": bas.n,
                            "l2": float(l2), "l2s": hp.mpmath.nstr(l2, 12),
                            "rate": rate, "secs": round(time.time() - t0, 1)})
        prev = l2
        print(f"  {label} K={K} N={bas.n} l2={hp.mpmath.nstr(l2,8)} rate={rate} ({res['rows'][-1]['secs']}s)", flush=True)
json.dump(res, open("results/paper1_hp_prefix.json", "w"), indent=1)
print("saved")
