"""python check_prereg_v3.py out_scaling_prereg3_g0.5   (needs preregistration_v3.json in the same folder)"""
import sys, json
from pathlib import Path
import numpy as np
outdir = Path(sys.argv[1]); doc = json.loads(Path("preregistration_v3.json").read_text())
EPS = 1e-6; npass = nfail = 0
for p in doc["predictions"]:
    med = {}; frac = {}
    for P in p["P_grid"]:
        f = outdir / f"{p['kind']}_open_N{p['N']}_g{p['g']}_P{P}.json"
        if f.exists():
            d = json.loads(f.read_text()); inf = np.array([s["infid"] for s in d["starts"]])
            med[P] = float(np.median(inf)); frac[P] = int((inf < EPS).sum())
    line = f"{p['id']:16s} k={p['k']} d={p['d']} P*={p['P_star']}  "
    if len(med) < len(p["P_grid"]):
        print(line + "MISSING configurations", sorted(set(p["P_grid"]) - set(med))); continue
    Pc = next((P for P in p["P_grid"] if med[P] < EPS), None)
    r1 = Pc in (p["P_star"] - 1, p["P_star"]); r2 = med[p["P_star"] - 2] >= EPS
    npass += r1 + r2; nfail += (not r1) + (not r2)
    print(line + f"P_c={Pc} rule_1 {'PASS' if r1 else 'FAIL'} | rule_2 {'PASS' if r2 else 'FAIL'} | "
          + "median 1-F: " + ", ".join(f"P{P}:{med[P]:.1e}({frac[P]}/48)" for P in p["P_grid"]))
print(f"\n{npass} rules pass, {nfail} fail")
