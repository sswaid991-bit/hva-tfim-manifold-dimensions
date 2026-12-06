"""Summarize run_scaling.py output and evaluate preregistration_v2.json.

    python summarize_scaling.py out_scaling_prereg_g0.5
"""
import sys, json, glob
from pathlib import Path
import numpy as np

EPS = 1e-6
outdir = Path(sys.argv[1])
rows = []
for f in sorted(glob.glob(str(outdir / "*.json"))):
    if f.endswith("run_meta.json"):
        continue
    d = json.loads(Path(f).read_text())
    inf = np.array([s["infid"] for s in d["starts"]])
    rows.append(dict(kind=d["kind"], bnd=d["boundary"], N=d["N"], g=d["g"], P=d["P"], n=d["n_theta"],
                     ns=len(inf), mn=float(inf.min()), med=float(np.median(inf)), mx=float(inf.max()),
                     frac=int((inf < EPS).sum()),
                     conv=sum(s["reason"] in ("grad", "stalled") for s in d["starts"])))
rows.sort(key=lambda r: (r["kind"], r["bnd"], r["N"], r["P"]))
print(f"{'kind':7s}{'bnd':9s}{'N':>3s}{'P':>4s}{'n':>5s}   {'min 1-F':>9s}{'median':>9s}{'max':>9s}   exact(<1e-6)  converged")
for r in rows:
    print(f"{r['kind']:7s}{r['bnd']:9s}{r['N']:3d}{r['P']:4d}{r['n']:5d}   {r['mn']:9.1e}{r['med']:9.1e}{r['mx']:9.1e}   "
          f"{r['frac']:>3d}/{r['ns']:<3d}      {r['conv']}/{r['ns']}")

pre = Path("preregistration_v2.json")
if pre.exists():
    P = json.loads(pre.read_text())["predictions"]
    idx = {(r["kind"], r["bnd"], r["N"], r["P"]): r for r in rows}
    print("\nPREREGISTRATION CHECK (exact := min 1-F < 1e-6)")
    npass = nfail = nmiss = 0
    for p in P:
        r = idx.get((p["kind"], p["boundary"], p["N"], p["P"]))
        if r is None:
            nmiss += 1; print(f"  MISSING  {p['id']}"); continue
        exact = r["mn"] < EPS
        ok = exact if p["expect"] == "exact" else (not exact)
        npass += ok; nfail += (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}     {p['id']:28s} expect {p['expect']:9s} observed min 1-F = {r['mn']:.1e}")
    print(f"\n{npass} pass, {nfail} fail, {nmiss} not yet run")
