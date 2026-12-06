"""Re-evaluate saved scaling results with the corrected reference state.

The optimisation used the ENERGY objective, which was never affected by the
ground_cov defect, so the stored thetas are valid.  Only the fidelity (and
hence 1-F) must be recomputed.  The independent energy error eps=(E-E0)/N is
also reported (its reference energy E0 was accurate to ~1e-12 all along).

    python reeval_scaling.py out_scaling_prereg_g0.5
"""
import sys, json, glob
from pathlib import Path
import numpy as np
import gaussian_hva as G

EPS = 1e-6
outdir = Path(sys.argv[1])
rows = []
for f in sorted(glob.glob(str(outdir / "*.json"))):
    if f.endswith("run_meta.json"):
        continue
    d = json.loads(Path(f).read_text())
    m = G.GaussianHVA(d["N"], d["g"], d["boundary"], d["kind"])
    old = np.array([s["infid"] for s in d["starts"]])
    new = np.array([1.0 - m.fid(np.array(s["theta"])) for s in d["starts"]])
    eps = np.array([(m.energy(np.array(s["theta"])) - m.E0) / d["N"] for s in d["starts"]])
    rows.append(dict(kind=d["kind"], bnd=d["boundary"], N=d["N"], P=d["P"], n=d["n_theta"],
                     ns=len(new), mn=float(new.min()), med=float(np.median(new)), mx=float(new.max()),
                     frac=int((new < EPS).sum()), emin=float(eps.min()), emed=float(np.median(eps)),
                     shift=float(np.abs(old - new).max()),
                     conv=sum(s["reason"] in ("grad", "stalled") for s in d["starts"]),
                     old_mn=float(old.min())))
rows.sort(key=lambda r: (r["kind"], r["bnd"], r["N"], r["P"]))
print(f"{'kind':7s}{'bnd':9s}{'N':>3s}{'P':>4s}{'n':>5s} | {'min 1-F':>9s}{'median':>9s}{'max':>9s} {'<1e-6':>7s} | "
      f"{'min eps':>9s}{'med eps':>9s} | {'max |dF|':>9s} {'conv':>6s}")
for r in rows:
    print(f"{r['kind']:7s}{r['bnd']:9s}{r['N']:3d}{r['P']:4d}{r['n']:5d} | {r['mn']:9.1e}{r['med']:9.1e}{r['mx']:9.1e} "
          f"{r['frac']:>3d}/{r['ns']:<3d} | {r['emin']:9.1e}{r['emed']:9.1e} | {r['shift']:9.1e} {r['conv']:>3d}/{r['ns']}")

pre = Path("preregistration_v2.json")
if pre.exists():
    P = json.loads(pre.read_text())["predictions"]
    idx = {(r["kind"], r["bnd"], r["N"], r["P"]): r for r in rows}
    print("\nPREREGISTRATION (identical rule: exact := min 1-F < 1e-6)   as-run value -> corrected value")
    res = {"as_run": [0, 0], "corrected": [0, 0]}
    for p in P:
        r = idx.get((p["kind"], p["boundary"], p["N"], p["P"]))
        if r is None:
            print(f"  MISSING {p['id']}"); continue
        line = f"  {p['id']:26s} expect {p['expect']:9s}"
        for tag, v in (("as_run", r["old_mn"]), ("corrected", r["mn"])):
            ok = (v < EPS) if p["expect"] == "exact" else not (v < EPS)
            res[tag][0 if ok else 1] += 1
            line += f"  {tag}: {'PASS' if ok else 'FAIL'} ({v:9.1e})"
        print(line)
    print(f"\nas-run   : {res['as_run'][0]} pass / {res['as_run'][1]} fail")
    print(f"corrected: {res['corrected'][0]} pass / {res['corrected'][1]} fail")
