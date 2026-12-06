"""EXPLORATORY table (not part of any preregistered rule).
    python explore_table.py out_scaling_prereg3_g0.5 [more_dirs ...]
Shows, per configuration, the fraction of starts below several 1-F levels, so that
'approximately reachable' (1e-6) can be separated from 'exact' (1e-11 and below)."""
import sys, json, glob
from pathlib import Path
import numpy as np
LV = (1e-6, 1e-9, 1e-11, 1e-13)
rows = []
for od in sys.argv[1:]:
    for f in glob.glob(str(Path(od) / "*.json")):
        if f.endswith("run_meta.json"): continue
        d = json.loads(Path(f).read_text()); inf = np.array([s["infid"] for s in d["starts"]])
        rows.append((d["kind"], d["N"], d["P"], d["n_theta"], len(inf), float(np.median(inf)),
                     [int((inf < l).sum()) for l in LV],
                     sum(s["reason"] in ("grad", "stalled") for s in d["starts"]),
                     float(np.median([s["gradnorm"] for s in d["starts"]])),
                     sum(s["reason"] == "grad" for s in d["starts"])))
rows.sort(key=lambda r: (r[0], r[1], r[2]))
print(f"{'kind':7s}{'N':>3s}{'P':>4s}{'n':>5s} {'d':>4s} {'n/d':>5s} | {'median':>8s} | " + " ".join(f"<{l:.0e}" .rjust(8) for l in LV) + " | conv(any) conv(grad<1e-7) med|g|")
for k, N, P, n, ns, med, c, cv, gn, cg in rows:
    d = N * N // 2
    print(f"{k:7s}{N:3d}{P:4d}{n:5d} {d:4d} {n/d:5.2f} | {med:8.1e} | " + " ".join(f"{x:>3d}/{ns:<3d} " for x in c) + f"| {cv:>3d}/{ns}  {cg:>3d}/{ns}     {gn:8.1e}")
