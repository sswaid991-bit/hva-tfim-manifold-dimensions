"""
run_scaling.py -- depth-scaling study of the HVA with the Gaussian simulator.

Run from a terminal (NOT from Jupyter -- multiprocessing on Windows needs a
real script):

    python run_scaling.py --tier quick                  # minutes, sanity check
    python run_scaling.py --tier core --workers 4       # main study
    python run_scaling.py --tier core --g 0.3 --outdir out_g0.3

Protocol (identical start protocol to the state-vector study)
-------------------------------------------------------------
* n_random random starts, theta0 ~ Unif[0, 2 pi)^n, default_rng(seed_offset+i),
  seed_offset = 200000 (periodic), 300000 (open).  Identity start is NOT run
  (it is a trivial stationary point with F ~ 0.025 / 0.041).
* Objective: energy <H>, analytic gradient.
* Convergence loop: L-BFGS-B in chunks of `chunk` iterations, restarted from
  the end point, until |grad| < gtol_stop, or the energy changes by less than
  dE_stop over one chunk, or max_rounds chunks are used.  Each start records
  whether it converged and why.
* One JSON file per configuration (kind, boundary, N, g, P) holding every
  start; re-running skips finished configurations (resumable).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, json, sys, time
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

import gaussian_hva as G

_MODELS = {}


def get_model(kind, bnd, N, g):
    key = (kind, bnd, N, g)
    if key not in _MODELS:
        _MODELS[key] = G.GaussianHVA(N, g, bnd, kind)
    return _MODELS[key]


def converge(model, x0, chunk, max_rounds, gtol_stop, dE_stop):
    x = x0.copy()
    E_prev = None
    total_it = 0
    reason = "max_rounds"
    for rnd in range(1, max_rounds + 1):
        res = minimize(model.energy_grad, x, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=chunk, maxfun=10 * chunk, maxcor=30,
                                    ftol=1e-16, gtol=1e-12))
        x = res.x
        total_it += int(res.nit)
        E, grad = model.energy_grad(x)
        gn = float(np.linalg.norm(grad))
        if gn < gtol_stop:
            reason = "grad"; break
        if E_prev is not None and abs(E_prev - E) < dE_stop:
            reason = "stalled"; break
        E_prev = E
    return x, float(E), gn, total_it, rnd, reason


def worker(task):
    (kind, bnd, N, g, P, i, off, chunk, max_rounds, gtol_stop, dE_stop) = task
    model = get_model(kind, bnd, N, g)
    n = model.n_params(P)
    x0 = np.random.default_rng(off + i).uniform(0, 2 * np.pi, n)
    t = time.time()
    x, E, gn, nit, rounds, reason = converge(model, x0, chunk, max_rounds,
                                             gtol_stop, dE_stop)
    F = model.fid(x)
    return dict(i=i, F=float(F), infid=float(1.0 - F), E=E,
                eps=float((E - model.E0) / N), gradnorm=gn, nit=nit,
                rounds=rounds, reason=reason, sec=round(time.time() - t, 2),
                theta=x.tolist())


def scaled(N, fracs):
    return sorted({max(1, int(round(N * f))) for f in fracs})


def tiers():
    quick = [
        ("tied", "periodic", 8, [3, 4]), ("tied", "periodic", 12, [5, 6]),
        ("refl", "open", 8, [3, 4]),
        ("tied", "open", 8, [8, 16]), ("edge", "open", 8, [4, 8]),
    ]
    core = []
    for N in (8, 12, 16, 20, 24):
        core.append(("tied", "periodic", N, [N // 2 - 2, N // 2 - 1, N // 2, N // 2 + 1]))
    for N in (8, 10, 12, 14, 16):
        core.append(("refl", "open", N, [N // 2 - 2, N // 2 - 1, N // 2, N // 2 + 1]))
    for N in (8, 10, 12):
        core.append(("untied", "open", N, [N // 2 - 1, N // 2, N // 2 + 1]))
    for N in (8, 10, 12):
        core.append(("edge", "open", N, scaled(N, [0.5, 1, 1.25, 1.5, 2])))
    for N in (8, 10, 12):
        core.append(("tied", "open", N, scaled(N, [0.5, 1, 1.5, 2, 2.5, 3])))
    extended = [("tied", "open", 14, scaled(14, [1, 2, 2.5, 3])),
                ("tied", "open", 16, scaled(16, [1, 2, 2.5, 3])),
                ("edge", "open", 14, scaled(14, [1, 1.5, 2])),
                ("untied", "periodic", 10, [4, 5, 6])]
    # configurations of preregistration_v2.json (hypothesis: exact iff
    # P >= N/2 and n_theta >= N^2/2; periodic tied: P >= N/2)
    prereg = [
        ("tied", "open", 10, [24, 25]), ("tied", "open", 12, [35, 36]),
        ("tied", "open", 14, [48, 49]),
        ("edge", "open", 10, [12, 13]), ("edge", "open", 12, [17, 18]),
        ("edge", "open", 14, [24, 25]),
        ("refl", "open", 12, [5, 6]), ("refl", "open", 14, [6, 7]),
        ("refl", "open", 16, [7, 8]),
        ("untied", "open", 12, [5, 6]),
        ("tied", "periodic", 24, [11, 12]),
    ]
    # preregistration_v3.json: exactness appears at P*_rank = ceil(d/k), d=N^2/2 (open)
    prereg3 = [("zt_xe", "open", 8, [9, 10, 11, 12]), ("zt_xe", "open", 10, [15, 16, 17, 18]),
               ("zt_xr", "open", 8, [5, 6, 7, 8]), ("zt_xr", "open", 10, [7, 8, 9, 10]),
               ("ze_xr", "open", 8, [4, 5, 6, 7]), ("ze_xr", "open", 10, [6, 7, 8, 9])]
    # success-fraction-vs-n/d curves (clean convergence regime, N=8,10)
    curve = [("tied", "open", 8, [12, 13, 14, 15, 16, 17, 18, 20, 24]),
             ("edge", "open", 8, [5, 6, 7, 8, 9, 10, 12]),
             ("refl", "open", 8, [3, 4, 5, 6]),
             ("tied", "open", 10, [20, 22, 24, 25, 26, 28, 30, 35]),
             ("edge", "open", 10, [10, 11, 12, 13, 14, 16, 18, 20]),
             ("refl", "open", 10, [4, 5, 6, 7])]
    # EXPLORATORY (not preregistered): locate where the transition really is for k>=5,
    # below the preregistered grid P*-2 .. P*+1
    scandown = [("zt_xr", "open", 10, [4, 5, 6]), ("ze_xr", "open", 10, [4, 5]),
                ("zt_xr", "open", 8, [3, 4]), ("ze_xr", "open", 8, [3])]
    return dict(quick=quick, core=core, extended=extended, prereg=prereg,
                prereg3=prereg3, curve=curve, scandown=scandown)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="quick", choices=["quick", "core", "extended", "prereg", "prereg3", "curve", "scandown"])
    ap.add_argument("--g", type=float, default=0.5)
    ap.add_argument("--n-random", type=int, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--gtol-stop", type=float, default=1e-7)
    ap.add_argument("--dE-stop", type=float, default=1e-12)
    a = ap.parse_args()

    n_random = a.n_random or (8 if a.tier == "quick" else 48)
    outdir = Path(a.outdir or f"out_scaling_{a.tier}_g{a.g}")
    outdir.mkdir(exist_ok=True)
    meta = dict(vars(a), n_random=n_random, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    configs = tiers()[a.tier]
    print(f"tier={a.tier} g={a.g} n_random={n_random} workers={a.workers} -> {outdir}", flush=True)
    with mp.Pool(a.workers) as pool:
        for kind, bnd, N, Ps in configs:
            off = 200000 if bnd == "periodic" else 300000
            for P in Ps:
                if P < 1:
                    continue
                fn = outdir / f"{kind}_{bnd}_N{N}_g{a.g}_P{P}.json"
                if fn.exists():
                    done = json.loads(fn.read_text())
                    if len(done["starts"]) >= n_random:
                        print(f"skip  {fn.name} (done)", flush=True); continue
                tasks = [(kind, bnd, N, a.g, P, i, off, a.chunk, a.max_rounds,
                          a.gtol_stop, a.dE_stop) for i in range(n_random)]
                t = time.time()
                starts = sorted(pool.imap_unordered(worker, tasks), key=lambda r: r["i"])
                inf = np.array([r["infid"] for r in starts])
                nconv = sum(r["reason"] in ("grad", "stalled") for r in starts)
                rec = dict(kind=kind, boundary=bnd, N=N, g=a.g, P=P,
                           n_theta=G.GaussianHVA(N, a.g, bnd, kind).n_params(P),
                           objective="energy", seed_offset=off, n_random=n_random,
                           settings=dict(chunk=a.chunk, max_rounds=a.max_rounds,
                                         gtol_stop=a.gtol_stop, dE_stop=a.dE_stop),
                           starts=starts)
                fn.write_text(json.dumps(rec))
                print(f"{kind:6s} {bnd:8s} N={N:2d} P={P:2d} n={rec['n_theta']:3d}  "
                      f"1-F min={inf.min():.1e} med={np.median(inf):.1e} max={inf.max():.1e}  "
                      f"converged {nconv}/{n_random}  {time.time()-t:.0f}s", flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
