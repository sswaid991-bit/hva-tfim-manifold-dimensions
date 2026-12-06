import numpy as np, sys
import gaussian_hva as G
from tangent_rank import spectrum
rng = np.random.default_rng(11)
def rank(m, P):
    th = rng.uniform(0, 2*np.pi, m.n_params(P)); s = spectrum(m, th)
    return len(th), int((s > 1e-13*s[0]).sum())
print("smallest P with rank == d  (d=N^2/2);  count bound ceil(d/k)")
for N in (8, 10, 12):
    d = N*N//2
    for kind in ("tied", "zt_xe", "edge", "zt_xr", "ze_xr", "refl"):
        m = G.GaussianHVA(N, 0.5, "open", kind); k = m.npl
        Pb = -(-d // k); found = None; hist = []
        for P in range(max(1, Pb - 3), Pb + 8):
            n, r = rank(m, P); hist.append((P, n, r))
            if r == d and found is None: found = P
        redund = [(P, n, r) for P, n, r in hist if r < min(n, d)]
        print(f"N={N:2d} d={d:3d} {kind:6s} k={k:2d}  ceil(d/k)={Pb:3d}  P*_rank={found}   "
              f"{'(rank<min(n,d) at: '+str(redund[:3])+')' if redund else '(rank = min(n,d) everywhere)'}", flush=True)
