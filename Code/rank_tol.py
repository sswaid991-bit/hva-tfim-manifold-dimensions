import numpy as np
import gaussian_hva as G
from tangent_rank import spectrum
rng = np.random.default_rng(7)
print("N  kind    n   | rank at tol 1e-9 / 1e-11 / 1e-13 | expected | smallest kept sv ratio (1e-13)")
for N, kind, P in [(14,"refl",9),(14,"untied",9),(16,"refl",10),(16,"untied",10),(16,"tied",None),(16,"edge",None)]:
    bnd = "open"
    if P is None: P = N*N//4+3 if kind=="tied" else N*N//8+3
    m = G.GaussianHVA(N, 0.5, bnd, kind); th = rng.uniform(0, 2*np.pi, m.n_params(P))
    s = spectrum(m, th); r = [int((s > t*s[0]).sum()) for t in (1e-9, 1e-11, 1e-13)]
    exp = N*(N-1) if kind == "untied" else N*N//2
    print(f"{N:2d} {kind:7s}{len(th):4d} |   {r[0]:4d} / {r[1]:4d} / {r[2]:4d}        |  {exp:4d}    | s[{exp-1}]/s0 = {s[exp-1]/s[0]:.1e}  s[{exp}]/s0 = {s[exp]/s[0] if len(s)>exp else float('nan'):.1e}", flush=True)
