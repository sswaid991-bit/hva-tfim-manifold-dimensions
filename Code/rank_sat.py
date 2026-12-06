import numpy as np, time
import gaussian_hva as G
from tangent_rank import spectrum
rng = np.random.default_rng(5)
def rank(N, g, kind, bnd, P, tol=1e-9):
    m = G.GaussianHVA(N, g, bnd, kind); th = rng.uniform(0, 2*np.pi, m.n_params(P))
    s = spectrum(m, th); return len(th), int((s > tol*s[0]).sum())
print("saturation rank (tol 1e-9 s0).  prediction: PBC-tied N | open tied/edge/refl N^2/2 | open untied N(N-1)")
print(f"{'N':>3s} {'g':>4s} | {'PBC tied':>12s} | {'OBC tied':>12s} | {'OBC edge':>12s} | {'OBC refl':>12s} | {'OBC untied':>13s}")
for N, g in [(8,0.5),(10,0.3),(10,0.8),(12,0.5),(14,0.5),(16,0.5)]:
    t = time.time()
    a = rank(N,g,"tied","periodic",N//2+3)
    b = rank(N,g,"tied","open",N*N//4+3)
    c = rank(N,g,"edge","open",N*N//8+3)
    d = rank(N,g,"refl","open",N//2+2)
    e = rank(N,g,"untied","open",N//2+2)
    f = lambda x: f"n={x[0]:3d} r={x[1]:3d}"
    print(f"{N:3d} {g:4.1f} | {f(a):>12s} | {f(b):>12s} | {f(c):>12s} | {f(d):>12s} | {f(e):>13s}   expect {N},{N*N//2},{N*N//2},{N*N//2},{N*(N-1)}   ({time.time()-t:.0f}s)", flush=True)
