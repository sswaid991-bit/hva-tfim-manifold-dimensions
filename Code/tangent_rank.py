"""Exact tangent-space Jacobian of theta -> Gamma(theta) (forward mode, no finite differences)."""
import numpy as np
import gaussian_hva as G

def jacobian(m, theta):
    n = len(theta); N2 = m.n; P = n // m.npl
    # forward pass storing half-steps: list of (J,K,map,sg,O,Gamma_out)
    Gam, tape = m._forward(theta, store=True)
    iu = np.triu_indices(N2, 1)
    cols = []
    for k in range(n):
        layer, loc = divmod(k, m.npl)
        T = None
        for half in (0, 1):                      # 0: ZZ half, 1: X half of that layer
            idx = 2 * layer + half
            J, K, mp, sg, O, Gout = tape[idx]
            planes_k = np.where(mp == loc)[0]
            if len(planes_k) == 0:
                continue
            S = np.zeros((N2, N2))
            for p in planes_k:
                j, kk = J[p], K[p]
                C = np.zeros((N2, N2))
                C[j, :] += Gout[kk, :]; C[kk, :] -= Gout[j, :]       # K Gamma
                C[:, kk] -= Gout[:, j]; C[:, j] += Gout[:, kk]       # - Gamma K
                S += 2.0 * sg * C
            # propagate this tangent through the remaining half-steps
            for idx2 in range(idx + 1, len(tape)):
                O2 = tape[idx2][4]
                S = O2 @ S @ O2.T
            T = S if T is None else T + S
        cols.append(T[iu])
    return np.array(cols).T                      # (n_entries, n_params)

def spectrum(m, theta):
    return np.linalg.svd(jacobian(m, theta), compute_uv=False)

if __name__ == "__main__":
    # sanity: compare with finite differences for one case
    m = G.GaussianHVA(8, 0.5, "open", "edge"); th = np.random.default_rng(0).uniform(0, 2*np.pi, m.n_params(3))
    Jx = jacobian(m, th); iu = np.triu_indices(16, 1); e = 1e-6; err = 0
    for k in range(len(th)):
        d = np.zeros_like(th); d[k] = e
        fd = ((m.state(th+d) - m.state(th-d)) / (2*e))[iu]
        err = max(err, np.abs(fd - Jx[:, k]).max())
    print("forward-mode vs central FD, max err:", f"{err:.1e}")
    rng = np.random.default_rng(1)
    print("\nN  kind      bnd     P    n  | rank(tol 1e-12*s0 | 1e-9) |  d_target=N^2/2")
    for N in (8, 10):
        for kind, bnd, Ps in [("tied","periodic",[N//2-1, N//2, N//2+3]),
                              ("refl","open",[N//2-1, N//2, N//2+1]),
                              ("untied","open",[N//2-1, N//2, N//2+1]),
                              ("edge","open",[N//2, N, N+N//2]),
                              ("tied","open",[N*N//4-2, N*N//4-1, N*N//4, N*N//4+2])]:
            m = G.GaussianHVA(N, 0.5, bnd, kind)
            for P in Ps:
                th = rng.uniform(0, 2*np.pi, m.n_params(P))
                s = spectrum(m, th)
                r12 = int((s > 1e-12*s[0]).sum()); r9 = int((s > 1e-9*s[0]).sum())
                print(f"{N:2d} {kind:7s} {bnd:9s}{P:3d} {len(th):4d}  |  {r12:4d} | {r9:4d}            | {N*N//2}", flush=True)
