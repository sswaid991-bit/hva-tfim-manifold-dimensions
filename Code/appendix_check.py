"""Numerical verification of the structure used in the analytic appendix.
For each family: (a) generators G_c in so(2N), (b) commutation with the reflection rho,
(c) dimension of the Lie algebra they generate, (d) dimension of the orbit of Gamma_0 under it."""
import numpy as np
import gaussian_hva as G

def Kmat(n, J, K):
    M = np.zeros((n, n)); M[J, K] = 1.0; M[K, J] = -1.0; return M

def generators(kind, bnd, N):
    n = 2 * N
    (xJ, xK), (zJ, zK) = G.planes(N, bnd)
    zz, x, npl = G.param_map(kind, N, bnd)
    gens = [np.zeros((n, n)) for _ in range(npl)]
    for p in range(len(zJ)): gens[zz[p]] += Kmat(n, zJ[p], zK[p])
    for i in range(N):       gens[x[i]]  += Kmat(n, xJ[i], xK[i])
    return gens

def rho_matrix(N):
    n = 2 * N; R = np.zeros((n, n))
    for j in range(N):
        jp = N - 1 - j
        R[2 * jp + 1, 2 * j] = 1.0      # a_j -> b_{j'}
        R[2 * jp, 2 * j + 1] = -1.0     # b_j -> -a_{j'}
    return R

def closure(gens, tol=1e-9, maxdim=10**4):
    n = gens[0].shape[0]; iu = np.triu_indices(n, 1)
    vec = lambda M: M[iu]
    basis = []; mats = []
    def add(M):
        v = vec(M).copy()
        for b in basis: v -= (b @ v) * b
        nv = np.linalg.norm(v)
        if nv > tol * max(1.0, np.linalg.norm(vec(M))):
            basis.append(v / nv); mats.append(M); return True
        return False
    frontier = []
    for g in gens:
        if add(g): frontier.append(g)
    while frontier:
        new = []
        for f in frontier:
            for g in gens:
                C = g @ f - f @ g
                if np.linalg.norm(C) > 1e-12 and add(C): new.append(C)
        frontier = new
        if len(mats) > maxdim: break
    return mats

def orbit_dim(mats, Gam):
    n = Gam.shape[0]; iu = np.triu_indices(n, 1)
    T = np.array([(X @ Gam - Gam @ X)[iu] for X in mats])
    s = np.linalg.svd(T, compute_uv=False)
    return int((s > 1e-9 * s[0]).sum())

if __name__ == "__main__":
    print(f"{'family':14s}{'N':>3s} {'|[rho,G_c]|':>12s} {'tr(G0 rho)':>11s} {'dim g':>6s} {'orbit':>6s}  {'N':>3s} {'N^2':>5s} {'N^2/2':>6s} {'N(2N-1)':>8s} {'N(N-1)':>7s}")
    for kind, bnd in [("tied","open"), ("edge","open"), ("refl","open"), ("untied","open"), ("tied","periodic")]:
        for N in (4, 6, 8, 10, 12):
            if kind == "edge" and N < 4: continue
            gens = generators(kind, bnd, N)
            Gam0 = G.plus_cov(N); R = rho_matrix(N)
            comm = max(np.linalg.norm(R @ g @ R.T - g) for g in gens) if bnd == "open" else float("nan")
            tr = float(np.trace(Gam0 @ R))
            mats = closure(gens)
            od = orbit_dim(mats, Gam0)
            print(f"{kind+'/'+bnd[:3]:14s}{N:3d} {comm:12.1e} {tr:11.1f} {len(mats):6d} {od:6d}  {N:3d} {N*N:5d} {N*N//2:6d} {N*(2*N-1):8d} {N*(N-1):7d}", flush=True)
